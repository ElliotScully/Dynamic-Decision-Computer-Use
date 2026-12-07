"""Two-clock policy: a slow remote planner writes subgoals, the local decide head executes.

The planner (a chat model, e.g. Qwen3.8-27B through OpenRouter) is called at the
start of an episode and again when the plan goes wrong: the current subgoal's
check fails, the acting model's confidence stays low for `LOW_CONF_STEPS` steps,
the screen did not change after an action, or the plan ran out before the
episode ended. It returns subgoals `{"do": ..., "expect": ...}`.

The actor is the unchanged decide readout. The current subgoal goes into the
task text as an extra line, "Current step: <do>", so no retraining is needed and
prompts without a subgoal are unchanged. A subgoal counts as done after one
action, or after `check` (d1 yes/no on `expect`) says so when a checker is given.
Low-confidence steps can still escalate to a remote decider (ddcu.model.d1.D1Remote).
Evaluation only: planner outputs are not training data.
"""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import asdict, dataclass, replace

from ddcu.model import prompts
from ddcu.model.backbone import Backbone
from ddcu.model.decide import decide
from ddcu.model.remote import decide_or_escalate
from ddcu.types import ActionType, Decision, Observation

LOW_CONF_STEPS = 2
MAX_PLANNER_CALLS = 4  # per episode, default

PLAN_INSTRUCTIONS = """You plan steps for a small GUI agent that acts on the screenshot below.
Each step is one action: click an element, type text into a field, press a key, scroll, or drag.
Reply with only a JSON list of the remaining steps to finish the task:
[{"do": "<one action, naming the element by its visible text>", "expect": "<what the screen shows after it>"}]
Typing into a field also clicks it, so do not add a separate click first.
If an action opens a new page or view, stop there; you will be asked again.
Include the final submit click if the page has one."""


@dataclass(frozen=True)
class Subgoal:
    do: str
    expect: str


def parse_plan(text: str) -> list[Subgoal]:
    """Subgoals from the planner's reply: a JSON list (optionally fenced, or under a
    "subgoals"/"steps" key). Items without a "do" are skipped; [] if nothing parses."""
    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = data.get("subgoals") or data.get("steps") or []
    if not isinstance(data, list):
        return []
    return [
        Subgoal(str(item["do"]).strip(), str(item.get("expect", "")).strip())
        for item in data
        if isinstance(item, dict) and str(item.get("do", "")).strip()
    ]


def plan_prompt(obs: Observation, previous: list[Subgoal], failed: int | None, why: str) -> str:
    text = f"{PLAN_INSTRUCTIONS}\n\n{prompts.state_text(obs)}"
    if previous:
        steps = "\n".join(f"{i}. {s.do} -> {s.expect}" for i, s in enumerate(previous, 1))
        text += f"\n\nPrevious plan:\n{steps}"
        if failed is not None:
            text += f"\nStep {failed + 1} went wrong: {why}."
    return text


class Planner:
    """Wraps a chat teacher (ddcu.teacher.api.OpenRouterTeacher) and stops the run past `budget_usd`."""

    def __init__(self, teacher, budget_usd: float = 2.0):
        self.teacher, self.budget_usd = teacher, budget_usd
        self.cost_usd = 0.0
        self.calls = 0

    def plan(self, obs: Observation, previous: list[Subgoal], failed: int | None, why: str) -> list[Subgoal]:
        png = io.BytesIO()
        obs.screenshot.save(png, format="PNG")
        reply = self.teacher.ask(plan_prompt(obs, previous, failed, why), png.getvalue())
        self.calls += 1
        self.cost_usd += reply.cost_usd(self.teacher.model)
        if self.cost_usd > self.budget_usd:
            raise RuntimeError(f"planner spend ${self.cost_usd:.4f} passed the ${self.budget_usd} budget")
        return parse_plan(reply.text)


class LocalTeacher:
    """Our own model as the planner: same `ask` interface as the remote teachers, zero cost.
    Trained on planner records from scripts/build_planner_data.py."""

    model = "local"

    def __init__(self, backbone: Backbone, max_new_tokens: int = 256):
        self.backbone, self.max_new_tokens = backbone, max_new_tokens

    def ask(self, prompt: str, png: bytes):
        from PIL import Image

        from ddcu.teacher.api import TeacherReply

        start = time.perf_counter()
        image = Image.open(io.BytesIO(png)).convert("RGB")
        inputs = self.backbone.encode([{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}])
        n = inputs["input_ids"].shape[1]
        out = self.backbone.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                           temperature=None, top_p=None, top_k=None)
        generated = out[0, n:]
        return TeacherReply(self.backbone.tokenizer.decode(generated, skip_special_tokens=True), n,
                            len(generated), 0, time.perf_counter() - start, reported_cost_usd=0.0)


def _screen_key(obs: Observation) -> tuple:
    return obs.screenshot.tobytes(), tuple((c.role, c.text, c.checked, c.focused) for c in obs.candidates)


class PlannerPolicy:
    """Planner subgoals + local decide actor, optionally with a d1 subgoal check and
    d1 escalation below `threshold`. `step_log` records per-step timings and replans.

    `lazy`: no plan at the start; the first plan comes when the local decide is below
    `threshold` or the screen did not change, and a finished plan is not renewed.
    """

    def __init__(self, backbone: Backbone, planner: Planner, checker=None, remote=None,
                 threshold: float = 0.9, lazy: bool = False, max_calls: int = MAX_PLANNER_CALLS):
        self.backbone, self.planner, self.checker = backbone, planner, checker
        self.remote, self.threshold, self.lazy, self.max_calls = remote, threshold, lazy, max_calls
        self.step_log: list[dict] = []
        self.reset()

    @property
    def remote_cost_usd(self) -> float:
        costs = {id(x): x.cost_usd for x in (self.planner, self.checker, self.remote) if x is not None}
        return sum(costs.values())  # checker and remote may be the same D1Remote

    def reset(self) -> None:
        self.plan: list[Subgoal] = []
        self.index = 0
        self.planned = False
        self.calls_this_episode = 0
        self.low_conf = 0
        self.last_key = None
        self.episode = len({r["episode"] for r in self.step_log})

    def _replan_reason(self, obs: Observation, log: dict) -> str | None:
        """Advance past the subgoal the last action served; say why to replan, if needed."""
        if not self.planned and not self.lazy:
            return "start"
        if self.last_key is not None and _screen_key(obs) == self.last_key:
            return "the screen did not change after the action"
        if not self.planned:
            return None
        if self.index < len(self.plan) and self.checker is not None:
            start = time.perf_counter()
            ok = self.checker.check(obs, self.plan[self.index].expect)
            log["check_s"] = time.perf_counter() - start
            log["check"] = ok
            if ok is False:
                return f"the screen does not show: {self.plan[self.index].expect}"
        self.index += 1
        if self.low_conf >= LOW_CONF_STEPS:
            return "the agent was unsure for two steps"
        if self.index >= len(self.plan) and not self.lazy:
            return "the plan ran out but the task is not finished"
        return None

    def act(self, obs: Observation) -> Decision:
        start = time.perf_counter()
        log = {"episode": self.episode, "step": obs.step, "planner_s": 0.0, "check_s": 0.0}
        why = self._replan_reason(obs, log)
        if why is None and self.lazy and not self.planned:
            fast = decide(self.backbone, obs)
            if fast.confidence >= self.threshold:
                return self._finish(fast, fast.confidence, None, obs, log, start)
            why = "the agent is unsure what to do next"
        if why and self.calls_this_episode < self.max_calls:
            failed = self.index if self.planned and self.index < len(self.plan) else None
            t = time.perf_counter()
            new_plan = self.planner.plan(obs, self.plan, failed, why)
            log.update(planner_s=time.perf_counter() - t, replan=why, plan=[asdict(s) for s in new_plan])
            self.calls_this_episode += 1
            self.planned = True
            if new_plan:
                self.plan, self.index, self.low_conf = new_plan, 0, 0
        subgoal = self.plan[self.index] if self.index < len(self.plan) else None
        acting_obs = replace(obs, task=f"{obs.task}\nCurrent step: {subgoal.do}") if subgoal else obs
        decision, confidence = decide_or_escalate(self.backbone, self.remote, self.threshold, acting_obs)
        return self._finish(decision, confidence, subgoal, obs, log, start)

    def _finish(self, decision: Decision, confidence: float, subgoal: Subgoal | None,
                obs: Observation, log: dict, start: float) -> Decision:
        self.low_conf = self.low_conf + 1 if confidence < self.threshold else 0
        self.last_key = _screen_key(obs)
        log.update(subgoal=subgoal.do if subgoal else None, confidence=confidence,
                   escalated=decision.escalated, action=decision.action.type.value)
        decision = replace(decision, latency_s=time.perf_counter() - start)
        log["latency_s"] = decision.latency_s
        self.step_log.append(log)
        if decision.action.type == ActionType.DONE:
            self.last_key = None
        return decision
