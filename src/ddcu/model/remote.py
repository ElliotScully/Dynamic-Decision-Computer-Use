"""Escalate low-confidence steps to a larger remote model instead of local reasoning.

Jev-style deployment: the local 2B decide head answers most steps in one pass,
and hard steps go to a stronger model (e.g. Qwen3.8-27B through OpenRouter). The
remote model sees the same screenshot, prompt and lettered choices as the
teacher, so its answer maps onto the same typed choices.
"""

from __future__ import annotations

import io
import time
from dataclasses import replace

from ddcu.model import prompts
from ddcu.model.backbone import Backbone
from ddcu.model.decide import decide
from ddcu.teacher.driver import INSTRUCTIONS
from ddcu.teacher.session import ANSWER_LINE, prompt_text
from ddcu.types import Decision, Observation


class TeacherRemote:
    """A chat teacher (ddcu.teacher.api client) answering the reason prompt with `Answer: X`.

    `answer` returns None when the reply has no valid label.
    """

    def __init__(self, teacher):
        self.teacher = teacher
        self.cost_usd = 0.0

    def answer(self, obs: Observation, choices: list[prompts.Choice]) -> Decision | None:
        png = io.BytesIO()
        obs.screenshot.save(png, format="PNG")
        reply = self.teacher.ask(INSTRUCTIONS + "\n" + prompt_text(obs, choices), png.getvalue())
        self.cost_usd += reply.cost_usd(self.teacher.model)
        match = ANSWER_LINE.search(reply.text.strip())
        label = match.group(1).strip("`.*") if match else None
        chosen = next((c for c in choices if c.label == label), None)
        if chosen is None:
            return None
        return Decision(
            action=chosen.action,
            confidence=0.0,
            path="reason",
            reasoning=reply.text,
            tokens_generated=reply.output_tokens,
            input_tokens=reply.input_tokens,
            latency_s=reply.latency_s,
        )


class RemoteEscalationPolicy:
    """Decide locally; if confidence < threshold, ask `remote` (TeacherRemote or
    ddcu.model.d1.D1Remote), keeping the local answer when the remote one is unusable."""

    def __init__(self, backbone: Backbone, remote, threshold: float):
        self.backbone, self.remote, self.threshold = backbone, remote, threshold

    @property
    def remote_cost_usd(self) -> float:  # running total, for reporting
        return self.remote.cost_usd

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> Decision:
        return decide_or_escalate(self.backbone, self.remote, self.threshold, obs)[0]


def decide_or_escalate(backbone: Backbone, remote, threshold: float, obs: Observation) -> tuple[Decision, float]:
    """Local decide, then `remote` when its confidence < threshold.

    Returns the decision (which keeps the local confidence) and the confidence of
    whichever model answered (the remote's own, 0.0 for TeacherRemote).
    """
    fast = decide(backbone, obs)
    if remote is None or fast.confidence >= threshold:
        return fast, fast.confidence
    start = time.perf_counter()
    slow = remote.answer(obs, prompts.build_choices(obs, backbone.tokenizer))
    if slow is None:
        return fast, fast.confidence
    return replace(
        slow,
        confidence=fast.confidence,
        path="reason",
        input_tokens=fast.input_tokens + slow.input_tokens,
        visual_tokens=fast.visual_tokens,
        latency_s=fast.latency_s + time.perf_counter() - start,
        escalated=True,
    ), slow.confidence
