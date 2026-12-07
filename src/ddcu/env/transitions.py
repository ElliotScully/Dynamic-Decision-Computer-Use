"""Paired (before, action, after) transitions on clean and bug-injected pages.

For each step of a recorded gold episode, the same seeded prefix is replayed
several times and the step is executed as a different variant:

- gold: the gold action on the clean page -> clean;
- bug: the gold action with one injected bug -> bug:<family>, kept only if it
  fired and the screen differs from the clean run's;
- benign_delay: the gold action whose effect arrives within the deadline -> clean;
- lookalike: a look-alike element instead of the gold one, clean page -> agent_mistake;
- unfired_bug: the look-alike action on a page with a bug on the gold target,
  which must not fire -> agent_mistake;
- validation: clicking submit before filling a field, on a validating page -> agent_mistake;
- intended_noop: clicking the previous gold step's element again (re-selecting
  a radio, re-opening the open tab, clicking the field just typed into), kept
  only if the screen stays the same -> clean.

Every screen is read DEADLINE_MS after the action. Records go to
<out>/transitions.jsonl and screenshots to <out>/images/<pair_id>/.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ddcu.env import bugs
from ddcu.env.bugs import DEADLINE_MS, LATE_MS, Injection
from ddcu.env.miniwob_env import MiniWoBEnv, describe_action
from ddcu.env.storage import action_from_dict, action_to_dict, observation_to_dict
from ddcu.types import Action, ActionType, Observation

# A pixel counts as changed if a channel moves by more than PIXEL_TOLERANCE; a
# screen counts as changed if more than VISIBLE_PX pixels did.
PIXEL_TOLERANCE = 24
VISIBLE_PX = 8


@dataclass
class Plan:
    """How many variants to try per gold step."""

    bugs_per_step: int = 1
    max_bug_tries: int = 3
    p_lookalike: float = 0.6
    p_benign_delay: float = 0.4
    p_unfired_bug: float = 0.25


@dataclass
class StepRun:
    before: Observation
    after: Observation
    reward: float
    terminated: bool
    fired: bool = False
    settled: Observation | None = None  # screen after LATE_MS, for late-update bugs


def changed_mask(a: Image.Image, b: Image.Image) -> np.ndarray:
    if a.size != b.size:
        return np.ones((max(a.height, b.height), max(a.width, b.width)), dtype=bool)
    diff = np.abs(np.asarray(a.convert("RGB"), dtype=np.int16) - np.asarray(b.convert("RGB"), dtype=np.int16))
    return diff.max(axis=-1) > PIXEL_TOLERANCE


def changed_pixels(a: Image.Image, b: Image.Image) -> int:
    return int(changed_mask(a, b).sum())


def act(env: MiniWoBEnv, action: Action) -> tuple[Observation, float, bool]:
    """Execute `action` and read the screen at the deadline."""
    obs, reward, terminated, _, _ = env.step(action)
    if terminated:
        return obs, reward, terminated
    time.sleep(DEADLINE_MS / 1000)
    return env.observe()


def run_step(env: MiniWoBEnv, task: str, seed: int, prefix: list[Action], action: Action,
             injection: Injection | None = None) -> StepRun | None:
    """Reset, replay `prefix`, install `injection`, then execute `action`.
    None if the prefix ends the episode or the injection can't be installed."""
    obs = env.reset(task, seed)
    bugs.stabilize_page(env)
    for step_action in prefix:
        obs, _, terminated = act(env, step_action)
        if terminated:
            return None
    if injection is not None and not bugs.install(env, injection):
        return None
    after, reward, terminated = act(env, action)
    run = StepRun(obs, after, reward, terminated)
    if injection is not None:
        run.fired = bugs.fired(env)
        if injection.variant == "late" and not terminated:
            time.sleep((LATE_MS - DEADLINE_MS + 300) / 1000)
            run.settled, run.reward, run.terminated = env.observe()
    return run


def replay_clean(env: MiniWoBEnv, episode: list[dict]) -> list[StepRun]:
    """Gold steps on the clean page, stopping where the replay stops matching
    the recorded observation (or the episode ends early)."""
    task, seed = episode[0]["task"], episode[0]["seed"]
    obs = env.reset(task, seed)
    bugs.stabilize_page(env)
    runs = []
    for record in episode:
        action = action_from_dict(record["action"])
        if not _same_targets(obs, record["observation"], action):
            break
        after, reward, terminated = act(env, action)
        runs.append(StepRun(obs, after, reward, terminated))
        if terminated:
            break
        obs = after
    return runs


def _same_targets(obs: Observation, recorded: dict, action: Action) -> bool:
    """The replayed screen poses the same task and the action's candidates are
    the same elements (role and text) as when recorded. Whole candidate lists
    are not compared: older traces lack containers that are now appended."""
    if obs.task != recorded["task"]:
        return False
    for index in (action.candidate, action.target):
        if index is None:
            continue
        if index >= len(obs.candidates) or index >= len(recorded["candidates"]):
            return False
        now, then = obs.candidates[index], recorded["candidates"][index]
        if (now.role, now.text) != (then["role"], then["text"]):
            return False
    return True


def contiguous_episodes(rows: list[dict]) -> list[list[dict]]:
    """Group trace rows by (task, seed); keep each episode's steps 0..k-1 up to
    the first gap (dropped steps can't be replayed past)."""
    episodes: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        episodes.setdefault((row["task"], row["seed"]), []).append(row)
    result = []
    for steps in episodes.values():
        steps.sort(key=lambda r: r["step"])
        kept = []
        for expected, row in enumerate(steps):
            if row["step"] != expected:
                break
            kept.append(row)
        if kept:
            result.append(kept)
    return result


class EpisodeCollector:
    def __init__(self, env: MiniWoBEnv, out_dir: Path, split: str, plan: Plan):
        self.env, self.out_dir, self.split, self.plan = env, out_dir, split, plan
        self.stats: Counter = Counter()
        self.bug_counts: Counter = Counter()  # recorded bugs per family, to balance families

    def collect(self, episode: list[dict]) -> list[dict]:
        task, seed = episode[0]["task"], episode[0]["seed"]
        clean_runs = replay_clean(self.env, episode)
        if len(clean_runs) < len(episode):
            self.stats["steps_not_replayed"] += len(episode) - len(clean_runs)
        gold = [action_from_dict(r["action"]) for r in episode]
        records = []
        for step, clean in enumerate(clean_runs):
            pair_id = f"{task}_{seed}_{step}"
            images = self.out_dir / "images" / pair_id
            images.mkdir(parents=True, exist_ok=True)
            clean.before.screenshot.save(images / "before.png")
            base = {"pair_id": pair_id, "task": task, "seed": seed, "step": step, "split": self.split,
                    "gold_action": action_to_dict(gold[step]), "deadline_ms": DEADLINE_MS,
                    "before": str(images.relative_to(self.out_dir) / "before.png")}
            records.append(self._record(base, images, "gold", gold[step], clean, "clean"))
            rng = random.Random(pair_id)
            previous = (bugs.target_candidate(gold[step - 1], clean_runs[step - 1].before.candidates)
                        if step > 0 else None)
            repeat_ref = previous.ref if previous is not None else None
            records += self._variants(base, images, task, seed, gold[:step], gold[step], clean, rng)
            records += self._intended_noop(base, images, task, seed, gold[:step], gold[step], clean, repeat_ref)
        self.stats["transitions"] += len(records)
        return records

    def _variants(self, base, images, task, seed, prefix, action, clean: StepRun, rng) -> list[dict]:
        candidates = clean.before.candidates
        records = []
        options = bugs.bug_options(action, candidates, rng)
        # Rarest family first: dead_control applies everywhere, wrong_value rarely.
        options.sort(key=lambda o: (self.bug_counts[o.family], rng.random()))
        visible = 0
        for injection in options[: self.plan.max_bug_tries]:
            if visible >= self.plan.bugs_per_step:
                break
            run = self._run(task, seed, prefix, action, injection, clean)
            if run is None:
                continue
            if not run.fired:
                self.stats["bug_unfired"] += 1
            elif changed_pixels(run.after.screenshot, clean.after.screenshot) <= VISIBLE_PX:
                self.stats[f"bug_invisible:{injection.family}"] += 1
            else:
                records.append(self._record(base, images, "bug", action, run, injection.label, injection))
                visible += 1
                self.bug_counts[injection.family] += 1

        mistake = bugs.mistake_action(action, candidates)
        if mistake is not None and rng.random() < self.plan.p_lookalike:
            run = self._run(task, seed, prefix, mistake, None, clean)
            if run is not None:
                records.append(self._record(base, images, "lookalike", mistake, run, "agent_mistake"))

        if mistake is not None and options and rng.random() < self.plan.p_unfired_bug:
            injection = rng.choice(options)
            run = self._run(task, seed, prefix, mistake, injection, clean)
            if run is not None and run.fired:
                self.stats["unfired_bug_fired"] += 1  # the look-alike sits inside the trigger
            elif run is not None:
                records.append(self._record(base, images, "unfired_bug", mistake, run, "agent_mistake", injection))

        delay = bugs.benign_delay(action, candidates)
        if delay is not None and rng.random() < self.plan.p_benign_delay:
            run = self._run(task, seed, prefix, action, delay, clean)
            if run is not None and changed_pixels(run.after.screenshot, clean.after.screenshot) > VISIBLE_PX:
                self.stats["benign_delay_unsettled"] += 1
            elif run is not None:
                records.append(self._record(base, images, "benign_delay", action, run, "clean", delay))

        submit = bugs.premature_submit(action, candidates)
        if submit is not None:
            click, validation = submit
            run = self._run(task, seed, prefix, click, validation, clean)
            if run is not None:
                records.append(self._record(base, images, "validation", click, run, "agent_mistake", validation))
        return records

    def _intended_noop(self, base, images, task, seed, prefix, action, clean: StepRun,
                       repeat_ref: int | None) -> list[dict]:
        """Click the previous step's element again; refs are stable within an episode."""
        target = bugs.target_candidate(action, clean.before.candidates)
        repeat = next((c for c in clean.before.candidates if c.ref == repeat_ref), None)
        if repeat is None or (target is not None and target.ref == repeat.ref):
            return []
        click = Action(ActionType.CLICK, candidate=repeat.index)
        run = self._run(task, seed, prefix, click, None, clean)
        if run is None:
            return []
        if run.terminated or changed_pixels(run.before.screenshot, run.after.screenshot) > VISIBLE_PX:
            self.stats["repeat_not_noop"] += 1
            return []
        return [self._record(base, images, "intended_noop", click, run, "clean")]

    def _run(self, task, seed, prefix, action, injection, clean: StepRun) -> StepRun | None:
        run = run_step(self.env, task, seed, prefix, action, injection)
        if run is None:
            self.stats["run_failed"] += 1
            return None
        if changed_pixels(run.before.screenshot, clean.before.screenshot) > VISIBLE_PX:
            self.stats["prefix_mismatch"] += 1  # the replayed prefix drifted from the clean run
            return None
        return run

    def _record(self, base: dict, images: Path, kind: str, action: Action, run: StepRun, label: str,
                injection: Injection | None = None) -> dict:
        name = kind if injection is None else f"{kind}_{injection.family}_{injection.variant}"
        after_path = images / f"{name}.png"
        run.after.screenshot.save(after_path)
        settled_path = None
        if run.settled is not None:
            settled_path = images / f"{name}_settled.png"
            run.settled.screenshot.save(settled_path)
        noop = changed_pixels(run.before.screenshot, run.after.screenshot) <= VISIBLE_PX
        hard_negative = kind if kind in ("benign_delay", "lookalike", "unfired_bug", "validation",
                                         "intended_noop") else None
        if kind == "gold" and noop:
            hard_negative = "intended_noop"
        before_obs = run.before
        return {
            **base,
            "id": f"{base['pair_id']}:{name}",
            "kind": kind,
            "label": label,
            "hard_negative": hard_negative,
            "action": action_to_dict(action),
            "action_desc": describe_action(action, before_obs.candidates),
            "injection": injection.to_dict() if injection is not None else None,
            "fired": run.fired,
            "after": str(after_path.relative_to(self.out_dir)),
            "after_settled": str(settled_path.relative_to(self.out_dir)) if settled_path else None,
            "candidates_before": observation_to_dict(before_obs)["candidates"],
            "candidates_after": observation_to_dict(run.after)["candidates"],
            "reward": run.reward,
            "terminated": run.terminated,
            "screen_changed": not noop,
        }
