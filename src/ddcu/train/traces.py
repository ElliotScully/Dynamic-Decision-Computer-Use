"""Self-generated SFT traces: our own always-reason rollouts on training seeds.

Each episode is saved as a teacher-style session directory (`episode.json` plus
`step_NNN.png`/`.json` per step), so `ddcu.teacher.export.session_records` turns
it into step records in exactly the teacher format: successful episodes only,
minus steps that left the screen unchanged. Records carry `source: "self"`.

Self reasoning ends with the model's own `Answer: <label>` line. It is stripped
like the teacher's (the SFT target adds it back), and steps where the model never
wrote a parseable answer (cut off at max_new_tokens) are dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.storage import observation_to_dict, save_observation
from ddcu.env.tasks import TASK_GROUPS
from ddcu.eval.rollout import run_episode
from ddcu.model.prompts import build_choices
from ddcu.teacher.export import collect
from ddcu.teacher.session import EPISODE_FILE, action_to_dict, choices_summary, clean_reasoning
from ddcu.types import Decision, EpisodeResult, Observation, Policy

SELF_SESSIONS_DIR = Path("data/self/sessions")
SELF_TRACES_PATH = Path("data/self/traces.jsonl")


class RecordingPolicy:
    """Wraps a policy and keeps every (observation, decision) of the current episode."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.steps: list[tuple[Observation, Decision]] = []

    def reset(self) -> None:
        self.policy.reset()
        self.steps = []

    def act(self, obs: Observation) -> Decision:
        decision = self.policy.act(obs)
        self.steps.append((obs, decision))
        return decision


def write_episode(session_dir: Path, steps: list[tuple[Observation, Decision]], result: EpisodeResult,
                  tokenizer, max_steps: int) -> dict:
    """Save a finished rollout as a session directory (the layout `export` reads)."""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    step_records = []
    for obs, decision in steps:
        name = f"step_{obs.step:03d}"
        save_observation(obs, session_dir / name)
        choices = build_choices(obs, tokenizer)
        label = next(c.label for c in choices if c.action == decision.action)
        step_records.append({
            "step": obs.step,
            "screenshot": f"{name}.png",
            "observation": observation_to_dict(obs),
            "choices": choices_summary(choices),
            "label": label,
            "action": action_to_dict(decision.action),
            "reasoning": decision.reasoning or "",
        })
    episode = {
        "task": result.task_name,
        "seed": result.seed,
        "group": TASK_GROUPS.get(result.task_name, "other"),
        "max_steps": max_steps,
        "steps": step_records,
        "current": None,
        "done": True,
        "reward": result.reward,
        "success": result.success,
    }
    (session_dir / EPISODE_FILE).write_text(json.dumps(episode, indent=2))
    return episode


def harvest_episode(env: MiniWoBEnv, policy: Policy, tokenizer, task: str, seed: int,
                    session_dir: Path, max_steps: int) -> dict:
    recorder = RecordingPolicy(policy)
    result = run_episode(env, recorder, task, seed, max_steps)
    return write_episode(session_dir, recorder.steps, result, tokenizer, max_steps)


def _answered_reasoning(reasoning: str, label: str) -> str | None:
    """Reasoning without its final Answer line, or None if there is no usable one."""
    try:
        cleaned = clean_reasoning(reasoning, label)
    except ValueError:  # empty, or the Answer line names another label
        return None
    # Unchanged means there was no Answer line: generation was cut off and the
    # action came from the fallback readout.
    return cleaned if cleaned != reasoning.strip() else None


def self_records(sessions_dir: Path = SELF_SESSIONS_DIR) -> list[dict]:
    """Teacher-format step records of the successful self episodes."""
    records = []
    for record in collect(sessions_dir, source="self"):
        reasoning = _answered_reasoning(record["reasoning"], record["label"])
        if reasoning is not None:
            records.append({**record, "reasoning": reasoning})
    return records
