"""Check every task of the suite: it resets, its choices fit the label pool, and
replaying the same actions reproduces the same screens.

Replay is checked the way teacher sessions use it: one random-choice rollout in
browser A, the same actions in a fresh browser B, and again in browser A after
another episode (state left over from earlier episodes). The observation JSON
and choices must match at every step. Tasks that fail belong in
`ddcu.env.tasks.NON_REPLAYABLE_TASKS`.

    CUDA_VISIBLE_DEVICES= uv run python scripts/check_tasks.py --out data/task_check.json
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.storage import observation_to_dict
from ddcu.env.tasks import TASK_GROUPS
from ddcu.model.prompts import _label_pool, build_choices
from ddcu.teacher.session import choices_summary, load_tokenizer
from ddcu.types import ActionType

STEPS = 5


def _rollout(env, tokenizer, task, seed, labels=None):
    """Play random choices (or replay `labels`); return the labels and per-step records."""
    rng = random.Random(f"{task}:{seed}")
    obs = env.reset(task, seed)
    records, played = [], []
    for step in range(STEPS):
        choices = build_choices(obs, tokenizer)
        records.append((observation_to_dict(obs), choices_summary(choices)))
        if labels is None:
            choice = rng.choice([c for c in choices if c.action.type != ActionType.DONE])
        elif step < len(labels):
            choice = next((c for c in choices if c.label == labels[step]), None)
            if choice is None:  # fewer choices than when recorded; the records differ
                break
        else:
            break
        played.append(choice.label)
        obs, _, terminated, truncated, _ = env.step(choice.action)
        if terminated or truncated:
            break
    return played, records


def _first_difference(first, replayed, seed) -> str:
    for step, ((obs_a, choices_a), (obs_b, choices_b)) in enumerate(zip(first, replayed)):
        for key in obs_a:
            if obs_a[key] != obs_b[key]:
                if key == "candidates":
                    pairs = zip(obs_a[key], obs_b[key])
                    diff = next(((a, b) for a, b in pairs if a != b), (len(obs_a[key]), len(obs_b[key])))
                    return f"seed {seed} step {step} candidates: {diff}"
                return f"seed {seed} step {step} {key}: {obs_a[key]!r} vs {obs_b[key]!r}"
        if choices_a != choices_b:
            return f"seed {seed} step {step}: choices differ"
    return f"seed {seed}: replay has {len(replayed)} steps, not {len(first)}"


def check_tasks(tasks: list[str], seeds: list[int]) -> list[dict]:
    tokenizer = load_tokenizer()
    pool = len(_label_pool(tokenizer))
    reports = []
    with MiniWoBEnv() as env_a, MiniWoBEnv() as env_b:
        for task in tasks:
            report = {"task": task, "replayable": True, "max_choices": 0, "label_pool": pool,
                      "first_difference": None, "error": None}
            try:
                for seed in seeds:
                    labels, first = _rollout(env_a, tokenizer, task, seed)
                    _, second = _rollout(env_b, tokenizer, task, seed, labels)
                    _, third = _rollout(env_a, tokenizer, task, seed, labels)
                    for replayed in (second, third):
                        if replayed != first and report["first_difference"] is None:
                            report["first_difference"] = _first_difference(first, replayed, seed)
                    report["replayable"] &= first == second == third
                    report["max_choices"] = max([report["max_choices"]] + [len(c) for _, c in first])
            except Exception as exc:  # report and keep checking the other tasks
                report["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            reports.append(report)
            print(json.dumps(report), flush=True)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASK_GROUPS))
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("data/task_check.json"))
    args = parser.parse_args()

    chunks = [args.tasks[i::args.workers] for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = [r for chunk in pool.map(check_tasks, chunks, [args.seeds] * len(chunks)) for r in chunk]
    reports.sort(key=lambda r: r["task"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=1))
    bad = [r["task"] for r in reports if not r["replayable"] or r["error"]]
    print(f"{len(reports)} tasks checked; not replayable or failing: {bad}")


if __name__ == "__main__":
    main()
