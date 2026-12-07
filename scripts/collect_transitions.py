"""Collect paired clean / bug-injected / agent-mistake transitions by replaying
gold MiniWoB traces (see ddcu.env.transitions and ddcu.env.bugs).

Train split (training data; train tasks only):
    CUDA_VISIBLE_DEVICES= uv run python scripts/collect_transitions.py --workers 4

Held-out split (benchmark only, never for training; read by scripts/eval_bugs.py):
    CUDA_VISIBLE_DEVICES= uv run python scripts/collect_transitions.py --split heldout \
        --traces data/teacher/heldout_traces.jsonl --out data/transitions/heldout
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ddcu.env.miniwob_env import MiniWoBEnv
from ddcu.env.tasks import HELDOUT_TASKS, NON_REPLAYABLE_TASKS, TRAIN_TASKS
from ddcu.env.transitions import EpisodeCollector, Plan, contiguous_episodes


def collect_task(args: tuple) -> tuple[list[dict], Counter, float]:
    episodes, out_dir, split, plan = args
    start = time.time()
    with MiniWoBEnv() as env:
        collector = EpisodeCollector(env, out_dir, split, plan)
        records = []
        for episode in episodes:
            try:
                records += collector.collect(episode)
            except Exception as error:  # one broken episode shouldn't stop a task
                collector.stats[f"error:{type(error).__name__}"] += 1
    return records, collector.stats, time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "heldout"], default="train")
    parser.add_argument("--traces", type=Path, default=Path("data/teacher/traces_v2_train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/transitions/train"))
    parser.add_argument("--tasks", nargs="*", help="limit to these tasks")
    parser.add_argument("--episodes-per-task", type=int, default=None, help="cap, for a quick sample")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bugs-per-step", type=int, default=Plan.bugs_per_step)
    args = parser.parse_args()

    allowed = set(TRAIN_TASKS if args.split == "train" else HELDOUT_TASKS) - NON_REPLAYABLE_TASKS
    if args.tasks:
        allowed &= set(args.tasks)
    rows = [json.loads(line) for line in args.traces.open()]
    by_task: dict[str, list[list[dict]]] = {}
    for episode in contiguous_episodes([r for r in rows if r["task"] in allowed]):
        by_task.setdefault(episode[0]["task"], []).append(episode)
    if args.episodes_per_task:
        by_task = {task: eps[: args.episodes_per_task] for task, eps in by_task.items()}
    print(f"{len(by_task)} tasks, {sum(map(len, by_task.values()))} episodes "
          f"({args.split}, from {args.traces})")

    args.out.mkdir(parents=True, exist_ok=True)
    plan = Plan(bugs_per_step=args.bugs_per_step)
    jobs = [(episodes, args.out, args.split, plan) for episodes in by_task.values()]
    stats: Counter = Counter()
    start, written = time.time(), 0
    with (args.out / "transitions.jsonl").open("w") as f, ProcessPoolExecutor(args.workers) as pool:
        for task, (records, task_stats, seconds) in zip(by_task, pool.map(collect_task, jobs)):
            for record in records:
                f.write(json.dumps(record) + "\n")
            written += len(records)
            stats.update(task_stats)
            print(f"{task}: {len(records)} transitions in {seconds:.0f} s", flush=True)
    elapsed = time.time() - start

    records = [json.loads(line) for line in (args.out / "transitions.jsonl").open()]
    summary = {
        "split": args.split,
        "transitions": written,
        "labels": dict(Counter(r["label"] for r in records)),
        "kinds": dict(Counter(r["kind"] for r in records)),
        "bug_variants": dict(Counter(f"{r['injection']['family']}/{r['injection']['variant']}"
                                     for r in records if r["kind"] == "bug")),
        "hard_negatives": dict(Counter(r["hard_negative"] for r in records if r["hard_negative"])),
        "stats": dict(stats),
        "seconds": round(elapsed, 1),
        "workers": args.workers,
        "transitions_per_s": round(written / elapsed, 2),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
