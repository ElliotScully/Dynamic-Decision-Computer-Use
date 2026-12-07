"""Bug-verdict benchmark on held-out MiniWoB tasks with seeded bugs.

Scores verdict functions (before, action, after -> clean | agent_mistake |
bug:<family>) on transitions from held-out tasks. Build that set first:

    CUDA_VISIBLE_DEVICES= uv run python scripts/collect_transitions.py --split heldout \
        --traces data/teacher/heldout_traces.jsonl --out data/transitions/heldout
    uv run python scripts/eval_bugs.py

Only the pixel-difference baselines are built in; a model's verdict function
plugs in through ddcu.eval.bug_verdicts.evaluate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ddcu.env.bugs import BUG_FAMILIES
from ddcu.env.tasks import HELDOUT_TASKS
from ddcu.eval.bug_verdicts import BASELINES, evaluate, load_transitions


def _fmt(value) -> str:
    return "–" if value is None else f"{value:.2f}"


def print_report(name: str, result: dict) -> None:
    any_bug = result["any_bug"]
    print(f"\n## {name}  (n={result['n']}, accuracy {result['accuracy']:.2f})")
    print(f"any bug: precision {_fmt(any_bug['precision'])}, recall {_fmt(any_bug['recall'])}")
    print("| bug type | support | precision | recall |\n|---|---:|---:|---:|")
    for family in BUG_FAMILIES:
        row = result["per_type"][family]
        print(f"| {family} | {row['support']} | {_fmt(row['precision'])} | {_fmt(row['recall'])} |")
    print("| false alarms on | n | rate |\n|---|---:|---:|")
    for group, row in result["false_alarm_rate"].items():
        print(f"| {group} | {row['n']} | {_fmt(row['rate'])} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/transitions/heldout"))
    parser.add_argument("--out", type=Path, default=None, help="default: <data>/eval_baselines.json")
    args = parser.parse_args()

    records = load_transitions(args.data)
    leaked = {r["task"] for r in records} - set(HELDOUT_TASKS)
    if leaked:
        raise SystemExit(f"not held-out tasks in {args.data}: {sorted(leaked)}")
    results = {name: evaluate(verdict, records, args.data) for name, verdict in BASELINES.items()}
    for name, result in results.items():
        print_report(name, result)
    out = args.out or args.data / "eval_baselines.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
