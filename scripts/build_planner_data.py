"""Planner SFT records from labelled subgoals, so our own model can replace the remote planner.

For every step t of a fully labelled episode in data/subgoals/train.jsonl (scripts/label_subgoals.py),
writes a "text" record: the screenshot plus the exact planner prompt PlannerPolicy sends
(`ddcu.model.planner.plan_prompt`, task without the "Current step" line), and as target the JSON
list of the remaining subgoals t..end. The val-split key matches the trace records' (task_seed).

    uv run python scripts/build_planner_data.py --out data/subgoals/planner_train.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from ddcu.env.storage import observation_from_dict
from ddcu.model.planner import plan_prompt

SUFFIX = "\nCurrent step: "


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subgoals", type=Path, default=Path("data/subgoals/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/subgoals/planner_train.jsonl"))
    args = parser.parse_args()

    episodes = defaultdict(list)
    for record in map(json.loads, args.subgoals.open()):
        episodes[record["screenshot"].rsplit("/", 1)[0]].append(record)

    count = 0
    with args.out.open("w") as f:
        for steps in episodes.values():
            steps.sort(key=lambda r: r["step"])
            if [r["step"] for r in steps] != list(range(steps[0]["step"], steps[0]["step"] + len(steps))):
                continue  # a gap: a step was dropped from the traces, so "remaining" would be wrong
            for t, record in enumerate(steps):
                observation = dict(record["observation"])
                observation["task"] = observation["task"].split(SUFFIX)[0]
                obs = observation_from_dict(observation, Image.new("RGB", (1, 1)))
                remaining = [s["subgoal"] for s in steps[t:]]
                f.write(json.dumps({
                    "kind": "text", "image": record["screenshot"],
                    "prompt": plan_prompt(obs, [], None, ""),
                    "target": json.dumps(remaining),
                    "source": "planner", "task": f"{record['task']}_{record['seed']}",
                }) + "\n")
                count += 1
    print(f"{count} planner records from {len(episodes)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
