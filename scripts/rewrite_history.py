"""Re-render the action history of saved trace records in the current format (ddcu.env.history).

    uv run scripts/rewrite_history.py data/factory/traces_train.jsonl data/teacher/traces_v2_train.jsonl

Writes <name>_h2.jsonl next to each input. Records are grouped into episodes by (source, task,
seed); a record keeps its old history when an earlier step of its episode is missing, or when its
episode has two records for one step.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ddcu.env.history import rewrite_episode_histories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.traces:
        records = [json.loads(line) for line in path.open()]
        episodes: dict[tuple, list[dict]] = defaultdict(list)
        for record in records:
            episodes[(record.get("source"), record["task"], record.get("seed"))].append(record)
        rewritten = 0
        for episode in episodes.values():
            if len({r["step"] for r in episode}) == len(episode):
                rewritten += rewrite_episode_histories(episode)
        out = path.with_name(f"{path.stem}_h2.jsonl")
        with out.open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        print(f"{path}: {rewritten}/{len(records)} records rewritten -> {out}")


if __name__ == "__main__":
    main()
