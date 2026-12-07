"""Collect successful teacher sessions into step-level SFT records.

    uv run scripts/teacher_export.py                # -> data/teacher/traces.jsonl
    uv run scripts/teacher_export.py --include-failed --out data/teacher/all_steps.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ddcu.teacher.export import TRACES_PATH, collect, write_jsonl
from ddcu.teacher.session import EPISODE_FILE, SESSIONS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions-dir", type=Path, default=SESSIONS_DIR)
    parser.add_argument("--out", type=Path, default=TRACES_PATH)
    parser.add_argument("--include-failed", action="store_true")
    args = parser.parse_args()

    episodes = [json.loads(p.read_text()) for p in args.sessions_dir.glob(f"*/{EPISODE_FILE}")]
    outcomes = Counter(
        "success" if e["success"] else ("failed" if e["done"] else "unfinished") for e in episodes
    )
    records = collect(args.sessions_dir, only_success=not args.include_failed)
    count = write_jsonl(records, args.out)
    print(f"sessions: {dict(outcomes)}")
    print(f"wrote {count} step records from {len({(r['task'], r['seed']) for r in records})} "
          f"episodes to {args.out}")
    print(f"steps by group: {dict(Counter(r['group'] for r in records))}")


if __name__ == "__main__":
    main()
