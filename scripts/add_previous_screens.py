"""Add `previous_screenshot` to trace records: the screen before the step's last action.

    uv run scripts/add_previous_screens.py data/factory/traces_train_h2.jsonl ...

Writes <name>_prev.jsonl next to each input. A record at step k of a session saved as
.../step_<k>.png gets .../step_<k-1>.png when that file exists (oracle and teacher sessions hold
every step; DAgger sessions only the kept ones, so the first kept step of an episode has none).
Records of step 0, and ones without such a session layout, are left without it.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STEP_FILE = re.compile(r"^(.*step_)(\d+)(\.png)$")


def previous_path(screenshot: str) -> str | None:
    match = STEP_FILE.match(screenshot)
    if not match or int(match.group(2)) == 0:
        return None
    prefix, step, suffix = match.groups()
    path = f"{prefix}{int(step) - 1:0{len(step)}d}{suffix}"
    return path if Path(path).exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.traces:
        out = path.with_name(f"{path.stem}_prev.jsonl")
        added = total = 0
        with path.open() as src, out.open("w") as dst:
            for line in src:
                record = json.loads(line)
                total += 1
                if "screenshot" in record and (prev := previous_path(record["screenshot"])):
                    record["previous_screenshot"] = prev
                    added += 1
                dst.write(json.dumps(record) + "\n")
        print(f"{path}: {added}/{total} records with a previous screen -> {out}")


if __name__ == "__main__":
    main()
