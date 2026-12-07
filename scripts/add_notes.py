"""Give oracle trace records a short note as their reasoning, from the oracle's own hints.

    uv run python scripts/add_notes.py data/factory/traces_train_h2.jsonl data/factory/notes_train_h2.jsonl

Factory and DAgger records carry the oracle's `step_text` (what to do next) and often `expect`
(what the screen shows once it is done), and have no reasoning. The note is

    Next: <step_text>. Expect: <expect>

so the reason path writes ~15-25 tokens before its answer. Records without `step_text` are copied
unchanged. No outside model is involved: the notes are the apps' own oracle text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def note(record: dict) -> str:
    text = f"Next: {record['step_text'].rstrip('.')}."
    if expect := record.get("expect"):
        text += f" Expect: {expect.strip()}"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    count = 0
    with args.src.open() as src, args.dst.open("w") as dst:
        for line in src:
            record = json.loads(line)
            if record.get("step_text"):
                record["reasoning"] = note(record)
                count += 1
            dst.write(json.dumps(record) + "\n")
    print(f"{count} notes -> {args.dst}")


if __name__ == "__main__":
    main()
