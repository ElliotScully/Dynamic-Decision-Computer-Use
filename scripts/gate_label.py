"""S4: label trace states with decide/reason correctness and gate features.

Runs the SFT model's decide readout (and, unless --no-reason, the reason path) on
every selected trace record and writes <out>.jsonl plus <out>.hidden.npy.

sft-a was trained on every record outside the val split, so by default only the
val split is labelled. For traces on fresh seeds the model never saw, use --split all.

    uv run scripts/gate_label.py --adapter checkpoints/sft/sft-a/adapter --out data/gate/sft-a_val.jsonl
    uv run scripts/gate_label.py --traces data/teacher/fresh.jsonl --split all --out data/gate/sft-a_fresh.jsonl
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ddcu.gate.features import save_rows
from ddcu.gate.labels import label_record
from ddcu.model.backbone import Backbone, BackboneConfig
from ddcu.train.sft_data import is_val, load_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, nargs="+",
                        default=[Path("data/teacher/traces.jsonl"), Path("data/self/traces.jsonl")])
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--split", choices=["val", "all"], default="val",
                        help="val: only the SFT held-out episodes (crc32 rule of ddcu.train.sft_data)")
    parser.add_argument("--val-percent", type=int, default=10, help="must match the SFT run's --val-percent")
    parser.add_argument("--adapter", type=Path, default=Path("checkpoints/sft/sft-a/adapter"))
    parser.add_argument("--no-reason", action="store_true", help="skip the reason path (calibration only)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = load_records(args.traces, args.data_root)
    if args.split == "val":
        records = [r for r in records if is_val(r, args.val_percent)]
    records = records[: args.limit]
    print(f"labelling {len(records)} states -> {args.out}")

    backbone = Backbone(BackboneConfig(adapter_path=str(args.adapter), device=args.device))
    rows, hidden, skipped = [], [], 0
    start = time.perf_counter()
    for i, record in enumerate(records, 1):
        try:
            row, h = label_record(backbone, record, not args.no_reason, args.max_new_tokens)
        except ValueError as e:  # choices changed since the trace was recorded
            print(f"skip: {e}")
            skipped += 1
            continue
        rows.append(row)
        hidden.append(h)
        if i % 20 == 0 or i == len(records):
            save_rows(rows, hidden, args.out)
            decide_acc = sum(r["decide_correct"] for r in rows) / len(rows)
            print(f"{i}/{len(records)}  decide acc {decide_acc:.3f}  {time.perf_counter() - start:.0f}s")
    save_rows(rows, hidden, args.out)
    print(f"wrote {len(rows)} rows ({skipped} skipped) to {args.out}")


if __name__ == "__main__":
    main()
