"""Download Multimodal-Mind2Web shards and convert them to SFT / benchmark records.

    uv run scripts/prepare_mind2web.py                      # train + the three test splits
    uv run scripts/prepare_mind2web.py --splits train --shards 27 --limit 0   # all of train
    uv run scripts/prepare_mind2web.py --splits test_task --shards 99 --limit 0 --root data/mind2web/full
    uv run scripts/prepare_mind2web.py --hard --splits train                # SFT-e: train_hard.jsonl
    uv run scripts/prepare_mind2web.py --hard --splits test_task test_website test_domain \
        --shards 99 --limit 0 --root data/mind2web/full

Writes data/mind2web/<split>.jsonl (records in the ddcu.teacher.export format, source
"mind2web", empty reasoning) and the cropped screenshots under data/mind2web/screens/<split>/.
The subset is deterministic: evenly spaced parquet shards, then the steps with the smallest
crc32(action_uid) up to --limit. See ddcu.data.mind2web for the conversion.

TYPE/SELECT steps whose value is not among the text options are dropped from train and kept
in test splits with solvable=false (a sure failure); the printed coverage is the share of
TYPE/SELECT steps that are solvable. --hard picks the negatives with the cross-encoder ranker
and writes <split>_hard.jsonl (source "mind2web-hard"). Screenshots are shared: the crop is
the same with or without --hard, so existing ones are kept.
"""

from __future__ import annotations

import argparse
import os
import zlib
from collections import Counter
from pathlib import Path

from ddcu.data import mind2web, rank

# Shards to download / steps to keep per split (train has 27 shards, ~290 steps each).
DEFAULT_SHARDS = {"train": 10, "test_task": 2, "test_website": 2, "test_domain": 2}
DEFAULT_LIMIT = {"train": 0, "test_task": 300, "test_website": 300, "test_domain": 300}


def prepare_split(split: str, n_shards: int, limit: int, tokenizer, root: Path = mind2web.ROOT,
                  ranker: rank.Ranker | None = None) -> list[dict]:
    screens = root / "screens" / split
    screens.mkdir(parents=True, exist_ok=True)
    source = "mind2web-hard" if ranker else "mind2web"
    records, skipped, written = [], 0, set()
    for row in mind2web.iter_rows(mind2web.shard_paths(split, n_shards)):
        converted = mind2web.convert_row(row, ranker)
        if converted is None:
            skipped += 1
            continue
        obs, action = converted
        path = screens / f"{row['action_uid']}.jpg"
        if not path.exists():
            obs.screenshot.save(path, quality=90)
            written.add(str(path))
        records.append(mind2web.to_record(row, obs, action, str(path), split, tokenizer, source))
    typing = [r for r in records if r["op"] in ("TYPE", "SELECT")]
    coverage = sum(r["solvable"] for r in typing) / max(len(typing), 1)
    if split == "train":
        records = [r for r in records if r["solvable"]]
    records.sort(key=lambda r: zlib.crc32(r["action_uid"].encode()))
    if limit:
        records = records[:limit]
    kept = {r["screenshot"] for r in records}
    for path in written - kept:
        Path(path).unlink()
    print(f"{split}: {len(records)} records ({skipped} steps skipped), ops {dict(Counter(r['op'] for r in records))}, "
          f"{len({r['annotation_id'] for r in records})} tasks, {len({r['website'] for r in records})} websites, "
          f"TYPE/SELECT value coverage {coverage:.3f} ({sum(r['solvable'] for r in typing)}/{len(typing)})")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=mind2web.SPLITS, default=list(mind2web.SPLITS))
    parser.add_argument("--shards", type=int, default=None, help="parquet shards per split (default per split)")
    parser.add_argument("--limit", type=int, default=None, help="steps kept per split, 0 = all (default per split)")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct", help="tokenizer for the choice labels")
    parser.add_argument("--root", type=Path, default=mind2web.ROOT, help="output dir for <split>.jsonl and screens/")
    parser.add_argument("--hard", action="store_true", help="cross-encoder negatives, writes <split>_hard.jsonl")
    args = parser.parse_args()
    # Shards go to mind2web.CACHE_DIR; keep the xet chunk cache there too (off /home).
    os.environ.setdefault("HF_XET_CACHE", str((mind2web.CACHE_DIR / "xet").resolve()))

    from ddcu.model.backbone import BackboneConfig, load_processor
    from ddcu.teacher.export import write_jsonl

    tokenizer = load_processor(BackboneConfig(model_id=args.model_id)).tokenizer
    # Small batches keep the cross-encoder's GPU memory low (the GPU may be shared).
    ranker = rank.CrossEncoderRanker(batch_size=64) if args.hard else None
    for split in args.splits:
        shards = args.shards if args.shards is not None else DEFAULT_SHARDS[split]
        limit = args.limit if args.limit is not None else DEFAULT_LIMIT[split]
        records = prepare_split(split, shards, limit, tokenizer, args.root, ranker)
        write_jsonl(records, args.root / f"{split}{'_hard' if args.hard else ''}.jsonl")


if __name__ == "__main__":
    main()
