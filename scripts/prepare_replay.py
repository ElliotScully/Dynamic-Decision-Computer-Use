"""SFT replay records that keep Qwen3-VL's native text grounding through S3 SFT.

Converts the OS-Atlas grounding manifests (never ScreenSpot, which we evaluate on) into
"text" SFT records (`ddcu.train.sft_data`): the exact ScreenSpot text-eval prompt
(`ddcu.data.grounding.point_prompt`) and the target `{"point_2d": [x, y]}` at the bbox
center in 0-1000 coordinates. Image paths are written relative to the repo root
(data/...), like trace screenshots, so `--data-root /vol` resolves them on Modal.
Run from the repo root:

    uv run python scripts/prepare_replay.py   # -> data/replay/grounding_{train,val}.jsonl
"""

import argparse
import os
from pathlib import Path

from PIL import Image

from ddcu.data.grounding import point_answer, point_prompt, read_manifest, write_manifest


def replay_record(row: dict) -> dict:
    """A manifest row (image path resolved) -> a text SFT record."""
    image = Path(os.path.relpath(row["image"]))
    if image.is_absolute() or image.parts[0] == "..":
        raise ValueError(f"{row['image']} is outside the repo root; run from the repo root")
    with Image.open(image) as screen:
        size = screen.size
    return {
        "kind": "text",
        "image": str(image),
        "prompt": point_prompt(row["phrase"]),
        "target": point_answer(row["bbox"], size),
        "source": "grounding",
        "task": f"{row['source']}/{image.stem}",  # val split holds out whole screens
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/grounding/osatlas"))
    parser.add_argument("--out", type=Path, default=Path("data/replay"))
    args = parser.parse_args()
    for split in ("train", "val"):
        records = [replay_record(row) for row in read_manifest(args.manifest_dir / f"{split}.jsonl")]
        write_manifest(records, args.out / f"grounding_{split}.jsonl")
        print(f"{split}: {len(records)} records -> {args.out / f'grounding_{split}.jsonl'}")


if __name__ == "__main__":
    main()
