"""Convert a mixed-platform subset of the OS-Atlas grounding data (Apache-2.0) for S2.

Writes data/grounding/osatlas/{train,val}.jsonl + images/ (grounding manifests, see
`ddcu.data.grounding`). Each platform's examples are split evenly over its sources;
val uses different screenshots from train. Screenshots are downscaled to at most
--max-pixels. Train S2 on it with `--real-dir data/grounding/osatlas --mix-real-grounding 0.3`.

    uv run python scripts/prepare_grounding.py                       # ~3900 train / 300 val
    uv run python scripts/prepare_grounding.py --per-platform 100 --val-per-platform 10 --out data/grounding/tiny
"""

import argparse
import random
from pathlib import Path

from ddcu.data.grounding import PLATFORMS, write_manifest
from ddcu.data.osatlas import SOURCES, convert_screen, screen_pool
from ddcu.model.backbone import PIXELS_PER_VISUAL_TOKEN


def convert_source(source: str, n_train: int, n_val: int, args, rng: random.Random) -> tuple[list[dict], list[dict]]:
    screens_needed = (n_train + n_val) // args.per_screen + 1
    archive, pool = screen_pool(source, scan=args.scan_factor * screens_needed, rng=rng)
    train, val = [], []
    for screen in pool:
        split, target = (val, n_val) if len(val) < n_val else (train, n_train)
        if len(train) >= n_train:
            break
        split.extend(convert_screen(archive, screen, source, args.out, args.max_pixels, args.per_screen, rng)[: target - len(split)])
    print(f"{source}: {len(train)} train / {len(val)} val examples from {len(pool)} candidate screens", flush=True)
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/grounding/osatlas"))
    parser.add_argument("--per-platform", type=int, default=1300, help="train examples per platform")
    parser.add_argument("--val-per-platform", type=int, default=100)
    parser.add_argument("--per-screen", type=int, default=3, help="max examples per screenshot")
    parser.add_argument("--max-pixels", type=int, default=2048 * PIXELS_PER_VISUAL_TOKEN,
                        help="stored screenshot area (default: 2048 visual tokens' worth)")
    parser.add_argument("--scan-factor", type=int, default=3, help="candidate screens read per screen needed")
    parser.add_argument("--sources", nargs="*", default=list(SOURCES))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train, val = [], []
    for platform in PLATFORMS:
        sources = [s for s in args.sources if SOURCES[s][0] == platform]
        if not sources:
            continue
        for source in sources:
            t, v = convert_source(source, args.per_platform // len(sources), args.val_per_platform // len(sources),
                                  args, rng)
            train += t
            val += v
    write_manifest(train, args.out / "train.jsonl")
    write_manifest(val, args.out / "val.jsonl")
    print(f"{len(train)} train / {len(val)} val examples -> {args.out}")


if __name__ == "__main__":
    main()
