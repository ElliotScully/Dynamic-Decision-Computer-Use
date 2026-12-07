"""Evaluate an S1 scorer: decide-readout agreement with the full-token model on val.

Reports, for the learned scorer and for random pruning at the same kept fraction:
mean visual tokens kept per image, argmax-label agreement with the full model, and
mean KL(full || pruned) over the choice-label distribution.

    uv run python scripts/eval_s1.py checkpoints/s1/run/scorer_last.pt --keep-ratio 0.33
    uv run python scripts/eval_s1.py checkpoints/s1/run/scorer_last.pt --keep-threshold 0.5
"""

import argparse
import json
from pathlib import Path

from ddcu.screen_tokenizer.pruner import KeepPolicy
from ddcu.train.evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--keep-ratio", type=float, default=0.33)
    parser.add_argument("--keep-threshold", type=float, default=None, help="adaptive count; overrides --keep-ratio")
    parser.add_argument("--data-dir", type=Path, default=Path("data/screens/val"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiny", action="store_true", help="tiny random backbone (CPU wiring check)")
    parser.add_argument("--seed", type=int, default=0, help="random-baseline seed")
    parser.add_argument("--out", type=Path, default=None, help="also write the results as JSON")
    args = parser.parse_args()

    results = evaluate_checkpoint(
        args.checkpoint,
        args.data_dir,
        KeepPolicy(ratio=args.keep_ratio, threshold=args.keep_threshold),
        model_id=args.model_id,
        device=args.device,
        tiny=args.tiny,
        batch_size=args.batch_size,
        limit=args.limit,
        seed=args.seed,
    )
    print(json.dumps(results, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
