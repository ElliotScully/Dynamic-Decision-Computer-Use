"""S1 screen-tokenizer distillation: train the TokenScorer against the frozen backbone.

Every S1Config field (src/ddcu/train/s1.py) is a flag, underscores -> dashes. Examples:

    # CPU wiring check on a tiny random backbone
    uv run python scripts/train_s1.py --tiny --device cpu --steps 5 --batch-size 2 \\
        --train-limit 16 --val-limit 8 --eval-every 5 --log-every 1 --out-dir checkpoints/s1/tiny

    # Real model, local 8 GB GPU smoke run
    uv run python scripts/train_s1.py --steps 50 --batch-size 2 --grad-accum 2 \\
        --grad-checkpointing --val-limit 64 --eval-every 25 --out-dir checkpoints/s1/smoke
"""

from ddcu.train.s1 import parse_config, train

if __name__ == "__main__":
    train(parse_config())
