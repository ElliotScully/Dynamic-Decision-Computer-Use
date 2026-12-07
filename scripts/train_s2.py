"""S2 GUI mid-training: LoRA on the LLM + Box pointer and world-model heads.

Every S2Config field (src/ddcu/train/s2.py) is a flag, underscores -> dashes. Examples:

    # CPU wiring check on a tiny random backbone
    uv run python scripts/train_s2.py --tiny --device cpu --steps 4 --batch-size 2 \\
        --train-limit 16 --val-limit 8 --eval-every 4 --log-every 1 --num-workers 0 --out-dir checkpoints/s2/tiny

    # Real model, local 8 GB GPU smoke run
    uv run python scripts/train_s2.py --steps 30 --batch-size 2 --grad-accum 2 --grad-checkpointing \\
        --val-limit 32 --eval-every 15 --log-every 5 --out-dir checkpoints/s2/smoke
"""

from ddcu.train.s2 import parse_config, train

if __name__ == "__main__":
    train(parse_config())
