"""S3 SFT: LoRA on the LLM, decide + reason examples from teacher and self traces.

Every SFTConfig field (src/ddcu/train/sft.py) is a flag, underscores -> dashes. Examples:

    # CPU wiring check on a tiny random backbone
    uv run python scripts/train_sft.py --tiny --device cpu --steps 4 --grad-accum 2 \\
        --val-limit 4 --eval-every 2 --log-every 1 --num-workers 0 --out-dir checkpoints/sft/tiny

    # Real model, local 8 GB GPU smoke run
    uv run python scripts/train_sft.py --steps 30 --batch-size 1 --grad-accum 4 \\
        --val-limit 16 --eval-every 15 --log-every 5 --out-dir checkpoints/sft/smoke
"""

from ddcu.train.sft import parse_config, train

if __name__ == "__main__":
    train(parse_config())
