"""S5 RL: GRPO-style training of the decide path, reason path and router in MiniWoB++.

Every RLConfig field (src/ddcu/rl/config.py) is a flag, underscores -> dashes. Needs
headless Chrome and a GPU in the same process. Examples:

    # Local 8 GB GPU smoke run: 3 updates on easy tasks, 2 groups x 4 episodes
    uv run python scripts/train_rl.py --model-id checkpoints/merged/sft-a \\
        --gate checkpoints/gate/sft-a/gate.json --tasks click-button click-link focus-text \\
        --updates 3 --groups 2 --group-size 4 --max-new-tokens 192 --save-every 3 \\
        --out-dir checkpoints/rl/smoke

    # Evaluate the result on the eval seeds
    uv run scripts/run_baseline.py --policy rl --rl-checkpoint checkpoints/rl/smoke/last
"""

from ddcu.rl.config import parse_config
from ddcu.rl.train import train

if __name__ == "__main__":
    train(parse_config())
