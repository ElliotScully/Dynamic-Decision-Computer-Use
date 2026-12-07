"""Average LoRA adapters trained from the same base into one adapter (exact, no model load).

    uv run python scripts/combine_adapters.py --out checkpoints/sft/local-avg5 \
        checkpoints/sft/local-fidelity/step750 checkpoints/sft/local-fv2/step750 ...

Each adapter adds B @ A * (alpha / r) to a weight. Stacking the A matrices and the B matrices
(each B scaled by 1/n) along the rank gives one adapter of rank n * r whose update is the mean
of the n updates; alpha grows with the rank so the alpha / r scale stays the same.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapters", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    configs = [json.loads((a / "adapter_config.json").read_text()) for a in args.adapters]
    keys = ("r", "lora_alpha", "target_modules", "base_model_name_or_path")
    if any({k: c[k] for k in keys} != {k: configs[0][k] for k in keys} for c in configs):
        raise SystemExit("adapters differ in rank, alpha, targets or base")
    states = [load_file(a / "adapter_model.safetensors") for a in args.adapters]
    n = len(states)
    combined = {}
    for name in states[0]:
        parts = [s[name] for s in states]
        if "lora_A" in name:
            combined[name] = torch.cat(parts, dim=0).contiguous()
        elif "lora_B" in name:
            combined[name] = torch.cat([p / n for p in parts], dim=1).contiguous()
        else:
            raise SystemExit(f"unexpected tensor {name}")

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(combined, args.out / "adapter_model.safetensors")
    config = {**configs[0], "r": configs[0]["r"] * n, "lora_alpha": configs[0]["lora_alpha"] * n}
    (args.out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    shutil.copy(args.adapters[0] / "sft_config.json", args.out / "sft_config.json")
    (args.out / "sources.json").write_text(json.dumps([str(a) for a in args.adapters], indent=2))
    print(f"{n} adapters -> {args.out} (rank {config['r']})")


if __name__ == "__main__":
    main()
