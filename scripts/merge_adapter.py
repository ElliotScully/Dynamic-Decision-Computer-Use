"""Bake a LoRA adapter into its base model and save a full model directory.

Later stages take `--model-id <dir>`, so stages stack without per-stage adapter
plumbing (e.g. S1 on the SFT model, or SFT on top of S2):

    uv run scripts/merge_adapter.py checkpoints/sft/sft-a/adapter checkpoints/merged/sft-a
    uv run scripts/merge_adapter.py checkpoints/s2/s2-a/last/adapter checkpoints/merged/s2-a

The base model is read from the adapter's own config (`base_model_name_or_path`),
so adapters trained on a merged model chain correctly. A looped-workspace run's `loop.pt`
is copied along.
"""

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def merge(adapter: Path, out: Path, device: str = "cpu") -> None:
    base_id = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    model = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16, device_map=device)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(base_id).save_pretrained(out)
    if (adapter / "loop.pt").exists():  # looped-workspace runs (ddcu.model.loop)
        shutil.copy(adapter / "loop.pt", out / "loop.pt")
    print(f"merged {adapter} into {base_id} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    merge(args.adapter, args.out, args.device)
