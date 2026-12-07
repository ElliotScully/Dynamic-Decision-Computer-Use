"""Evaluate an S2 checkpoint on val screens: grounding and world-model error.

Grounding: the fraction of referring phrases whose predicted point (pointer token +
offset, mapped to screenshot pixels) falls inside the target bbox (`point_acc`), and
how often the pointer picks the token containing the bbox center (`token_acc`).
World model: MSE of the predicted next-screen embedding vs. the copy-current-screen
baseline (`wm_mse` vs. `copy_mse`, lower is better; `wm_vs_copy` is their ratio).

With --scorer, grounding is also measured with the S1 token pruning: the LLM sees only
the kept visual tokens and the pointer chooses among them.

    uv run python scripts/eval_grounding.py checkpoints/s2/run/last --limit 200
    uv run python scripts/eval_grounding.py checkpoints/s2/run/last --scorer checkpoints/s1/run/scorer_last.pt
"""

import argparse
import json
from pathlib import Path

import torch

from ddcu.screen_tokenizer.integration import compress_inputs
from ddcu.screen_tokenizer.pruner import KeepPolicy
from ddcu.train.checkpoint import load_scorer
from ddcu.train.model import load_frozen
from ddcu.train.s2 import base_dtype, evaluate
from ddcu.train.s2_data import GroundingDataset, WorldModelDataset, make_loader, observation_paths, to_device
from ddcu.train.s2_model import base_model, encode_images, grounding_forward, load_s2


@torch.no_grad()
def pruned_grounding(model, heads, scorer, loader, policy: KeepPolicy, device: str, dtype) -> dict:
    totals, n = {}, 0
    for batch in loader:
        batch = to_device(batch, device, dtype)
        compressed = compress_inputs(
            base_model(model), scorer, input_ids=batch["input_ids"], mm_token_type_ids=batch["mm_token_type_ids"],
            image_grid_thw=batch["image_grid_thw"], attention_mask=batch["attention_mask"],
            image_outputs=encode_images(model, batch["pixel_values"], batch["image_grid_thw"]), policy=policy,
        )
        _, stats = grounding_forward(model, heads, batch, compressed=compressed)
        stats["kept_fraction"] = compressed.kept_tokens / compressed.total_tokens
        size = batch["input_ids"].shape[0]
        for key, value in stats.items():
            totals[key] = totals.get(key, 0.0) + value * size
        n += size
    return {f"grounding_pruned/{k}": v / n for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, help="S2 checkpoint dir (adapter/ + heads.pt)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/screens/val"))
    parser.add_argument("--limit", type=int, default=None, help="observation files")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--scorer", type=Path, default=None, help="S1 scorer: also evaluate grounding with pruning")
    parser.add_argument("--keep-ratio", type=float, default=0.33)
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiny", action="store_true", help="tiny random backbone (CPU wiring check)")
    parser.add_argument("--out", type=Path, default=None, help="also write the results as JSON")
    args = parser.parse_args()

    model, processor = load_frozen(args.model_id, args.device, args.tiny)
    model, heads, checkpoint = load_s2(args.checkpoint, model, args.device)
    model.eval()
    dtype = base_dtype(model)
    paths = observation_paths(args.data_dir, args.limit)
    loaders = {
        "grounding": make_loader(GroundingDataset(paths, processor, train=False), processor, args.batch_size, False),
        "world_model": make_loader(WorldModelDataset(paths, processor), processor, args.batch_size, False),
    }
    results = {"checkpoint": str(args.checkpoint), "step": checkpoint["step"],
               **evaluate(model, heads, loaders, args.device, dtype)}
    results["world_model/wm_vs_copy"] = results["world_model/wm_mse"] / results["world_model/copy_mse"]
    if args.scorer:
        scorer, _ = load_scorer(args.scorer, args.device)
        results.update(pruned_grounding(model, heads, scorer, loaders["grounding"],
                                        KeepPolicy(ratio=args.keep_ratio), args.device, dtype))
    print(json.dumps(results, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
