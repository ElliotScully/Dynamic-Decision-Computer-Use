"""ScreenSpot grounding accuracy and latency of an S2 checkpoint's Box head, or of a model's text output.

Box head: instruction -> GROUNDING_PROMPT with the instruction quoted -> pointer over the
visual tokens + in-cell offset -> pixel point. A hit is a point inside the gt bbox.
Accuracy is reported per platform (mobile/desktop/web) x element type (text/icon).

--text instead asks a model (no adapter) for the click point as text, in 0-1000 relative
coordinates: `--prompt point_2d` is Qwen3-VL's native JSON format (also our SFT replay
format); `uitars`, `venus`, `maiui` and `guiowl` are the official grounding prompts of UI-TARS,
UI-Venus-1.5, MAI-UI and GUI-Owl-1.5 (ddcu.data.grounding.GROUNDING_PROMPTS).

The processor resizes each screenshot to at most --max-visual-tokens merged tokens
(32x32 px for Qwen3-VL, 28x28 px for Qwen2-VL-based models such as UI-TARS); the mean/max
token counts are reported. The manifest is downloaded and written on first use
(ddcu.data.screenspot).

Latency is per example at batch 1, after warmup passes on the first example: GPU wall clock
of the model call only (prefill + decode for text, the one forward pass for the Box head),
excluding image preprocessing and host-to-device copies.

    uv run python scripts/eval_screenspot.py checkpoints/s2/s2-b/last --limit 300
    uv run python scripts/eval_screenspot.py --text --limit 300
    uv run python scripts/eval_screenspot.py --text --prompt uitars --model-id ByteDance-Seed/UI-TARS-2B-SFT
    uv run python scripts/eval_screenspot.py --text --prompt venus --model-id inclusionAI/UI-Venus-1.5-2B
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig

from ddcu.data.grounding import GROUNDING_PROMPTS, GroundingPrompt
from ddcu.data.screenspot import prepare
from ddcu.model.backbone import encode_messages
from ddcu.model.heads import BoxHead, point_in_bbox
from ddcu.train.model import load_frozen
from ddcu.train.s2 import base_dtype
from ddcu.train.s2_data import ManifestGroundingDataset, make_loader, to_device
from ddcu.train.s2_model import load_s2, pointer_outputs

WARMUP = 3


def pixels_per_visual_token(model_id: str) -> int:
    """Pixels per merged visual token: (patch size x spatial merge)^2 from the model config."""
    vision = AutoConfig.from_pretrained(model_id).vision_config
    return (vision.patch_size * vision.spatial_merge_size) ** 2


def timed(fn):
    """(fn(), seconds) with the GPU synchronized around the call."""
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync()
    start = time.perf_counter()
    result = fn()
    sync()
    return result, time.perf_counter() - start


@torch.no_grad()
def box_predictions(model, heads, dataset, args, dtype) -> list[dict]:
    out = []
    batches = make_loader(dataset, dataset.processor, args.batch_size, shuffle=False)
    for i, batch in enumerate(batches):
        batch = to_device(batch, args.device, dtype)
        run = lambda: [BoxHead.predict(*o) for o in pointer_outputs(model, heads, batch)]  # noqa: E731
        if i == 0:
            for _ in range(WARMUP):
                run()
        points, seconds = timed(run)
        for b, point in enumerate(points):
            out.append({"hit": point_in_bbox(point, batch["bbox"][b]), "point": point,
                        "tokens": int(batch["image_grid_thw"][b].prod()) // 4,
                        "latency_s": seconds / len(points), "generated_tokens": 0})
    return out


@torch.no_grad()
def text_predictions(model, processor, rows: list[dict], device: str, prompt: GroundingPrompt) -> list[dict]:
    out = []
    for i, row in enumerate(rows):
        image = Image.open(row["image"]).convert("RGB")
        inputs = encode_messages(processor, prompt.messages(image, row["phrase"])).to(device)
        generate = lambda: model.generate(**inputs, max_new_tokens=prompt.max_new_tokens, do_sample=False)  # noqa: E731
        if i == 0:
            for _ in range(WARMUP):
                generate()
        ids, seconds = timed(generate)
        ids = ids[0, inputs["input_ids"].shape[1]:]
        answer = processor.tokenizer.decode(ids, skip_special_tokens=True)
        point = prompt.point(answer, image.size)
        out.append({"hit": point is not None and point_in_bbox(point, row["bbox"]), "point": point,
                    "tokens": int(inputs["image_grid_thw"][0].prod()) // 4, "answer": answer,
                    "latency_s": seconds, "generated_tokens": len(ids),
                    "input_tokens": inputs["input_ids"].shape[1]})
    return out


def summarize(rows: list[dict], predictions: list[dict]) -> dict:
    """Accuracy overall, per platform, per element type, and per platform x type, with counts;
    visual tokens, latency and generated tokens."""
    groups: dict[str, list[bool]] = {}
    for row, pred in zip(rows, predictions):
        for key in ("all", row["platform"], row["data_type"], f"{row['platform']}/{row['data_type']}"):
            groups.setdefault(key, []).append(pred["hit"])
    tokens = [p["tokens"] for p in predictions]
    latency = [p["latency_s"] for p in predictions]
    generated = [p["generated_tokens"] for p in predictions]
    return {
        "accuracy": {k: round(sum(v) / len(v), 4) for k, v in sorted(groups.items())},
        "n": {k: len(v) for k, v in sorted(groups.items())},
        "visual_tokens": {"mean": sum(tokens) / len(tokens), "max": max(tokens)},
        "latency_s": {"mean": statistics.mean(latency), "median": statistics.median(latency),
                      "p90": statistics.quantiles(latency, n=10)[-1]},
        "generated_tokens": {"mean": statistics.mean(generated), "max": max(generated)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, nargs="?", help="S2 checkpoint dir (adapter/ + heads.pt)")
    parser.add_argument("--text", action="store_true", help="the model's text coordinates instead of the Box head")
    parser.add_argument("--prompt", default="point_2d", choices=sorted(GROUNDING_PROMPTS), help="text grounding prompt")
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--root", type=Path, default=Path("data/screenspot"))
    parser.add_argument("--limit", type=int, default=None, help="random subset of this many examples (seed 0)")
    parser.add_argument("--max-visual-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiny", action="store_true", help="tiny random backbone (CPU wiring check)")
    parser.add_argument("--out", type=Path, default=None, help="also write the results as JSON")
    parser.add_argument("--merge-adapter", action="store_true",
                        help="merge the S2 LoRA adapter into the backbone (deployment speed; Box head only)")
    parser.add_argument("--save-predictions", action="store_true", help="include per-example predictions in --out")
    args = parser.parse_args()
    if not args.text and args.checkpoint is None:
        parser.error("give an S2 checkpoint, or --text for the base model")

    manifest = args.root / args.version / "test.jsonl"
    if not manifest.exists():
        prepare(args.version, args.root)
    model, processor = load_frozen(args.model_id, args.device, args.tiny,
                                   args.max_visual_tokens * pixels_per_visual_token(args.model_id))
    dataset = ManifestGroundingDataset(manifest, processor)
    if args.limit:
        dataset.rows = random.Random(0).sample(dataset.rows, min(args.limit, len(dataset.rows)))

    if args.text:
        predictions = text_predictions(model, processor, dataset.rows, args.device, GROUNDING_PROMPTS[args.prompt])
        results = {"model": args.model_id, "method": "text", "prompt": args.prompt}
    else:
        model, heads, checkpoint = load_s2(args.checkpoint, model, args.device)
        if args.merge_adapter:
            model = model.merge_and_unload()
        model.eval()
        predictions = box_predictions(model, heads, dataset, args, base_dtype(model))
        results = {"checkpoint": str(args.checkpoint), "step": checkpoint["step"], "method": "box",
                   "merged_adapter": args.merge_adapter}
    results.update(version=args.version, max_visual_tokens=args.max_visual_tokens, batch_size=args.batch_size,
                   gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                   **summarize(dataset.rows, predictions))
    print(json.dumps(results, indent=2))
    if args.out:
        if args.save_predictions:
            results["predictions"] = [{"image": Path(r["image"]).name, "phrase": r["phrase"], **p}
                                      for r, p in zip(dataset.rows, predictions)]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
