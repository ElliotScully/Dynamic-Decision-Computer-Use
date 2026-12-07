"""Free ECHO pre-checks on the local GPU (docs/research/opus.md §3.0, items 1-2).

    uv run scripts/loop_precheck.py --model-id checkpoints/merged/sft-d --miniwob 200 --mind2web 300

1. Layer angles: the angle between consecutive layers' hidden states at the readout position
   (the ":" of "Answer:"), averaged over decide prompts. The flattest 6-layer window is the
   block candidate.
2. Untrained double loop: a fresh workspace (A = 0, zero gates; ddcu.model.loop) for every
   block of `--block-sizes` layers. K = 1 must equal the plain decide readout; K = 2 and 3 run
   the block again. Accuracy is the teacher label on MiniWoB records and element accuracy on
   Mind2Web (oracle candidates).

Writes runs/loop_precheck/<model>.json and prints the summary.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from ddcu.env.storage import action_from_dict
from ddcu.eval.mind2web import score_step
from ddcu.model import prompts
from ddcu.model.backbone import Backbone, BackboneConfig, encode_messages
from ddcu.model.loop import LoopConfig, LoopWorkspace, capture_context, run_loop
from ddcu.model.spans import choice_spans
from ddcu.teacher.export import record_observation
from ddcu.train.sft_data import load_records

ITERATIONS = 3


def samples(args) -> list[tuple[str, dict]]:
    miniwob = [r for r in load_records([args.miniwob_traces]) if not r.get("kind")]
    miniwob = random.Random(0).sample(miniwob, min(args.miniwob, len(miniwob)))
    mind2web = load_records([args.mind2web_steps])[:args.mind2web]
    return [("miniwob", r) for r in miniwob] + [("mind2web", r) for r in mind2web]


def correct(source: str, record: dict, choice: prompts.Choice) -> bool:
    if source == "miniwob":
        return choice.label == record["label"]
    return bool(score_step(choice.action, action_from_dict(record["action"]))["element"])


@torch.no_grad()
def probe(backbone: Backbone, workspaces: dict[str, LoopWorkspace], source: str, record: dict) -> dict:
    """Readout-position angles (degrees, one per layer) and correctness of plain decide and of
    K = 1..ITERATIONS per block, plus the largest |K=1 - plain| label-logit difference."""
    obs = record_observation(record)
    choices = prompts.build_choices(obs, backbone.tokenizer)
    messages = prompts.decide_messages(obs, choices)
    inputs = encode_messages(backbone.processor, messages, continue_final_message=True)
    spans = choice_spans(backbone.processor, messages, inputs["input_ids"][0], choices, [c.index for c in obs.candidates])
    inputs = inputs.to(backbone.model.device)
    label_ids = torch.tensor(prompts.label_token_ids(backbone.tokenizer, choices), device=backbone.model.device)
    with capture_context(backbone.model) as ctx:
        plain = backbone.model(**inputs, logits_to_keep=1).logits[0, -1, label_ids].float()
    states = torch.stack([h[0, -1].float() for h in ctx.hidden])
    cosine = torch.nn.functional.cosine_similarity(states[:-1], states[1:], dim=-1).clamp(-1, 1)
    out = {"angles": torch.rad2deg(torch.arccos(cosine)).tolist(),
           "plain": correct(source, record, choices[int(plain.argmax())]), "blocks": {}, "k1_max_diff": 0.0}
    r, kv_cache = inputs["input_ids"].shape[1] - 1, {}
    for name, workspace in workspaces.items():
        history = run_loop(backbone.model, workspace, ctx, inputs["attention_mask"], [0], r, [label_ids], [spans],
                           ITERATIONS, kv_cache=kv_cache)
        out["blocks"][name] = [correct(source, record, choices[int(z[0].argmax())]) for z in history]
        out["k1_max_diff"] = max(out["k1_max_diff"], float((history[0][0] - plain).abs().max()))
    return out


def summarize(results: list[dict], sizes: list[int]) -> dict:
    n_layers = len(results[0]["angles"])
    angles = [sum(r["angles"][i] for r in results) / len(results) for i in range(n_layers)]
    windows = {size: {start: sum(angles[start:start + size]) / size for start in range(1, n_layers - size)}
               for size in sizes}
    accuracy = lambda key: 100 * sum(key(r) for r in results) / len(results)  # noqa: E731
    blocks = {name: [accuracy(lambda r, k=k: r["blocks"][name][k]) for k in range(ITERATIONS)]
              for name in results[0]["blocks"]}
    return {
        "prompts": len(results),
        "plain_acc": accuracy(lambda r: r["plain"]),
        "k1_agrees_with_plain": accuracy(lambda r: r["blocks"][next(iter(r["blocks"]))][0] == r["plain"]),
        "k1_max_logit_diff": max(r["k1_max_diff"] for r in results),
        "angles_deg": angles,
        "window_mean_angle": {f"{size}": windows[size] for size in sizes},
        "flattest": {f"{size}": min(windows[size], key=windows[size].get) for size in sizes},
        "acc_by_block_k1_k2_k3": blocks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="checkpoints/merged/sft-d")
    parser.add_argument("--miniwob-traces", type=Path, default=Path("data/teacher/traces_v2_train.jsonl"))
    parser.add_argument("--mind2web-steps", type=Path, default=Path("data/mind2web/test_task.jsonl"))
    parser.add_argument("--miniwob", type=int, default=200)
    parser.add_argument("--mind2web", type=int, default=300)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[6, 4])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    backbone = Backbone(BackboneConfig(model_id=args.model_id))
    n_layers = len(backbone.model.model.language_model.layers)
    workspaces = {f"{start}-{start + size - 1}": LoopWorkspace.for_model(backbone.model, LoopConfig(start, size))
                  for size in args.block_sizes for start in range(1, n_layers - size)}
    results = {"miniwob": [], "mind2web": []}
    for i, (source, record) in enumerate(samples(args)):
        results[source].append(probe(backbone, workspaces, source, record))
        if (i + 1) % 50 == 0:
            print(f"{i + 1} prompts", flush=True)
    summary = {source: summarize(rows, args.block_sizes) for source, rows in results.items() if rows}
    summary["all"] = summarize(results["miniwob"] + results["mind2web"], args.block_sizes)
    out = args.out or Path("runs/loop_precheck") / f"{Path(args.model_id).name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    for source, s in summary.items():
        print(f"\n== {source}: {s['prompts']} prompts, plain {s['plain_acc']:.1f}%, "
              f"K=1 agrees {s['k1_agrees_with_plain']:.1f}% (max |dz| {s['k1_max_logit_diff']:.3f})")
        print("angles: " + " ".join(f"{a:.0f}" for a in s["angles_deg"]))
        for size, start in s["flattest"].items():
            print(f"flattest {size}-layer block starts at {start} "
                  f"(mean {s['window_mean_angle'][size][start]:.1f} deg)")
        for name, acc in s["acc_by_block_k1_k2_k3"].items():
            drop = acc[1] - acc[0]
            print(f"  block {name:>6}: K1 {acc[0]:.1f}  K2 {acc[1]:.1f} ({drop:+.1f})  K3 {acc[2]:.1f}"
                  + ("  <- loop-tolerant" if not math.isnan(drop) and drop >= -5 else ""))


if __name__ == "__main__":
    main()
