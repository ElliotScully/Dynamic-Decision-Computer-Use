"""Offline Mind2Web benchmark of the decide readout (element acc, op F1, step success).

    uv run scripts/prepare_mind2web.py --splits test_task test_website test_domain
    uv run scripts/eval_mind2web.py --limit 100                                   # base model
    uv run scripts/eval_mind2web.py --model-id checkpoints/merged/sft-c --limit 100
    uv run scripts/eval_mind2web.py --adapter checkpoints/sft/run/adapter
    uv run scripts/eval_mind2web.py --protocol screenshot --data-root data/mind2web/full \
        --model-id checkpoints/merged/sft-d --limit 0

Reads <data-root>/<split>.jsonl and writes per-step rows and a summary to
runs/mind2web/<name>/. Metrics are defined in ddcu.eval.mind2web.

--protocol candidates (default): the decide readout picks among the step's ~30 candidates.
--protocol screenshot: SeeClick-style, screenshot + task + last 4 actions only; the model
generates an operation, a point_2d and a value (no candidates, no value options). Latency
there is the GPU time of generate() (prefill + decode) after a warmup on the first step.

--candidates ranked (with --protocol candidates): instead of the prepared ~30 candidates
(which always include the positive), a ranker (--ranker, ddcu.data.rank) scores every page
element shown in the step's crop and the top --top-k are offered, in a seeded random
order like the prepared ones. Needs the Mind2Web shards (re-read for the full pages):
    uv run scripts/eval_mind2web.py --model-id checkpoints/merged/sft-d --data-root data/mind2web/full \
        --candidates ranked --ranker cross --top-k 30

--hard reads <split>_hard.jsonl (scripts/prepare_mind2web.py --hard): text options built only
from what the agent can know, cross-encoder negatives for the oracle protocol. Steps marked
solvable=false (gold value not among the options) are kept and score as failures.

--loop-k N (with --protocol candidates) reads the decide answer through the looped workspace
(ddcu.model.loop) for N iterations, or fewer with --loop-halt; rows record the iterations used.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import zlib
from pathlib import Path

import torch
from PIL import Image

from ddcu.data import mind2web, rank
from ddcu.data.mind2web import ROOT
from ddcu.env.storage import action_from_dict, action_to_dict
from ddcu.eval.mind2web import parse_screenshot_action, score_screenshot_step, score_step, screenshot_prompt
from ddcu.model.backbone import PIXELS_PER_VISUAL_TOKEN, Backbone, BackboneConfig, encode_messages
from ddcu.model.decide import decide_readout
from ddcu.model.loop import LoopWorkspace
from ddcu.model.policies import LoopPolicy
from ddcu.teacher.export import record_observation, write_jsonl
from ddcu.train.sft_data import load_records

TEST_SPLITS = ("test_task", "test_website", "test_domain")


def rank_split(split: str, records: list[dict], ranker: rank.Ranker, top_k: int) -> dict[str, dict]:
    """Per action_uid: the top-k elements of the crop (seeded random order), the window, the
    best positive's rank in the crop (None if not in it) and the ranker's latency."""
    ranked = {}
    for row in mind2web.iter_split_rows(split, {r["action_uid"] for r in records}):
        window = mind2web.step_window(row)
        elements = mind2web.in_window(mind2web.page_elements(row), window)
        start = time.perf_counter()
        order = rank.rank(ranker, row["confirmed_task"], mind2web.row_history(row),
                          [rank.element_doc(pe.role, pe.text, pe.element.attrs) for pe in elements])
        latency = time.perf_counter() - start
        top = [elements[i] for i in order[:top_k]]
        random.Random(zlib.crc32(row["action_uid"].encode())).shuffle(top)
        ranked[row["action_uid"]] = {
            "elements": top,
            "window": window,
            "positive_rank": next((r for r, i in enumerate(order) if elements[i].positive), None),
            "rank_latency_s": latency,
        }
    return ranked


def eval_split(backbone: Backbone, records: list[dict], ranked: dict[str, dict] | None = None,
               loop: LoopPolicy | None = None) -> list[dict]:
    rows = []
    for record in records:
        obs, gold = record_observation(record), action_from_dict(record["action"])
        positives, extra = None, {}
        if ranked is not None:
            step = ranked[record["action_uid"]]
            obs, positives = mind2web.ranked_observation(obs, step["elements"], step["window"])
            extra = {"positive_rank": step["positive_rank"], "rank_latency_s": step["rank_latency_s"],
                     "positive_offered": bool(positives)}
        start = time.perf_counter()
        if loop is None:
            readout, extra_loop = decide_readout(backbone, obs), {}
        else:
            readout, used = loop.readout(obs)
            extra_loop = {"loop_k": used}
        choice, confidence = readout.best
        if ranked is None and record.get("solvable", True):
            assert any(c.action == gold for c in readout.choices), "gold action is not among the choices"
        rows.append({
            "action_uid": record["action_uid"],
            "website": record["website"],
            "op": record["op"],
            "gold": record["action"],
            "pred": action_to_dict(choice.action),
            "confidence": confidence,
            **score_step(choice.action, gold, positives),
            **extra,
            **extra_loop,
            "candidates": len(obs.candidates),
            "choices": len(readout.choices),
            "visual_tokens": readout.visual_tokens,
            "input_tokens": readout.input_tokens,
            "latency_s": time.perf_counter() - start,
        })
    return rows


@torch.no_grad()
def eval_split_screenshot(backbone: Backbone, records: list[dict], max_new_tokens: int = 64) -> list[dict]:
    rows = []
    for i, record in enumerate(records):
        obs = record["observation"]
        image = Image.open(record["screenshot"]).convert("RGB")
        prompt = screenshot_prompt(obs["task"], obs["history"])
        message = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
        inputs = encode_messages(backbone.processor, [message]).to(backbone.model.device)
        generate = lambda: backbone.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)  # noqa: E731
        if i == 0:
            generate()  # warmup
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids = generate()[0, inputs["input_ids"].shape[1]:]
        torch.cuda.synchronize()
        latency = time.perf_counter() - start
        answer = backbone.tokenizer.decode(ids, skip_special_tokens=True)
        op, point, value = parse_screenshot_action(answer, image.size)
        gold = record["action"]
        gold_bbox = obs["candidates"][gold["candidate"]]["bbox"]
        rows.append({
            "action_uid": record["action_uid"],
            "annotation_id": record["annotation_id"],
            "website": record["website"],
            "op": record["op"],
            "gold_value": gold["text"] or "",
            "gold_bbox": gold_bbox,
            "answer": answer,
            "pred_op": op,
            "pred_point": point,
            "pred_value": value,
            **score_screenshot_step(op, point, value, record["op"], gold["text"] or "", gold_bbox),
            "visual_tokens": int(inputs["image_grid_thw"][0].prod()) // 4,
            "input_tokens": inputs["input_ids"].shape[1],
            "generated_tokens": len(ids),
            "latency_s": latency,
        })
    return rows


def macro(rows: list[dict], key: str) -> float:
    """Mean over tasks of the per-task mean (MindAct / SeeClick "macro")."""
    tasks: dict[str, list[float]] = {}
    for r in rows:
        tasks.setdefault(r["annotation_id"], []).append(float(r[key]))
    return statistics.mean(statistics.mean(v) for v in tasks.values())


def summarize_screenshot(rows: list[dict]) -> dict:
    mean = lambda key: statistics.mean(float(r[key]) for r in rows)  # noqa: E731
    return {
        "steps": len(rows),
        "tasks": len({r["annotation_id"] for r in rows}),
        "element_acc": mean("element"),
        "op_f1": mean("op_f1"),
        "step_success": mean("step_success"),
        "macro_element_acc": macro(rows, "element"),
        "macro_op_f1": macro(rows, "op_f1"),
        "macro_step_success": macro(rows, "step_success"),
        "parsed_point": statistics.mean(r["pred_point"] is not None for r in rows),
        "visual_tokens": mean("visual_tokens"),
        "input_tokens": mean("input_tokens"),
        "generated_tokens": mean("generated_tokens"),
        "latency_s": mean("latency_s"),
        "latency_median_s": statistics.median(r["latency_s"] for r in rows),
    }


def summarize(rows: list[dict]) -> dict:
    mean = lambda key: sum(float(r[key]) for r in rows) / len(rows)  # noqa: E731
    ranked = {"positive_offered": mean("positive_offered"), "rank_latency_s": mean("rank_latency_s")} \
        if "positive_offered" in rows[0] else {}
    looped = {"loop_k": mean("loop_k")} if "loop_k" in rows[0] else {}
    return {
        **ranked,
        **looped,
        "steps": len(rows),
        "element_acc": mean("element"),
        "op_f1": mean("op_f1"),
        "step_success": mean("step_success"),
        "visual_tokens": mean("visual_tokens"),
        "input_tokens": mean("input_tokens"),
        "latency_s": mean("latency_s"),
        "candidates": mean("candidates"),
        "choices": mean("choices"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=TEST_SPLITS, default=list(TEST_SPLITS))
    parser.add_argument("--limit", type=int, default=300, help="steps per split (records are pre-shuffled), 0 = all")
    parser.add_argument("--protocol", default="candidates", choices=["candidates", "screenshot"])
    parser.add_argument("--candidates", default="oracle", choices=["oracle", "ranked"],
                        help="oracle: the prepared candidates (positive always offered); ranked: top-k of a ranker")
    parser.add_argument("--ranker", default="cross", choices=rank.RANKERS)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="dir with <split>.jsonl")
    parser.add_argument("--hard", action="store_true", help="read <split>_hard.jsonl (honest text options)")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct",
                        help="base model (HF id or a merged dir from scripts/merge_adapter.py)")
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir from scripts/train_sft.py")
    parser.add_argument("--scorer", type=Path, default=None, help="S1 TokenScorer checkpoint (screen tokenizer)")
    parser.add_argument("--keep-ratio", type=float, default=0.33, help="visual tokens kept with --scorer")
    parser.add_argument("--temperature", type=float, default=1.0, help="decide readout temperature")
    parser.add_argument("--max-visual-tokens", type=int, default=1024,
                        help="processor cap; a 1280x960 crop is ~1200 tokens at native size")
    parser.add_argument("--loop-k", type=int, default=0, help="loop iterations (0: plain decide readout)")
    parser.add_argument("--loop-halt", action="store_true",
                        help="stop once the argmax is unchanged for 2 iterations with margin > 0.5")
    parser.add_argument("--loop", type=Path, default=None, help="loop.pt (default: in --adapter, else in --model-id)")
    parser.add_argument("--out", type=Path, default=None, help="default runs/mind2web/<model or adapter run>")
    args = parser.parse_args()
    name = args.adapter.parent.name if args.adapter else Path(args.model_id).name
    if args.scorer:
        name += f"_keep{args.keep_ratio}"
    if args.protocol == "screenshot":
        name += "_screenshot"
    elif args.candidates == "ranked":
        name += f"_{args.ranker}{args.top_k}"
    if args.hard:
        name += "_hard"
    if args.loop_k:
        name += f"_loop{args.loop_k}" + "_halt" * args.loop_halt
    out = args.out or Path("runs/mind2web") / name

    backbone = Backbone(BackboneConfig(
        model_id=args.model_id,
        adapter_path=str(args.adapter) if args.adapter else None,
        scorer_path=str(args.scorer) if args.scorer else None,
        keep_ratio=args.keep_ratio,
        decide_temperature=args.temperature,
        max_pixels=args.max_visual_tokens * PIXELS_PER_VISUAL_TOKEN,
    ))
    ranker = rank.make_ranker(args.ranker) if args.candidates == "ranked" else None
    loop = None
    if args.loop_k:
        path = args.loop or LoopWorkspace.default_path(args.model_id, args.adapter)
        loop = LoopPolicy(backbone, LoopWorkspace.load(path, backbone.model), args.loop_k, args.loop_halt)
    summary = {}
    for split in args.splits:
        records = load_records([args.data_root / f"{split}{'_hard' if args.hard else ''}.jsonl"])[:args.limit or None]
        if args.protocol == "screenshot":
            rows = eval_split_screenshot(backbone, records)
            summary[split] = summarize_screenshot(rows)
        else:
            ranked = rank_split(split, records, ranker, args.top_k) if ranker else None
            rows = eval_split(backbone, records, ranked, loop)
            summary[split] = summarize(rows)
        write_jsonl(rows, out / f"{split}.jsonl")
        print(split, json.dumps(summary[split]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
