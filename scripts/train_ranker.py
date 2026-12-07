"""Fine-tune a small cross-encoder to rank Mind2Web page elements (MindAct-style candidate generation).

    uv run scripts/train_ranker.py                       # 10 cached train shards, ~1 min of GPU per epoch

Each train step gives one listwise example: its first positive plus `--negatives` page
elements (half sampled from BM25's top 50, half uniformly), with a softmax cross-entropy
over the group. Init: cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0). Tasks with
crc32(annotation_id) % 10 == 0 are held out; their full-page recall@k is printed after each
epoch. The model is saved to ddcu.data.rank.CROSS_MODEL.
"""

from __future__ import annotations

import argparse
import random
import time
import zlib
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ddcu.data import mind2web, rank

K = (10, 20, 30, 50)


def load_steps(n_shards: int) -> list[dict]:
    """(query, element docs, positive flags) for every train step that has a positive with a box."""
    steps = []
    for row in mind2web.iter_rows(mind2web.shard_paths("train", n_shards)):
        elements = mind2web.page_elements(row)
        if not any(pe.positive for pe in elements):
            continue
        steps.append({
            "annotation_id": row["annotation_id"],
            "query": rank.query_text(row["confirmed_task"], mind2web.row_history(row)),
            "docs": [rank.element_doc(pe.role, pe.text, pe.element.attrs) for pe in elements],
            "positive": [pe.positive for pe in elements],
        })
    return steps


def sample_group(step: dict, n_neg: int, bm25: rank.BM25Ranker, rng: random.Random) -> list[str]:
    """[positive doc, negative docs...]."""
    pos = [i for i, p in enumerate(step["positive"]) if p]
    neg = [i for i, p in enumerate(step["positive"]) if not p]
    scores = bm25.scores(step["query"], step["docs"])
    hard = sorted(neg, key=lambda i: -scores[i])[:50]
    picked = set(rng.sample(hard, min(n_neg // 2, len(hard))))
    rest = [i for i in neg if i not in picked]
    picked |= set(rng.sample(rest, min(n_neg - len(picked), len(rest))))
    return [step["docs"][rng.choice(pos)]] + [step["docs"][i] for i in picked]


def recall(ranker: rank.Ranker, steps: list[dict]) -> dict[int, float]:
    best = []
    for step in steps:
        scores = ranker.scores(step["query"], step["docs"])
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        best.append(min(r for r, i in enumerate(order) if step["positive"][i]))
    return {k: sum(b < k for b in best) / len(best) for k in K}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=10, help="train parquet shards (of 27)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=31)
    parser.add_argument("--steps-per-batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--out", type=Path, default=rank.CROSS_MODEL)
    args = parser.parse_args()
    rng = random.Random(0)
    torch.manual_seed(0)

    steps = load_steps(args.shards)
    held = [s for s in steps if zlib.crc32(s["annotation_id"].encode()) % 10 == 0]
    train = [s for s in steps if zlib.crc32(s["annotation_id"].encode()) % 10 != 0]
    print(f"{len(train)} train steps, {len(held)} held-out steps")

    tokenizer = AutoTokenizer.from_pretrained(rank.CROSS_BASE, cache_dir=rank.MODEL_CACHE)
    model = AutoModelForSequenceClassification.from_pretrained(rank.CROSS_BASE, cache_dir=rank.MODEL_CACHE).cuda()
    batches_per_epoch = len(train) // args.steps_per_batch
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, batches_per_epoch // 10, batches_per_epoch * args.epochs)
    bm25 = rank.BM25Ranker()
    group = args.negatives + 1

    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train)
        start, losses = time.time(), []
        for b in range(batches_per_epoch):
            groups = [sample_group(s, args.negatives, bm25, rng)
                      for s in train[b * args.steps_per_batch:(b + 1) * args.steps_per_batch]]
            groups = [g + g[1:2] * (group - len(g)) for g in groups]  # pad small pages with a repeat
            queries = [s["query"] for s in train[b * args.steps_per_batch:(b + 1) * args.steps_per_batch]
                       for _ in range(group)]
            batch = tokenizer(queries, [d for g in groups for d in g], padding=True, truncation="longest_first",
                              max_length=args.max_length, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits[:, 0].float().view(len(groups), group)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(groups), dtype=torch.long, device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        model.eval()
        args.out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        held_recall = recall(rank.CrossEncoderRanker(args.out, max_length=args.max_length), held)
        print(f"epoch {epoch + 1}: loss {sum(losses) / len(losses):.3f}, {time.time() - start:.0f}s, "
              f"held-out recall " + " ".join(f"@{k}={v:.3f}" for k, v in held_recall.items()), flush=True)
    print("held-out bm25 recall " + " ".join(f"@{k}={v:.3f}" for k, v in recall(bm25, held).items()))


if __name__ == "__main__":
    main()
