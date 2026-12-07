"""Recall@k and latency of the candidate rankers on the Mind2Web test splits.

    uv run scripts/rank_mind2web.py --rankers bm25 embed cross     # all prepared steps

For each step in <data-root>/<split>.jsonl, every element of the page (Mind2Web's
pos_candidates + neg_candidates with a box) is ranked against the task and the last
previous actions (ddcu.data.rank). Recall@k = a positive is in the top k, over two pools:
- page: every element of the full page (MindAct's candidate-generation setting);
- window: only the elements shown in the step's 1280x960 crop (what the decide prompt
  can show; the crop always contains the positive, see ddcu.data.mind2web).
Latency is the wall-clock time of one rank() call (tokenize + score + sort) per pool.
Writes runs/ranker/recall.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from ddcu.data import mind2web, rank
from ddcu.train.sft_data import load_records

TEST_SPLITS = ("test_task", "test_website", "test_domain")
K = (10, 20, 30, 50)


def best_positive_rank(ranker: rank.Ranker, task: str, history: list[str], elements: list[mind2web.PageElement]) -> int | None:
    order = rank.rank(ranker, task, history, [rank.element_doc(pe.role, pe.text, pe.element.attrs) for pe in elements])
    return next((r for r, i in enumerate(order) if elements[i].positive), None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=TEST_SPLITS, default=list(TEST_SPLITS))
    parser.add_argument("--rankers", nargs="+", choices=rank.RANKERS, default=list(rank.RANKERS))
    parser.add_argument("--limit", type=int, default=0, help="steps per split, 0 = all")
    parser.add_argument("--data-root", type=Path, default=Path("data/mind2web/full"))
    parser.add_argument("--out", type=Path, default=Path("runs/ranker/recall.json"))
    args = parser.parse_args()
    rankers = {name: rank.make_ranker(name) for name in args.rankers}

    summary = {}
    for split in args.splits:
        records = load_records([args.data_root / f"{split}.jsonl"])[:args.limit or None]
        found = {(name, pool): [] for name in rankers for pool in ("page", "window")}
        latency = {key: [] for key in found}
        sizes = {"page": [], "window": []}
        for row in mind2web.iter_split_rows(split, {r["action_uid"] for r in records}):
            elements = mind2web.page_elements(row)
            pools = {"page": elements, "window": mind2web.in_window(elements, mind2web.step_window(row))}
            for pool, pool_elements in pools.items():
                sizes[pool].append(len(pool_elements))
                for name, ranker in rankers.items():
                    start = time.perf_counter()
                    found[name, pool].append(best_positive_rank(ranker, row["confirmed_task"], mind2web.row_history(row),
                                                                pool_elements))
                    latency[name, pool].append(time.perf_counter() - start)
        summary[split] = {"steps": len(sizes["page"]),
                          "elements": {pool: statistics.mean(v) for pool, v in sizes.items()}}
        for (name, pool), ranks in found.items():
            summary[split][f"{name}/{pool}"] = {
                **{f"recall@{k}": statistics.mean(r is not None and r < k for r in ranks) for k in K},
                "positive_in_pool": statistics.mean(r is not None for r in ranks),
                "latency_ms": 1000 * statistics.mean(latency[name, pool]),
                "latency_median_ms": 1000 * statistics.median(latency[name, pool]),
            }
        print(split, json.dumps(summary[split]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
