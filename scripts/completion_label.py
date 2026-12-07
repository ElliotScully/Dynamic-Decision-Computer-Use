"""Features for the task-complete head: the decide readout of a model on factory trace states.

    # on Modal (GPU), one shard per container:
    uv run modal run modal_app.py::script --gpu A10 --name completion_label.py \
        --args "--model-id checkpoints/merged/sft-f-venus --shard 0 --shards 2 --out data/completion/sft-f_0.jsonl"

A state is labelled complete when its trace step is DONE: the oracle's last step on the solved
screen (data/factory) or a DONE label on a success screen the acting model reached (data/dagger,
including screens after it overshot). Every other state is incomplete. Kept: every complete
state, every state one step before the end of an oracle episode (the screen just before the
final submit, the hardest negative), and `--keep-percent` of the rest (fixed by a hash).

Writes <out> (one row per state: ids, label, gate features, P(DONE) of the decide readout) and
<out>.hidden.npy (the readout hidden state, float16), as ddcu.gate.features reads them.
"""

from __future__ import annotations

import argparse
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ddcu.gate.features import save_rows, state_features
from ddcu.model.backbone import Backbone, BackboneConfig
from ddcu.model.decide import decide_readout
from ddcu.teacher.export import record_observation
from ddcu.train.sft_data import load_records
from ddcu.types import ActionType

DEFAULT_TRACES = [Path("data/factory/traces_train.jsonl"), Path("data/dagger/r1/traces_train.jsonl")]


def is_complete(record: dict) -> bool:
    return record["action"]["type"] == ActionType.DONE


def select(records: list[dict], keep_percent: int) -> list[dict]:
    last_step: dict[tuple, int] = defaultdict(int)
    for r in records:
        key = (r["source"], r["task"], r["seed"])
        last_step[key] = max(last_step[key], r["step"])
    keep = []
    for r in records:
        before_end = r["source"] == "factory" and r["step"] == last_step[(r["source"], r["task"], r["seed"])] - 1
        sampled = zlib.crc32(f"{r['source']}/{r['task']}/{r['seed']}/{r['step']}".encode()) % 100 < keep_percent
        if is_complete(r) or before_end or sampled:
            keep.append(r)
    return keep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--traces", type=Path, nargs="+", default=DEFAULT_TRACES)
    parser.add_argument("--keep-percent", type=int, default=25)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    records = select(load_records(args.traces), args.keep_percent)[args.shard::args.shards][: args.limit]
    print(f"{len(records)} states ({sum(map(is_complete, records))} complete) -> {args.out}", flush=True)
    backbone = Backbone(BackboneConfig(model_id=args.model_id))
    rows, hidden = [], []
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:  # decode screenshots ahead of the GPU
        for i, (record, obs) in enumerate(zip(records, pool.map(record_observation, records)), 1):
            readout = decide_readout(backbone, obs, with_hidden=True)
            probs = dict(zip((c.action.type for c in readout.choices), readout.probs.tolist()))
            rows.append({
                "task": record["task"], "seed": record["seed"], "step": record["step"],
                "source": record["source"], "complete": is_complete(record),
                "p_done": probs.get(ActionType.DONE, 0.0),
                "features": state_features(readout.logits, readout.choices, obs),
            })
            hidden.append(readout.hidden.numpy().astype("float16"))
            if i % 1000 == 0:
                print(f"{i}/{len(records)} {time.perf_counter() - start:.0f}s", flush=True)
    save_rows(rows, hidden, args.out)
    print(f"wrote {len(rows)} rows in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
