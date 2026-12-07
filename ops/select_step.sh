#!/bin/bash
# Pick an SFT run's checkpoint by held-out factory success with the model required to stop
# (decide_stop), which tracks real-app behavior better than val accuracy. Merges and scores
# each given step in parallel, prints the scores and writes the winner to
# checkpoints/sft/<run>/selected.json.
#   bash ops/select_step.sh <run> 500 1000 1500
set -u
cd "$(dirname "$0")/.."
R=$1; shift
source ops/gpu_slot.sh
L=runs/evals/$R/select; mkdir -p $L checkpoints/sft/$R
for N in "$@"; do
  gpu_slot
  ( uv run modal run modal_app.py::script --gpu A10 --name merge_adapter.py \
      --args "checkpoints/sft/$R/step$N checkpoints/merged/$R-s$N --device cuda" > $L/merge$N.log 2>&1 &&
    uv run modal run modal_app.py::script --browser --gpu A10 --name run_baseline.py \
      --args "--policy decide --tasks $(cat ops/factory_heldout.txt) --seeds 5 --max-steps 12 --workers 4 --must-stop --model-id checkpoints/merged/$R-s$N --out runs/factory/$R-s$N" > $L/factory$N.log 2>&1 &&
    uv run modal volume get --force ddcu runs/factory/$R-s$N runs/factory/ > /dev/null 2>&1 ) &
  sleep 20
done
wait
python3 - "$R" "$@" <<'PY'
import json, sys
run, steps = sys.argv[1], sys.argv[2:]
scores = {}
for n in steps:
    try:
        scores[n] = json.load(open(f"runs/factory/{run}-s{n}/decide_stop.summary.json"))["success_rate"]
    except FileNotFoundError:
        print(f"step {n}: no result")
for n, s in scores.items():
    print(f"step {n}: factory (must stop) {s:.1%}")
best = max(scores, key=lambda n: (scores[n], -int(n)))  # ties: the earlier step
json.dump({"step": int(best), "factory_stop": scores[best], "scores": scores},
          open(f"checkpoints/sft/{run}/selected.json", "w"))
print(f"selected step {best}")
PY
