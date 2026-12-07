#!/bin/bash
# Evaluate one SFT run on Modal: merge, then held-out MiniWoB x10 (decide and our own planner),
# ScreenSpot-v2 300 and honest Mind2Web ranked top-30. Usage: ops/eval_run.sh <run> [adapter|step<N>]
set -u
R=$1; A=${2:-adapter}
source ops/gpu_slot.sh
L=runs/evals/$R; mkdir -p $L
M=checkpoints/merged/$R
gpu_slot; uv run modal run modal_app.py::script --gpu A10 --name merge_adapter.py \
  --args "checkpoints/sft/$R/$A $M --device cuda" > $L/merge.log 2>&1 || { echo "merge failed"; exit 1; }
gpu_slot; uv run modal run modal_app.py::script --browser --gpu A10 --name run_baseline.py \
  --args "--policy decide --split heldout --seeds 10 --workers 4 --model-id $M --out runs/v2/$R" > $L/miniwob.log 2>&1 & sleep 45
gpu_slot; uv run modal run modal_app.py::script --browser --gpu A10 --name run_baseline.py \
  --args "--policy planner --planner-local --planner-lazy --threshold 0.9 --split heldout --seeds 10 --workers 4 --model-id $M --out runs/planner/$R-local" > $L/planner.log 2>&1 & sleep 45
gpu_slot; uv run modal run modal_app.py::script --gpu A10 --name eval_screenspot.py \
  --args "--text --limit 300 --max-visual-tokens 2048 --model-id $M --out runs/compare/screenspot_$R.json" > $L/screenspot.log 2>&1 & sleep 45
gpu_slot; uv run modal run modal_app.py::script --gpu A10 --name eval_mind2web.py \
  --args "--model-id $M --data-root data/mind2web/full --hard --candidates ranked --ranker cross --top-k 30 --out runs/mind2web/hard/$R" > $L/mind2web.log 2>&1 &
wait
for d in runs/v2/$R runs/planner/$R-local runs/mind2web/hard/$R; do
  mkdir -p $(dirname $d); uv run modal volume get --force ddcu $d $(dirname $d)/ > /dev/null 2>&1
done
uv run modal volume get --force ddcu runs/compare/screenspot_$R.json runs/compare/ > /dev/null 2>&1
echo "done $R"
