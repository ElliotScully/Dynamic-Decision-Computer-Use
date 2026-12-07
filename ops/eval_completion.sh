#!/bin/bash
# SFT-f with the task-complete head at two thresholds: held-out factory (must stop) and TestBench
# clean, plus a plain SFT-f TestBench baseline. Old-format history (v1), as SFT-f was trained.
#   bash ops/eval_completion.sh [head json, default checkpoints/completion/sft-f.json]
set -u
cd "$(dirname "$0")/.."
H=${1:-checkpoints/completion/sft-f.json}; M=checkpoints/merged/sft-f-venus; N=$(basename $H .json)
L=runs/evals/completion; mkdir -p $L runs/factory runs/testbench
source ops/gpu_slot.sh
for T in 0.7 0.9; do
  gpu_slot
  uv run modal run modal_app.py::script --browser --gpu A10 --name run_baseline.py \
    --args "--policy completion --head $H --head-threshold $T --history v1 --tasks $(cat ops/factory_heldout.txt) --seeds 5 --max-steps 12 --workers 4 --must-stop --model-id $M --out runs/factory/sft-f-head" > $L/factory_t$T.log 2>&1 &
  sleep 20
  gpu_slot
  uv run modal run modal_app.py::script --name run_testbench.py --browser --gpu A10 \
    --args "--policy model --model-id $M --head $H --head-threshold $T --history v1 --bugs none --workers 4 --out runs/testbench/sft-f-$N-t$T-clean.jsonl" > $L/testbench_t$T.log 2>&1 &
  sleep 20
done
gpu_slot
uv run modal run modal_app.py::script --name run_testbench.py --browser --gpu A10 \
  --args "--policy model --model-id $M --history v1 --bugs none --workers 4 --out runs/testbench/sft-f-select-clean.jsonl" > $L/testbench_plain.log 2>&1 &
wait
uv run modal volume get --force ddcu runs/factory/sft-f-head runs/factory/ > /dev/null 2>&1
for f in sft-f-$N-t0.7 sft-f-$N-t0.9 sft-f-select; do
  uv run modal volume get --force ddcu runs/testbench/$f-clean.jsonl runs/testbench/ > /dev/null 2>&1
done
grep -h '"success_rate"' $L/factory_t*.log; grep -h "policy: model" $L/testbench_*.log
