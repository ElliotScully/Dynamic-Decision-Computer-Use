#!/bin/bash
# Pick the best validated step of an SFT run, then run every eval on it.
#   bash ops/after_sft.sh <run> [<training call id to wait for first>]
set -u
cd "$(dirname "$0")/.."
S=ops
R=$1
# Pass the training call id to wait for it first; omit it once training is done.
if [ -n "${2:-}" ]; then
  uv run python $S/wait_call.py $2 || { echo "training failed"; exit 1; }
fi
mkdir -p checkpoints/sft/$R
uv run modal volume get --force ddcu checkpoints/sft/$R/best.json checkpoints/sft/$R/ > /dev/null 2>&1
uv run modal volume get --force ddcu checkpoints/sft/$R/metrics.jsonl checkpoints/sft/$R/ > /dev/null 2>&1
# The step from ops/select_step.sh when it ran, else the best val step.
SEL=checkpoints/sft/$R/selected.json; [ -f $SEL ] || SEL=checkpoints/sft/$R/best.json
B=$(python3 -c "import json;print(json.load(open('$SEL'))['step'])")
echo "best step $B"; cat checkpoints/sft/$R/best.json
bash $S/eval_run.sh $R step$B
bash $S/eval_factory.sh $R
source $S/gpu_slot.sh; gpu_slot
uv run modal run modal_app.py::script --name run_testbench.py --browser --gpu A10 \
  --args "--policy model --model-id checkpoints/merged/$R --bugs none --workers 4 --out runs/testbench/$R-clean.jsonl" > runs/evals/$R/testbench.log 2>&1
uv run modal volume get --force ddcu runs/testbench/$R-clean.jsonl runs/testbench/ > /dev/null 2>&1
tail -n 4 runs/evals/$R/testbench.log
