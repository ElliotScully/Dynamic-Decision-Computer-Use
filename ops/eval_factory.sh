#!/bin/bash
# Held-out factory apps x5 for one merged run, in two modes: solving ends the episode
# (decide.*), and the model must answer DONE itself (decide_stop.*, like a real app).
set -u
R=$1
source ops/gpu_slot.sh
mkdir -p runs/evals/$R runs/factory
for MODE in "" "--must-stop"; do
  gpu_slot
  uv run modal run modal_app.py::script --browser --gpu A10 --name run_baseline.py \
    --args "--policy decide --tasks $(cat ops/factory_heldout.txt) --seeds 5 --max-steps 12 --workers 4 $MODE --model-id checkpoints/merged/$R --out runs/factory/$R" > runs/evals/$R/factory${MODE:+-stop}.log 2>&1 &
  sleep 20
done
wait
uv run modal volume get --force ddcu runs/factory/$R runs/factory/ > /dev/null 2>&1
echo "factory done $R"
