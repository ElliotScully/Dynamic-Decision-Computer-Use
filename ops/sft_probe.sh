#!/bin/bash
# Training-speed probes: 60 steps of the SFT-f mix per config; compare sec_per_step / max_mem_gib.
set -u
cd "$(dirname "$0")/.."
source ops/gpu_slot.sh
MIX='--traces data/teacher/traces_v2_train.jsonl data/teacher/traces_v1_valid_train.jsonl data/self/traces_v1_valid_train.jsonl data/subgoals/train.jsonl data/subgoals/planner_train.jsonl data/mind2web/train_hard.jsonl data/replay/grounding_train.jsonl data/factory/traces_train.jsonl --source-weights teacher=1 self=1 teacher-subgoal=1 self-subgoal=1 mind2web-hard=1 grounding=0.5 planner=0.5 factory=0.47 --steps 60 --batch-size 16 --grad-accum 1 --a11y-dropout 0.2 --eval-every 1000 --val-limit 10 --model-id inclusionAI/UI-Venus-1.5-2B --no-resume'
probe() {  # name cpu extra-flags
  gpu_slot
  uv run modal run modal_app.py::sft --run probe-$1 --cpu $2 --timeout 3600 --flags "$MIX $3" > runs/evals/probe-$1.log 2>&1
  echo "$1: $(grep '"split": "train"' runs/evals/probe-$1.log | tail -3 | python3 -c 'import sys,json
rs=[json.loads(l[l.index("{"):]) for l in sys.stdin]
print("sec/step %.2f  mem %.1f GiB" % (sum(r["sec_per_step"] for r in rs)/len(rs), max(r["max_mem_gib"] for r in rs)))' 2>&1)"
}
probe base-cpu16 16 "--num-workers 15" &
sleep 20; probe nockpt-b8 8 "--num-workers 7 --no-grad-checkpointing --batch-size 8 --grad-accum 2" &
wait
