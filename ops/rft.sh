#!/bin/bash
# Self-training rounds (rejection sampling, scripts/harvest_rft.py), all local:
#   round r: the round r-1 model plays the factory's train apps; its own must-stop successes from
#   every round so far are added to the history-v2 recipe (runs/local/common_flags.txt); QLoRA
#   from SFT-f to step 750; evaluated like the control (local-fidelity, which is round 0).
#   nohup setsid bash ops/rft.sh [first round] [last round] > runs/local/rft.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ops/local_lib.sh
FIRST=${1:-1} LAST=${2:-2}
export DDCU_BROWSER_SLOTS=4 DDCU_MIN_FREE_MB=6000
log "rft rounds $FIRST..$LAST"
for r in $(seq $FIRST $LAST); do
  if [ $r = 1 ]; then ADAPTER=""; else ADAPTER="--adapter checkpoints/sft/local-rft$((r - 1))/step750"; fi
  if [ ! -f data/rft/rft$r/traces_train.jsonl ]; then
    gpu_gate
    log "harvest rft$r ${ADAPTER:-(SFT-f)}"
    MEM_MAX=16G bash ops/local_job.sh uv run python scripts/harvest_rft.py --model-id $BASE --load-in-4bit \
      $ADAPTER --round $r --name rft$r --workers 3 > runs/local/harvest-rft$r.log 2>&1 ||
      { log "harvest rft$r failed"; exit 1; }
    log "harvest rft$r: $(tail -2 runs/local/harvest-rft$r.log | head -1)"
  fi
  RFT=$(for i in $(seq 1 $r); do printf 'data/rft/rft%s/traces_train.jsonl ' $i; done)
  FLAGS=$(sed -E "s#--traces #--traces $RFT#; s#--source-weights #--source-weights rft=1 rft-done=${RFT_DONE_WEIGHT:-3} #" runs/local/common_flags.txt)
  train local-rft$r $FLAGS
  wait_step local-rft$r 750 || exit 1
  evaluate local-rft$r "--adapter checkpoints/sft/local-rft$r/step750"
done
log "rft done"
