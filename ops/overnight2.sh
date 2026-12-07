#!/bin/bash
# Second overnight stage: after ops/overnight.sh finishes the treatment, evaluate plain SFT-f in
# 4-bit (old history, its training format) as the local baseline, then continue local-prev to
# step 1250 and evaluate it again.
set -u
cd "$(dirname "$0")/.."
source ops/local_lib.sh
until [ -f runs/local/treatment.done ] || grep -q "exited before\|done$" runs/local/overnight.log; do sleep 30; done
pgrep -f "ops/overnight.sh" > /dev/null && sleep 60
log "stage 2 start"
evaluate local-sft-f "--history v1"
PREV=$(sed -E 's#(data/[^ ]*_h2)\.jsonl#\1_prev.jsonl#g; s#(data/dagger/h2r[12]/traces_train)\.jsonl#\1_prev.jsonl#g' runs/local/common_flags.txt)
train local-prev $PREV
wait_step local-prev 1250 && evaluate local-prev-s1250 "--adapter checkpoints/sft/local-prev/step1250 --previous-screen"
log "stage 2 done"
