#!/bin/bash
# Overnight local A/B (2026-12-05): history-v2 recipe (control, local-fidelity, started by hand
# beforehand) vs. the same recipe with the previous screen shown too (local-prev). Both QLoRA from
# SFT-f to step 750, evaluated the same way (ops/local_lib.sh). Then ops/overnight2.sh.
#   nohup setsid bash ops/overnight.sh > runs/local/overnight.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
source ops/local_lib.sh
log "start"
wait_step local-fidelity 750 && evaluate local-fidelity "--adapter checkpoints/sft/local-fidelity/step750" &&
  touch runs/local/control.done
PREV=$(sed -E 's#(data/[^ ]*_h2)\.jsonl#\1_prev.jsonl#g; s#(data/dagger/h2r[12]/traces_train)\.jsonl#\1_prev.jsonl#g' runs/local/common_flags.txt)
train local-prev $PREV
wait_step local-prev 750 && evaluate local-prev "--adapter checkpoints/sft/local-prev/step750 --previous-screen" &&
  touch runs/local/treatment.done
log "done"
