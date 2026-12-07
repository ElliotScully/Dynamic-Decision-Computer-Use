# Shared steps for local overnight runs (source it). Limits: TRAIN_MEM_MAX, TRAIN_EXTRA (more train
# flags), EVAL_MEM_MAX, EVAL_WORKERS, FACTORY_POLICY (run_baseline --policy, default decide), EVAL_QUANT (default --load-in-4bit; empty for bf16). One GPU job at a time, each inside
# ops/local_job.sh (RAM cap + GPU watchdog). Runs QLoRA from SFT-f and evaluates the 4-bit base
# plus the unmerged adapter: held-out factory x5 (must stop) and TestBench clean.
BASE=checkpoints/merged/sft-f-venus
log() { echo "[$(date +%H:%M)] $*"; }

wait_step() {  # wait_step <run> <step>: wait for the checkpoint and val row, then stop the trainer
  local R=$1 S=$2
  until [ -f checkpoints/sft/$R/step$S/adapter_model.safetensors ] &&
        grep -q "\"step\": $S, \"split\": \"val\"" checkpoints/sft/$R/metrics.jsonl 2>/dev/null; do
    if [ ! -f runs/local/$R.active ] && ! pgrep -f "train_sft.py.*checkpoints/sft/$R\b" > /dev/null; then
      log "trainer $R exited before step $S"; return 1
    fi
    sleep 30
  done
  sleep 20
  touch runs/local/$R.done  # the trainer's loop in train() ends instead of resuming
  pkill -f "train_sft.py.*checkpoints/sft/$R\b"; sleep 15
  log "$R reached step $S; trainer stopped"
}

gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
gpu_gate() {  # with GPU_GUARD=1: wait until START_FREE_MB is free on the GPU
  [ "${GPU_GUARD:-0}" = 1 ] || return 0
  until [ $(gpu_free) -ge ${START_FREE_MB:-6144} ]; do sleep 30; done
}

train() {  # train <run> <flags...>: start (or resume) a QLoRA run in the background
  # With GPU_GUARD=1 the run starts only when START_FREE_MB is free on the GPU, and is stopped
  # when less than MIN_FREE_MB stays free (another job's burst; the display needs headroom),
  # then resumed from its last checkpoint once START_FREE_MB is free again.
  local R=$1; shift
  log "training $R"
  touch runs/local/$R.active  # wait_step: the run is alive, even while paused
  rm -f runs/local/$R.done
  local crashes=0
  (
    # One trainer loop per run: a second driver on the same run would double the GPU use.
    exec 9> runs/local/$R.lock
    flock -n 9 || { log "$R: another driver is already training it"; exit 1; }
    trap 'rm -f runs/local/'$R'.active' EXIT
    while :; do
      gpu_gate
      [ "${GPU_GUARD:-0}" = 1 ] && log "$R: starting trainer (GPU free $(gpu_free) MB)"
      # Under the guard the trainer gets ~53% of the card (~4.3 GB; 50% ran out on a long example), or its own use (~5.4 GB uncapped)
      # would leave under MIN_FREE_MB and the guard would keep stopping it.
      DDCU_GPU_FRACTION=$([ "${GPU_GUARD:-0}" = 1 ] && echo ${DDCU_GPU_FRACTION:-0.53} || echo ${DDCU_GPU_FRACTION:-0.9}) \
      PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} \
      MEM_MAX=${TRAIN_MEM_MAX:-14G} bash ops/local_job.sh uv run python scripts/train_sft.py --model-id $BASE \
        --load-in-4bit "$@" ${TRAIN_EXTRA:-} --out-dir checkpoints/sft/$R >> runs/local/$R.log 2>&1 &
      local P=$! low=0
      while kill -0 $P 2>/dev/null; do
        sleep 5
        [ "${GPU_GUARD:-0}" = 1 ] || continue
        if [ $(gpu_free) -lt ${MIN_FREE_MB:-1536} ]; then low=$((low + 1)); else low=0; fi
        if [ $low -ge 2 ]; then
          log "$R: GPU free $(gpu_free) MB, stopping until it recovers"
          pkill -f "train_sft.py.*checkpoints/sft/$R\b"; wait $P; continue 2
        fi
      done
      wait $P; local code=$?
      # A crash (e.g. CUDA out of memory on a long example) resumes from the last checkpoint, at
      # most 3 times; a stop by wait_step (it kills the trainer at the target step) ends the loop.
      if [ $code -ne 0 ] && [ ! -f runs/local/$R.done ] && [ $((crashes += 1)) -le 3 ]; then
        log "$R: trainer exited with $code, resuming from the last checkpoint ($crashes/3)"; continue
      fi
      exit
    done
  ) &
  sleep 60
}

eval_factory() {  # eval_factory <name> "<model flags>": held-out factory x5, must stop
  local N=$1 FLAGS=$2
  gpu_gate
  log "eval $N: factory must-stop"
  DDCU_BROWSER_SLOTS=${EVAL_WORKERS:-4} DDCU_MIN_FREE_MB=6000 MEM_MAX=${EVAL_MEM_MAX:-16G} bash ops/local_job.sh uv run python scripts/run_baseline.py \
    --policy ${FACTORY_POLICY:-decide} --model-id $BASE ${EVAL_QUANT---load-in-4bit} $FLAGS --tasks $(cat ops/factory_heldout.txt) \
    --seeds 5 --max-steps 12 --workers ${EVAL_WORKERS:-4} --must-stop --out runs/factory/$N > runs/local/$N-factory.log 2>&1
  log "eval $N: factory exit $?; $(grep -m1 '"success_rate"' runs/local/$N-factory.log)"
}

eval_testbench() {  # eval_testbench <name> "<model flags>": TestBench clean, every flow variant
  local N=$1 FLAGS=$2
  gpu_gate
  log "eval $N: TestBench"
  DDCU_BROWSER_SLOTS=${EVAL_WORKERS:-4} DDCU_MIN_FREE_MB=6000 MEM_MAX=${EVAL_MEM_MAX:-16G} bash ops/local_job.sh uv run python scripts/run_testbench.py \
    --policy model --allow-local-model --model-id $BASE ${EVAL_QUANT---load-in-4bit} $FLAGS --bugs none --workers ${EVAL_WORKERS:-4} \
    --out runs/testbench/$N-clean.jsonl > runs/local/$N-testbench.log 2>&1
  log "eval $N: TestBench exit $?; $(grep 'policy: model' runs/local/$N-testbench.log)"
}

eval_v2_heldout() {  # eval_v2_heldout <name> "<model flags>": the 19 factory v2 held-out apps x5, must stop
  gpu_gate
  log "eval $1: factory v2 held-out"
  DDCU_BROWSER_SLOTS=${EVAL_WORKERS:-4} DDCU_MIN_FREE_MB=6000 MEM_MAX=${EVAL_MEM_MAX:-16G} bash ops/local_job.sh uv run python scripts/run_baseline.py \
    --policy ${FACTORY_POLICY:-decide} --model-id $BASE ${EVAL_QUANT---load-in-4bit} $2 --tasks $(cat ops/factory_v2_heldout.txt) \
    --seeds 5 --max-steps 12 --workers ${EVAL_WORKERS:-4} --must-stop --out runs/factory-v2/$1 > runs/local/$1-factory-v2.log 2>&1
  log "eval $1: factory v2 exit $?; $(grep -m1 '"success_rate"' runs/local/$1-factory-v2.log)"
}

evaluate() {  # evaluate <name> "<model flags>"
  eval_factory "$@"
  eval_testbench "$@"
}
