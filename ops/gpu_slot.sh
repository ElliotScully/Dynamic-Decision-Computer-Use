# Source this file, then call gpu_slot before each Modal launch. It blocks until fewer than
# MAX_GPUS (default 8) containers are running. The workspace limit is 10.
gpu_slot() {
  local max=${MAX_GPUS:-8} n
  while true; do
    n=$(timeout 60 uv run modal container list --json 2>/dev/null | python3 -c "import json,sys; print(len(json.load(sys.stdin)))" 2>/dev/null)
    [ -n "$n" ] && [ "$n" -lt "$max" ] && return 0
    sleep 30
  done
}
