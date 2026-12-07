#!/bin/bash
# Run a command on the shared local GPU; kill its whole process group if total GPU memory
# (all processes, display included) goes above LIMIT_MB, so the display never loses its framebuffer.
#   LIMIT_MB=6600 bash ops/gpu_watchdog.sh <command...>
LIMIT_MB=${LIMIT_MB:-6600}
setsid "$@" &
PID=$!
PEAK=0
while kill -0 $PID 2>/dev/null; do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$USED" -gt "$PEAK" ] && PEAK=$USED
  if [ "$USED" -gt "$LIMIT_MB" ]; then
    echo "watchdog: GPU at ${USED} MiB > ${LIMIT_MB}, killing" >&2
    kill -9 -- -$PID
    break
  fi
  sleep 0.5
done
wait $PID; CODE=$?
echo "watchdog: peak total GPU ${PEAK} MiB, exit $CODE" >&2
exit $CODE
