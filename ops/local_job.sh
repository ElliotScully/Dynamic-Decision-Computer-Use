#!/bin/bash
# Run one heavy local job safely: in a systemd user scope with a RAM cap (the kernel OOM-kills only
# this job, never the desktop), under the GPU watchdog (ops/gpu_watchdog.sh). The job gets no
# display and no session D-Bus, so its headless browsers stay off the desktop's accessibility bus
# (they showed up there as "Google Chrome for Testing" apps and confused desktop checks).
#   MEM_MAX=14G LIMIT_MB=7700 bash ops/local_job.sh <command...>
set -u
cd "$(dirname "$0")/.."
export DDCU_GPU_FRACTION=${DDCU_GPU_FRACTION:-0.9}
exec systemd-run --user --scope --quiet -p MemoryMax=${MEM_MAX:-14G} -p MemorySwapMax=0 \
  env -u DISPLAY -u WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS=disabled: NO_AT_BRIDGE=1 \
  LIMIT_MB=${LIMIT_MB:-7700} bash ops/gpu_watchdog.sh "$@"
