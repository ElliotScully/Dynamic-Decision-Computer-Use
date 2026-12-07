#!/usr/bin/env bash
# Rebuild every app's site/ directory (needs network; conduit also needs podman).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
for build in "$here"/*/build.sh; do
  echo "== $(basename "$(dirname "$build")")"
  "$build"
done
