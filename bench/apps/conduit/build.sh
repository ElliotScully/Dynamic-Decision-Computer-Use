#!/usr/bin/env bash
# RealWorld "Conduit" front end (mutoe/vue3-realworld-example-app), built inside a podman
# container with lifecycle scripts disabled. VITE_API_HOST is empty so the app calls /api on
# its own origin, where bench/apps/conduit/mock_api.py answers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$here/../fetch_upstream.sh" mutoe/vue3-realworld-example-app 741c215ef0f674f90fcb03c5493a1b3a3a7f1b03 "$here/upstream"
podman run --rm -v "$here/upstream":/work:Z -w /work -e VITE_API_HOST= docker.io/library/node:22-slim sh -c \
  "npm i -g pnpm@10 >/dev/null 2>&1 && pnpm install --ignore-scripts --frozen-lockfile >/dev/null && pnpm exec vite build"
rm -rf "$here/site" && cp -r "$here/upstream/dist" "$here/site"
