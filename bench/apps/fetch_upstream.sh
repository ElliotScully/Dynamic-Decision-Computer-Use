#!/usr/bin/env bash
# Usage: fetch_upstream.sh <github owner/repo> <commit> <dest dir>
# Downloads one pinned commit as a tarball into <dest dir> (emptied first). Nothing in it is
# executed here; build steps that run upstream tooling happen in a podman container.
set -euo pipefail
repo=$1 commit=$2 dest=$3
rm -rf "$dest" && mkdir -p "$dest"
curl -fsSL "https://codeload.github.com/${repo}/tar.gz/${commit}" | tar xz --strip-components=1 -C "$dest"
