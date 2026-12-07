#!/usr/bin/env bash
# Simple Note App (plain HTML/CSS/JS), copied as is.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$here/../fetch_upstream.sh" mohammedasker/NotesApp 346d89c84959b8df2b86c082178b8a0bdb78988e "$here/upstream"
rm -rf "$here/site" && mkdir "$here/site"
cp "$here/upstream/index.html" "$here/upstream/main.js" "$here/upstream/style.css" "$here/site/"
