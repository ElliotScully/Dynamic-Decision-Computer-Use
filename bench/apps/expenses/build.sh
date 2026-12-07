#!/usr/bin/env bash
# Expense Tracker (plain HTML/CSS/JS), copied as is.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$here/../fetch_upstream.sh" illostephanie4/expense-tracker 965561cd639470eba39f0099ebb43073245ae514 "$here/upstream"
rm -rf "$here/site" && mkdir "$here/site"
cp -r "$here/upstream/index.html" "$here/upstream/css" "$here/upstream/js" "$here/site/"
