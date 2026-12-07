#!/usr/bin/env bash
# TodoMVC (jquery example), prebuilt dist/ from the pinned upstream commit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$here/../fetch_upstream.sh" tastejs/todomvc ff43b02e59dfa604386bb382034b2cd07c2bcd8a "$here/upstream"
rm -rf "$here/site" && cp -r "$here/upstream/examples/jquery/dist" "$here/site"
echo '{}' > "$here/site/learn.json"  # base.js fetches the TodoMVC learn sidebar JSON; an empty stub avoids a 404
