#!/usr/bin/env bash
# Kards (kanban). Static; Font Awesome 4.7 is vendored from cdnjs so the app runs offline.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$here/../fetch_upstream.sh" waterrmalann/kards 790b31b83b1de6a60d266ade7927e55f65006ee4 "$here/upstream"
rm -rf "$here/site" && mkdir "$here/site"
cp -r "$here/upstream/index.html" "$here/upstream/css" "$here/upstream/js" "$here/upstream/icons" "$here/site/"
mkdir -p "$here/site/vendor/font-awesome/css" "$here/site/vendor/font-awesome/fonts"
fa=https://cdnjs.cloudflare.com/ajax/libs/font-awesome/4.7.0
curl -fsSL "$fa/css/font-awesome.min.css" -o "$here/site/vendor/font-awesome/css/font-awesome.min.css"
for f in fontawesome-webfont.woff2 fontawesome-webfont.woff fontawesome-webfont.ttf; do
  curl -fsSL "$fa/fonts/$f" -o "$here/site/vendor/font-awesome/fonts/$f"
done
python3 - "$here/site/index.html" <<'PY'
import re, sys
path = sys.argv[1]
html = open(path).read()
html = re.sub(r'<link rel="stylesheet" href="https://cdnjs[^>]*font-awesome[^>]*>',
              '<link rel="stylesheet" href="vendor/font-awesome/css/font-awesome.min.css">', html)
open(path, "w").write(html)
PY
