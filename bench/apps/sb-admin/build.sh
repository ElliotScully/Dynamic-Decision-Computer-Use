#!/usr/bin/env bash
# SB Admin 2 (Bootstrap 4 admin template). Static pages plus the committed vendor/ libraries;
# the Google Fonts link is left alone (blocked offline, the page falls back to system fonts).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"$here/../fetch_upstream.sh" startbootstrap/startbootstrap-sb-admin-2 f0309881ef82794a1bd6257cd321801bc38a0f3d "$here/upstream"
rm -rf "$here/site" && mkdir "$here/site"
cp -r "$here/upstream"/*.html "$here/upstream/css" "$here/upstream/js" "$here/upstream/img" "$here/site/"
mkdir "$here/site/vendor"
for lib in bootstrap chart.js datatables fontawesome-free jquery jquery-easing; do
  cp -r "$here/upstream/vendor/$lib" "$here/site/vendor/"
done
rm -rf "$here/site/vendor/fontawesome-free/less" "$here/site/vendor/fontawesome-free/scss" "$here/site/vendor/fontawesome-free/svgs" "$here/site/vendor/fontawesome-free/sprites"
