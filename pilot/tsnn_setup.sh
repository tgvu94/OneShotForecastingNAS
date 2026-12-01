#!/usr/bin/env bash
# Puts the released code of TSNN next to the nas tree (Survey/experiments/tsnn-plan.md).  Run on a login node (it needs the
# network).  Idempotent.
#   $NAS_ROOT/TSNN_release    the upstream repository at commit $TSNN_COMMIT, unchanged
# The data is the BasicTS tree at $NAS_ROOT/BasicTS/datasets/<NAME>/data.dat (the format that the released code reads).
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
UP="$NAS_ROOT/TSNN_release"; COMMIT="${TSNN_COMMIT:-e571771}"
if [ ! -d "$UP/.git" ]; then git clone -q https://github.com/pzzzzzm/TSNN_release "$UP"; fi
git -C "$UP" fetch -q origin 2>/dev/null || true
git -C "$UP" checkout -q "$COMMIT"
echo "upstream $(git -C "$UP" rev-parse --short HEAD) at $UP"; sha1sum "$UP/layers.py" "$UP/build_dataset.py"
