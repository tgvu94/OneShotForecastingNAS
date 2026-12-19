#!/usr/bin/env bash
# The released code of EvoXXLTraffic, the benchmark caches of some districts and the prepared runs of the release, for
# Survey/experiments/fmyearly-plan.md.  Run on a login node (it needs the network).  Idempotent.
#   $NAS_ROOT/EvoXXLTraffic                                         the release at commit $EVOXXL_COMMIT, unchanged
#   $NAS_DATA_ROOT/evoxxl/hf/caches/<district>/<year>/*.npz         the caches at revision $EVOXXL_REVISION of yind7/EvoXXLTraffic
#   results/fmyearly/<district>_h12/refit/<label>/                  prepare_run.py of the release, then its check without a GPU
# Env: DISTRICTS (default "pems05 pems06").  The venv is ~/chronos3-venv (CHRONOS3_VENV).  The data licence is CC BY-NC 4.0.
set -euo pipefail
export NAS_VENV="${CHRONOS3_VENV:-$HOME/chronos3-venv}"
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
UP="$NAS_ROOT/EvoXXLTraffic"; COMMIT="${EVOXXL_COMMIT:-2541a69}"
if [ ! -d "$UP/.git" ]; then git clone -q https://github.com/cruiseresearchgroup/TSAS26-EvoXXLTraffic "$UP"; fi
git -C "$UP" checkout -q "$COMMIT"

REV="${EVOXXL_REVISION:-4cbd8b0edb49879e5051c973f6fc8b4d315daf44}"
D="$NAS_DATA_ROOT/evoxxl/hf"; HF="https://huggingface.co/datasets/yind7/EvoXXLTraffic/resolve/$REV"
mkdir -p "$D"
[ -s "$D/SHA256SUMS.$REV" ] || curl -sSL --fail --retry 3 -o "$D/SHA256SUMS.$REV" "$HF/SHA256SUMS"
for d in ${DISTRICTS:-pems05 pems06}; do
  for p in $(awk -v d="caches/$d/" 'index($2, d) == 1 {print $2}' "$D/SHA256SUMS.$REV"); do
    f="$D/$p"
    if [ ! -s "$f" ]; then
      mkdir -p "$(dirname "$f")"
      curl -sSL --fail --retry 3 -o "$f.part" "$HF/$p"; mv "$f.part" "$f"
    fi
    want=$(awk -v p="$p" '$2 == p {print $1; exit}' "$D/SHA256SUMS.$REV")
    [ "$(sha256sum "$f" | cut -d" " -f1)" = "$want" ] || { echo "checksum of $p differs from the list"; exit 1; }
  done
  python -m pilot.fmyearly prepare --district "$d"
done
echo "release $(git -C "$UP" rev-parse --short HEAD) at $UP; caches $(du -sh "$D/caches" | cut -f1) at $D/caches"
python -c "import torch, numpy, chronos; print('torch', torch.__version__, 'numpy', numpy.__version__)"
