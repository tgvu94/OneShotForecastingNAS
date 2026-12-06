#!/usr/bin/env bash
# Login-node setup of Survey/experiments/stkopt-plan.md on one cluster (internet needed; no GPU):
#   the NVIDIA TensorFlow 1 container, UCTB at a fixed commit, the Python packages that UCTB and the driver need (inside the
#   container, into a target folder), and the UCTB data files of METR-LA and PEMS-BAY (uctb/Urban-Dataset, 5-minute speed).
# Usage: bash pilot/stkopt_setup.sh            (idempotent; each part is skipped when it exists)
set -euo pipefail
source "$(dirname "$0")/env.sh"
UCTB_COMMIT=022310ec26fb249c84b0354f8c9c44029eefd53d
SIF=${STKOPT_SIF:-$HOME/scratch/stkopt/sif/tf1.sif}
module load apptainer
[ -s "$SIF" ] || { echo "missing $SIF: apptainer pull tf1.sif docker://nvcr.io/nvidia/tensorflow:23.03-tf1-py3"; exit 1; }
if [ ! -d "$NAS_ROOT/UCTB/.git" ]; then git clone -q https://github.com/uctb/UCTB.git "$NAS_ROOT/UCTB"; fi
git -C "$NAS_ROOT/UCTB" fetch -q origin && git -C "$NAS_ROOT/UCTB" checkout -q "$UCTB_COMMIT"
echo "UCTB $(git -C "$NAS_ROOT/UCTB" rev-parse --short HEAD)"
DEPS="$NAS_ROOT/stkopt-deps"
if [ ! -f "$DEPS/.done" ]; then
  mkdir -p "$DEPS"
  apptainer exec --cleanenv -B /project,/scratch,/home "$SIF" python -c 'import numpy, scipy, pandas; print("\n".join(m.__name__ + "==" + m.__version__ for m in (numpy, scipy, pandas)))' > "$DEPS/constraints.txt"
  cat "$DEPS/constraints.txt"
  apptainer exec --cleanenv -B /project,/scratch,/home "$SIF" pip install -q --target "$DEPS" -c "$DEPS/constraints.txt" statsmodels GPUtil wget chinesecalendar workalendar python-dateutil pyyaml
  touch "$DEPS/.done"
fi
DATA="$NAS_DATA_ROOT/UCTB"
mkdir -p "$DATA"
for f in METR_LA PEMS_BAY; do
  if [ ! -s "$DATA/$f.pkl" ]; then
    curl -sL -o "$DATA/$f.zip" "https://github.com/uctb/Urban-Dataset/raw/main/Public_Datasets/Speed/5_minutes/$f.zip"
    (cd "$DATA" && unzip -o -q "$f.zip" && rm "$f.zip")
  fi
  sha1sum "$DATA/$f.pkl"
done
apptainer exec --cleanenv -B /project,/scratch,/home "$SIF" env PYTHONPATH="$NAS_REPO:$DEPS" STKOPT_UCTB="$NAS_ROOT/UCTB" python -c \
  "import tensorflow as tf, statsmodels; from pilot.stkopt_eval import uctb_import; uctb_import(); print('tf', tf.__version__, 'statsmodels', statsmodels.__version__, 'uctb ok')"
