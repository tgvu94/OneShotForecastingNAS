#!/usr/bin/env bash
# One-time setup of the DistilTS reproduction (Survey/experiments/fmteacher-plan.md, step D2).  Run on a login node with internet:
#   source pilot/env.sh && bash pilot/distilts_setup.sh
# It puts next to the nas tree: DistilTS/ (the released code at the commit below, unchanged), TimeMoE-50M/ (the teacher
# weights, where the released scripts look for them: ../TimeMoE-50M), and DistilTS/dataset/ETT-small/ETTh1.csv (a link to
# all_datasets/LTSF/ETT-small).  The venv is $DISTILTS_VENV (default ~/distilts-venv): torch, transformers 4.40.x,
# numpy below 2, pandas, scikit-learn, scipy, matplotlib, tqdm, accelerate.  uni2ts and chronos-forecasting are not
# installed; pilot/distilts_run.py gives empty modules for the two teachers that need them.
set -euo pipefail
COMMIT=0f6982a9606245747f82e5101884fdfb6e3ecafd
cd "${NAS_ROOT:?source pilot/env.sh first}"
[ -d DistilTS/.git ] || git clone -q https://github.com/itsnotacie/DistilTS-ICASSP2026 DistilTS
git -C DistilTS checkout -q "$COMMIT"
data="$(dirname "$NAS_ROOT")/all_datasets/LTSF/ETT-small"
[ -s "$data/ETTh1.csv" ] || { echo "missing $data/ETTh1.csv"; exit 1; }
mkdir -p DistilTS/dataset && ln -sfn "$data" DistilTS/dataset/ETT-small
if [ ! -s TimeMoE-50M/config.json ]; then
  "${DISTILTS_VENV:-$HOME/distilts-venv}/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download('Maple728/TimeMoE-50M', local_dir='TimeMoE-50M')"
fi
echo "DistilTS $(git -C DistilTS rev-parse --short HEAD); weights: $(ls TimeMoE-50M | tr '\n' ' '); rows of ETTh1.csv: $(wc -l < "$data/ETTh1.csv")"
