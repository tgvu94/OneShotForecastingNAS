#!/usr/bin/env bash
# The release of the city-traffic benchmark (github.com/yandex-research/urban-traffic-benchmark) at $NAS_ROOT/urban-traffic-benchmark,
# its venv and the links of its data folder (Survey/experiments/citytraffic-plan.md).  Run on a login node: compute nodes have no internet.
# The data come from the Kaggle archive by range requests (pilot/citytraffic_fetch.py), into $NAS_DATA_ROOT/CITYTRAFFIC.
# The release reads a paper preset only from a file name city_traffic_<m|l>_<speed|volume>.npz, so data/ holds links of that name.
set -eo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/pilot/env.sh"
REL=$NAS_ROOT/urban-traffic-benchmark; COMMIT=d57ce29; VENV=${CITYTRAFFIC_VENV:-$HOME/citytraffic-venv}
[ -d "$REL/.git" ] || git clone -q https://github.com/yandex-research/urban-traffic-benchmark.git "$REL"
git -C "$REL" checkout -q $COMMIT
mkdir -p "$REL/data"
for f in "$NAS_DATA_ROOT"/CITYTRAFFIC/city-traffic-*-processed.npz; do
  [ -e "$f" ] || continue
  b=$(basename "$f" -processed.npz); ln -sfn "$f" "$REL/data/$(tr 'A-Z-' 'a-z_' <<<"$b").npz"
done
if [ ! -x "$VENV/bin/python" ]; then
  deactivate 2>/dev/null || true
  module load StdEnv/2023 python/3.11
  virtualenv --no-download "$VENV"
  source "$VENV/bin/activate"
  pip install --no-index --upgrade pip
  pip install --no-index torch==2.4.1 dgl==2.4.0 torch_geometric==2.6.1 torch_scatter torch_sparse torchdata==0.8.0 einops==0.8.0 \
    torchdiffeq==0.2.5 numpy==1.26.4 pandas scikit-learn scipy joblib tqdm pyyaml torchmetrics
  pip install --no-deps torch-spatiotemporal==0.9.5
fi
"$VENV/bin/python" -c "import torch, dgl, tsl, torch_geometric; print('torch', torch.__version__, 'dgl', dgl.__version__, 'tsl', tsl.__version__)"
ls -l "$REL/data"
