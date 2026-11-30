#!/usr/bin/env bash
# Puts the released code of AutoCTS++ next to the nas tree and links the data files where that code reads them
# (Survey/experiments/autoctspp-plan.md).  Run on a login node (it needs the network).  Idempotent.
#   $NAS_ROOT/AutoCTS_plusplus                      the upstream repository at commit $AUTOCTSPP_COMMIT, unchanged
#   $NAS_ROOT/AutoCTS_plusplus/data/PEMS-BAY/       pems-bay.h5 and adj_mx_bay.pkl, links into $NAS_DATA_ROOT/PEMS
#   $NAS_ROOT/AutoCTS_plusplus/data/sz_taxi/        sz_speed.csv and sz_adj.csv of the T-GCN repository (github.com/lehaifeng/T-GCN,
#                                                   folder data), downloaded to $NAS_DATA_ROOT/SZTAXI when they are not there
#   $NAS_ROOT/AutoCTS_plusplus/data/PEMSD7M/        PEMSD7M.npz and adj.npz, built in $NAS_DATA_ROOT/PEMSD7M from the two 228-station
#                                                   files of the STGCN repository (github.com/VeritasYin/STGCN_IJCAI-18, dataset/
#                                                   PeMSD7_Full.zip).  The release reads these two names and does not hold the files.
#                                                   PEMSD7M.npz: key data, [12671, 228, 1], the speed file from its second row (the
#                                                   count of the AutoCTS++ paper).  adj.npz: a sparse matrix, the kernel of the STGCN
#                                                   code on the distance file: exp(-(d / 10 km)^2 / 0.1), kept where it is at least
#                                                   0.5, zero on the diagonal.  The adjacency file of the authors is not public.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
UP="$NAS_ROOT/AutoCTS_plusplus"; COMMIT="${AUTOCTSPP_COMMIT:-1dd7db4}"
if [ ! -d "$UP/.git" ]; then git clone -q https://github.com/decisionintelligence/AutoCTS_plusplus "$UP"; fi
git -C "$UP" checkout -q "$COMMIT"
for f in PEMS-BAY.h5 adj_mx_bay.pkl; do [ -s "$NAS_DATA_ROOT/PEMS/$f" ] || { echo "missing $NAS_DATA_ROOT/PEMS/$f"; exit 1; }; done
mkdir -p "$UP/data/PEMS-BAY"
ln -sfn "$NAS_DATA_ROOT/PEMS/PEMS-BAY.h5" "$UP/data/PEMS-BAY/pems-bay.h5"
ln -sfn "$NAS_DATA_ROOT/PEMS/adj_mx_bay.pkl" "$UP/data/PEMS-BAY/adj_mx_bay.pkl"
mkdir -p "$NAS_DATA_ROOT/SZTAXI" "$UP/data/sz_taxi"
for f in sz_speed.csv sz_adj.csv; do
  [ -s "$NAS_DATA_ROOT/SZTAXI/$f" ] || curl -sfL -o "$NAS_DATA_ROOT/SZTAXI/$f" "https://raw.githubusercontent.com/lehaifeng/T-GCN/master/data/$f"
  ln -sfn "$NAS_DATA_ROOT/SZTAXI/$f" "$UP/data/sz_taxi/$f"
done
D7="$NAS_DATA_ROOT/PEMSD7M"; mkdir -p "$D7" "$UP/data/PEMSD7M"
if [ ! -s "$D7/PEMSD7M.npz" ] || [ ! -s "$D7/adj.npz" ]; then
  [ -s "$D7/PeMSD7_Full.zip" ] || curl -sfL -o "$D7/PeMSD7_Full.zip" "https://raw.githubusercontent.com/VeritasYin/STGCN_IJCAI-18/master/dataset/PeMSD7_Full.zip"
  unzip -o -q "$D7/PeMSD7_Full.zip" "PeMSD7_V_228.csv" "PeMSD7_W_228.csv" -d "$D7"
  python - "$D7" <<'EOF'
import sys
import numpy as np, pandas as pd, scipy.sparse as sp
d = sys.argv[1]
v = pd.read_csv(f"{d}/PeMSD7_V_228.csv", header=None).values
w = pd.read_csv(f"{d}/PeMSD7_W_228.csv", header=None).values
assert v.shape == (12672, 228) and w.shape == (228, 228), (v.shape, w.shape)
np.savez_compressed(f"{d}/PEMSD7M.npz", data=v[1:, :, None].astype("float32"))
k = np.exp(-((w / 10000.0) ** 2) / 0.1)
a = k * (k >= 0.5) * (1 - np.eye(228))
sp.save_npz(f"{d}/adj.npz", sp.csr_matrix(a.astype("float32")))
print("PEMSD7M rows", len(v) - 1, "edges", int((a > 0).sum()))
EOF
fi
for f in PEMSD7M.npz adj.npz; do ln -sfn "$D7/$f" "$UP/data/PEMSD7M/$f"; done
echo "upstream $(git -C "$UP" rev-parse --short HEAD) at $UP"; ls -l "$UP/data/PEMSD7M" "$UP/data/PEMS-BAY" "$UP/data/sz_taxi" "$UP/NAS_Net/AHC/AHC_param"
