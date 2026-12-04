#!/usr/bin/env bash
# Puts the released code of FlexST and its public data files next to the nas tree (Survey/experiments/fmroute-plan.md,
# Section 11.12).  Run on a login node (it needs the network).  Idempotent.
#   $NAS_ROOT/FlexST                    the upstream repository at commit $FLEXST_COMMIT, with one change: a missing comma in
#                                       utils/dataloader.py (the released file does not compile)
#   $NAS_ROOT/FlexST/data/<NAME>/       the archives of huggingface.co/datasets/hkuds/OpenCity-dataset that the loader reads
#   $NAS_ROOT/FlexST/deps               PyYAML, which ~/basicts-venv does not hold
#   $NAS_DATA_ROOT/flexst/              the archives, and ca_his_raw_2020.h5 for pilot.flexst_data
# The files of PEMS03, PEMS04, PEMS07, PEMS08 and sd come from pilot.flexst_data.  No weights are released.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
UP="$NAS_ROOT/FlexST"; COMMIT="${FLEXST_COMMIT:-1d682c0}"; HF=https://huggingface.co/datasets/hkuds/OpenCity-dataset/resolve/main
if [ ! -d "$UP/.git" ]; then git clone -q https://github.com/liuzhouyang/FlexST "$UP"; fi
git -C "$UP" checkout -q "$COMMIT"
sed -i 's/data_val, args.batch_size scale, task/data_val, args.batch_size, scale, task/' "$UP/utils/dataloader.py"
"$HOME/basicts-venv/bin/python" -m py_compile "$UP/utils/dataloader.py"
[ -d "$UP/deps/yaml" ] || "$HOME/basicts-venv/bin/pip" install -q --target "$UP/deps" pyyaml
D="$NAS_DATA_ROOT/flexst"; mkdir -p "$D" "$UP/data/adj_mx" "$UP/data/data"
for n in NYC_TAXI TrafficHZ TrafficJN TrafficSH PEMS_BAY METR_LA CD_DIDI; do
  [ -s "$D/$n.zip" ] || curl -sSL --fail -o "$D/$n.zip" "$HF/$n.zip"
  [ -s "$UP/data/$n/$n.npz" ] || unzip -o -q "$D/$n.zip" "$n/$n.npz" "$n/${n}_rn_adj.npy" -d "$UP/data"
done
for n in ca_meta ca_rn_adj.npy ca_his_raw_2020.h5; do
  [ -s "$D/$n.zip" ] || curl -sSL --fail -o "$D/$n.zip" "$HF/$n.zip"
done
[ -s "$D/ca_meta.csv" ] || unzip -o -q -j "$D/ca_meta.zip" -d "$D"
[ -s "$D/ca_rn_adj.npy" ] || unzip -o -q -j "$D/ca_rn_adj.npy.zip" -d "$D"
[ -s "$D/ca_his_raw_2020.h5" ] || unzip -o -q -j "$D/ca_his_raw_2020.h5.zip" -d "$D"
echo "upstream $(git -C "$UP" rev-parse --short HEAD) at $UP"; ls -la "$D"; sha1sum "$D"/*.zip
