#!/usr/bin/env bash
# Puts the released code of InfoBatch [qin2024infobatch] and of LargeST [liu2023largest] next to the nas tree, and the files
# that the two roots read (Survey/experiments/infobatch-plan.md).  Run on a login node (it needs the network).  Idempotent.
#   $NAS_ROOT/InfoBatch            the upstream repository at commit $INFOBATCH_COMMIT, unchanged
#   $NAS_ROOT/LargeST              the upstream repository at commit $LARGEST_COMMIT, unchanged
#   $NAS_DATA_ROOT/cifar100        the CIFAR-100 files as torchvision stores them (the released example reads ./cifar100)
#   $NAS_DATA_ROOT/largest_sd      the SD files in the form of the LargeST loader (python -m pilot.infobatch_data)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
IB="$NAS_ROOT/InfoBatch"; LG="$NAS_ROOT/LargeST"
if [ ! -d "$IB/.git" ]; then git clone -q https://github.com/NUS-HPC-AI-Lab/InfoBatch "$IB"; fi
git -C "$IB" checkout -q "${INFOBATCH_COMMIT:-8bbb012}"
if [ ! -d "$LG/.git" ]; then git clone -q https://github.com/liuxu77/LargeST "$LG"; fi
git -C "$LG" checkout -q "${LARGEST_COMMIT:-b7c6ff5}"
for f in 2019.h5 adjacency.npy ca_meta.csv; do
  [ -s "$NAS_DATA_ROOT/LargeST/$f" ] || { echo "absent: $NAS_DATA_ROOT/LargeST/$f"; exit 1; }
done
python - <<PY
import torchvision
for train in (True, False):
    torchvision.datasets.CIFAR100(root="$NAS_DATA_ROOT/cifar100", train=train, download=True)
PY
sha1sum "$NAS_DATA_ROOT/cifar100/cifar-100-python.tar.gz"
[ -s "$NAS_DATA_ROOT/largest_sd/2019/his.npz" ] || python -m pilot.infobatch_data --write
echo "InfoBatch $(git -C "$IB" rev-parse HEAD) at $IB; LargeST $(git -C "$LG" rev-parse HEAD) at $LG"
