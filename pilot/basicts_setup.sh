#!/usr/bin/env bash
# Puts BasicTS at commit 9a10e45 next to the nas tree and builds ~/basicts-venv.  Run on a login node (it needs the network).  Idempotent.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
UP="$NAS_ROOT/BasicTS"
[ -d "$UP/.git" ] || git clone -q https://github.com/GestaltCogTeam/BasicTS "$UP"
git -C "$UP" checkout -q 9a10e45
BV="$HOME/basicts-venv"
if [ ! -x "$BV/bin/python" ]; then
  deactivate 2>/dev/null || true
  module load python/3.11
  virtualenv --no-download "$BV"
fi
"$BV/bin/python" -c "import torch, easytorch, easydict, tables, sklearn, setproctitle, tensorboard, timm, pandas, scipy" 2>/dev/null || {
  "$BV/bin/pip" install --no-index -q torch==2.14.1 easydict packaging setproctitle pandas scikit-learn tables sympy tensorboard timm scipy tqdm
  # --no-deps: with its requirements, pip takes torch from the network in place of the build of the cluster
  "$BV/bin/pip" install -q --no-deps easy-torch==1.3.3
}
echo "BasicTS $(git -C "$UP" rev-parse --short HEAD) at $UP; venv $BV"
"$BV/bin/python" -c "import torch, easytorch; print('torch', torch.__version__, 'easytorch', easytorch.__version__)"
