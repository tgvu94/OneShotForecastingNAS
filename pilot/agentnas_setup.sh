#!/usr/bin/env bash
# Puts the released code of AgentNAS and its Python environment next to the nas tree (Survey/experiments/llmsearch-plan.md).
# Run on a login node (it needs the network).  Idempotent.
#   $NAS_ROOT/AgentNAS                         the upstream repository at commit $AGENTNAS_COMMIT, unchanged
#   $AGENTNAS_VENV (default ~/agentnas-venv)   torch of the cluster stack, the upstream package (editable) and its requirements
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
# the real path: the sandbox of pilot/agentnas.sbatch hides the home folder, and the editable install records this path
UP="$(readlink -f "$NAS_ROOT")/AgentNAS"; COMMIT="${AGENTNAS_COMMIT:-d15fbb6}"
if [ ! -d "$UP/.git" ]; then git clone -q https://github.com/alroimfebruary/AgentNAS "$UP"; fi
git -C "$UP" fetch -q origin 2>/dev/null || true
git -C "$UP" checkout -q "$COMMIT"

AV="${AGENTNAS_VENV:-$HOME/agentnas-venv}"
if [ ! -x "$AV/bin/python" ]; then
  deactivate 2>/dev/null || true
  module load python/3.11
  virtualenv --no-download "$AV"
fi
"$AV/bin/python" -c "import torch, torchvision, torchaudio, agentnas, anthropic; assert anthropic.__version__.startswith('0.')" 2>/dev/null || {
  # --no-index: pip with the network picks versions of the requirements that it must build from source
  "$AV/bin/pip" install --no-index -q torch==2.14.0 torchvision torchaudio
  # anthropic 0.x: the upstream client sends temperature, and the API version of the 2.x SDK refuses it
  "$AV/bin/pip" install --no-index -q -e "$UP" anthropic==0.79.0
}
echo "upstream $(git -C "$UP" rev-parse --short HEAD) at $UP; venv $AV"
"$AV/bin/python" -c "import torch, anthropic, agentnas; print('torch', torch.__version__, 'anthropic', anthropic.__version__)"
