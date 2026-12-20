#!/usr/bin/env bash
# Donor weights for a new sensor, learned on other cities (Survey/experiments/learnedborrow-plan.md).  A finished part is skipped, so a stopped job is submitted again.
# STEP is a space list of: check, bank, fit, run, table.  LIMIT=16 bounds run to the first windows, into the scratch folder.
export NAS_VENV="${CHRONOS3_VENV:-$HOME/chronos3-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 LEARNEDBORROW_BANK="$SCRATCH/learnedborrow_bank"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step ${STEP:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for s in $STEP; do
  echo "run $s $(date -Is)"
  python -m pilot.learnedborrow "$s" --limit "${LIMIT:-0}" || { echo "FAILED $s"; exit 1; }
done
echo "end $(date -Is)"
