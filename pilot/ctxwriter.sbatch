#!/usr/bin/env bash
# A learned writer of the borrowed context, trained through the frozen Chronos-2 (Survey/experiments/ctxwriter-plan.md, Section 10).
#   STEP     space list of check, train, run (pilot/ctxwriter.py); table needs no GPU and runs on the login node
#   PERIODS  space list of <district>:<year>
export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "ctxwriter job $SLURM_JOB_ID on $(hostname) start $(date -Is) commit $(git rev-parse --short HEAD) step ${STEP:?} periods ${PERIODS:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for p in $PERIODS; do
  for s in $STEP; do
    echo "run $s $p $(date -Is)"
    python -u -m pilot.ctxwriter "$s" --period "$p" || { echo "FAILED $s $p"; exit 1; }
  done
done
echo "ctxwriter job end $(date -Is)"
