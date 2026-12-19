#!/usr/bin/env bash
# A frozen foundation model in place of the yearly re-fit (Survey/experiments/fmyearly-plan.md).  A finished part is skipped.
# STEP=check: checks C, B and T.  STEP=refit: the runs of the release in LABELS, one after the other.
# STEP=zero: chronos-3-small at DISTRICTS.  STEP=table: the table and the lines.
export NAS_VENV="${CHRONOS3_VENV:-$HOME/chronos3-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
STEP=${STEP:?check, refit, zero or table}
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step $STEP labels ${LABELS:-} districts ${DISTRICTS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
run() { python -m pilot.fmyearly "$@" 2> >(tr '\r' '\n' | grep -v -i -E "warn|Loading weights" >&2) || echo "FAILED $*"; }
case "$STEP" in
  check) run check ;;
  refit) for label in ${LABELS:?}; do run refit --label "$label"; done ;;
  zero)  for d in ${DISTRICTS:-pems05 pems06}; do run zero --district "$d"; done ;;
  table) run table ;;
esac
echo "end $(date -Is)"
