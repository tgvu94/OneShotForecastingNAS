#!/usr/bin/env bash
# One small model for many cities (Survey/experiments/crossdistill-plan.md).  A finished part is skipped, so a stopped job is submitted again.
# STEP is a space list of: check, bars, label (the choice and the final fits on labels, then line H), teacher, distill.
export NAS_VENV="${CHRONOS3_VENV:-$HOME/chronos3-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step ${STEP:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
run() { echo "run $* $(date -Is)"; python -m pilot.crossdistill "$@" 2> >(tr '\r' '\n' | grep -v -i -E "warn|Loading weights" >&2) || { echo "FAILED $*"; exit 1; }; }
for s in $STEP; do
  case "$s" in
    check|bars|teacher) run "$s" ;;
    label|distill) run choice --family "$s"; run final --family "$s" ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
echo "end $(date -Is)"
