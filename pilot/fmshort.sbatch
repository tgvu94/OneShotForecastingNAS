#!/usr/bin/env bash
# A new city with less than one week of data (Survey/experiments/fmshort-plan.md).  A finished part is skipped.
# STEP=check: the sizes of Chronos-3 and the budgets on source windows, seconds per step, the choice of the base model.
# STEP=zero: no training on the test part (PARTS is a space list of chronos-2, chronos-3-small and old).
# STEP=choice: the fits that choose a setting; ARM, PAIRS (a space list of "city,city") and RATES (own only).
# STEP=final: the final fits and the test part; ARM, TARGETS and SEEDS.
export NAS_VENV="${CHRONOS3_VENV:-$HOME/chronos3-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0
STEP=${STEP:?check, zero, choice or final}
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step $STEP parts ${PARTS:-} arm ${ARM:-} pairs ${PAIRS:-} rates ${RATES:-} targets ${TARGETS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
run() { python -m pilot.fmshort "$@" 2> >(tr '\r' '\n' | grep -v -i -E "warn|Loading weights" >&2) || echo "FAILED $*"; }
case "$STEP" in
  check)
    run check
    run base ;;
  zero)
    for part in ${PARTS:-chronos-2 chronos-3-small old}; do
      if [ "$part" = old ]; then run old; else run zero --model "$part"; fi
    done ;;
  choice)
    for pair in ${PAIRS:?}; do for lr in ${RATES:-0}; do
      run fit --arm "${ARM:?}" --out ${pair/,/ } --lr "$lr"
    done; done ;;
  final)
    for target in ${TARGETS:?}; do for seed in ${SEEDS:-0 1 2}; do
      run final --arm "${ARM:?}" --target "$target" --seed "$seed"
    done; done ;;
esac
echo "end $(date -Is)"
