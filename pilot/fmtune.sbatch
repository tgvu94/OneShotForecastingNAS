#!/usr/bin/env bash
# Chronos-2 fine-tuned on other cities (Survey/experiments/fmtune-plan.md).  A finished part is skipped.
# STEP=check: seconds per step, the stored zero-shot error, the length of the context.
# STEP=zero: zero-shot with longer contexts on the test part, STID in the two weeks before the test part.
# STEP=choice: the fits that choose a setting; ARM, PAIRS (a space list of "city,city") and RATES.
# STEP=final: the final fits and the test part; ARM, TARGETS and SEEDS.
export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0
STEP=${STEP:?check, zero, choice or final}
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step $STEP arm ${ARM:-} pairs ${PAIRS:-} rates ${RATES:-} targets ${TARGETS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
run() { python -m pilot.fmtune "$@" 2> >(tr '\r' '\n' | grep -v -i -E "warn|Loading weights" >&2) || echo "FAILED $*"; }
case "$STEP" in
  check)
    run timing
    run context ;;
  zero)
    run zero
    ( source "$HOME/basicts-venv/bin/activate"; run before ) ;;
  choice)
    for pair in ${PAIRS:?}; do for lr in ${RATES:?}; do
      run fit --arm "${ARM:?}" --out ${pair/,/ } --lr "$lr"
    done; done ;;
  final)
    for target in ${TARGETS:?}; do for seed in ${SEEDS:-0 1 2}; do
      run final --arm "${ARM:?}" --target "$target" --seed "$seed"
    done; done ;;
esac
echo "end $(date -Is)"
