#!/usr/bin/env bash
# A frozen foundation model in place of the yearly re-fit (Survey/experiments/fmyearly-plan.md).  A finished part is skipped.
# STEP is a space list.  check: checks C, B and T.  refit: the runs of the release in LABELS, one after the other.
# zero: chronos-3-small at DISTRICTS.  table: the table and the lines.  Section 10 of the plan: stidcheck (K1 and the seconds
# per epoch); stid (STID re-fit each year at DISTRICTS, LENGTHS and SEEDS, one stream after the other); longtable.
# HISTORY=1 (Section 11): stid also trains on all windows of the earlier years, and longtable gives the table of Section 11.
export NAS_VENV="${CHRONOS3_VENV:-$HOME/chronos3-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
STEP=${STEP:?a space list of check, refit, zero, table, stidcheck, stid and longtable}
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step $STEP labels ${LABELS:-} districts ${DISTRICTS:-} lengths ${LENGTHS:-} seeds ${SEEDS:-} history ${HISTORY:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
run() { python -m "$@" 2> >(tr '\r' '\n' | grep -v -i -E "warn|Loading weights" >&2) || echo "FAILED $*"; }
for step in $STEP; do
  case "$step" in
    check) run pilot.fmyearly check ;;
    refit) for label in ${LABELS:?}; do run pilot.fmyearly refit --label "$label"; done ;;
    zero)  for d in ${DISTRICTS:-pems05 pems06}; do run pilot.fmyearly zero --district "$d"; done ;;
    table) run pilot.fmyearly table ;;
    stidcheck) run pilot.fmyearly_stid check ;;
    stid)  for d in ${DISTRICTS:-pems05 pems06}; do for length in ${LENGTHS:-12 288 2016}; do for seed in ${SEEDS:-47 48 49}; do
             run pilot.fmyearly_stid stream --district "$d" --length "$length" --seed "$seed" ${HISTORY:+--history}; done; done; done ;;
    longtable) run pilot.fmyearly_stid table ${HISTORY:+--history} ;;
    *) echo "unknown step $step" ;;
  esac
done
echo "end $(date -Is)"
