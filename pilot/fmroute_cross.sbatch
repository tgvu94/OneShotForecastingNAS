#!/usr/bin/env bash
# A selector between Chronos-2 and STID that is learned on other cities (Survey/experiments/fmroute-plan.md, Section 13).
# STEP=source: STID on budgets and its forecasts after the budget, and Chronos-2 on the training part, at each city of DATASETS.
#   A run of STID that exists is skipped, so the four scored cities give forecasts only.
# STEP=choice: the fits that choose the selector on the source cities, one seed per job (SEED).
# STEP=final: the choice and the gate, the final fits, the test part and the table.  A finished part is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
STEP=${STEP:?source, choice or final}; SEEDS=${SEEDS:-0 1 2}
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step $STEP datasets ${DATASETS:-} seed ${SEED:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ "$STEP" = choice ]; then
  python -m pilot.fmroute_cross train --seed "${SEED:?}" || echo "FAILED choice"
  echo "end $(date -Is)"; exit 0
fi
if [ "$STEP" = final ]; then
  python -m pilot.fmroute_cross choose && python -m pilot.fmroute_cross final && python -m pilot.fmroute_cross city &&
    python -m pilot.fmroute_cross table --out results/fmroute/compare/CROSS_CITY.md || echo "FAILED final"
  echo "end $(date -Is)"; exit 0
fi
dst="$NAS_ROOT/BasicTS/baselines/STID/budget_days.py"
cp "$repo/pilot/basicts_stid_budget.py" "$dst.$SLURM_JOB_ID" && mv "$dst.$SLURM_JOB_ID" "$dst"
run() {  # dir label env...
  local dir=$1 label=$2; shift 2
  if ls $dir/*/STID_100.pt >/dev/null 2>&1; then return 0; fi
  rm -rf "$dir"; local t0=$(date +%s)
  env "$@" python experiments/train.py -c baselines/STID/budget_days.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
  if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "FAILED $label: no last checkpoint"; return 1; fi
  echo "stid $label elapsed $(( $(date +%s) - t0 )) s"
}
frozen() {  # dataset
  local out="results/fmroute/${1}_in288_out12/chronos_forward"
  [ -s "$out/forecast_forward.npy" ] && return 0
  deactivate 2>/dev/null; source "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/activate"
  export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
  local t0=$(date +%s)
  python -m pilot.fmroute_cross rows --dataset "$1"
  python -m pilot.fmroute chronos --dataset "$1" --split forward --rows-file "$out/rows_forward.npy" --setting joint --out "$out" 2>&1 | grep -v -i "warn" | awk 'NR % 100 == 1 || /^\{/' | cut -c1-400
  [ -s "$out/forecast_forward.npy" ] && echo "chronos $1 elapsed $(( $(date +%s) - t0 )) s" || echo "FAILED chronos $1"
}
for ds in ${DATASETS:?}; do
  case "$ds" in
    pems03|pems07) ( frozen "$ds" ) & frozen_pid=$!
      ( deactivate 2>/dev/null; source "$HOME/basicts-venv/bin/activate"; cd "$NAS_ROOT/BasicTS"; name=$(tr a-z A-Z <<<"$ds")
        for b in ${DAYS:-7 14 21 28}; do for L in 12 288; do
          tag=""; [ "$L" = 12 ] || tag="in${L}_"
          for s in $SEEDS; do
            run checkpoints/STID_budget/$name/${tag}days${b}_s$s "$name in$L days $b seed $s" BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=$s BUDGET_INPUT=$L &
          done; wait
        done; done )
      wait $frozen_pid ;;
    pems04|pems08) ( frozen "$ds" ) ;;
  esac
  ( deactivate 2>/dev/null; source "$HOME/basicts-venv/bin/activate"; python -m pilot.fmroute_cross forward --dataset "$ds" ) || echo "FAILED forward $ds"
done
echo "end $(date -Is)"
