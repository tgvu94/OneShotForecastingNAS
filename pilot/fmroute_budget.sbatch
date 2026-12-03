#!/usr/bin/env bash
# STID on a budget of days of fmroute (Survey/experiments/fmroute-plan.md, Section 11), one city per job.
#   1. STID under BasicTS on the first b days of the record (pilot/basicts_stid_budget.py, copied to
#      $NAS_ROOT/BasicTS/baselines/STID/budget_days.py; BasicTS at commit 9a10e45, venv ~/basicts-venv), into
#      checkpoints/STID_budget/<NAME>/days<b>_s<seed>.  A run with its last checkpoint is skipped, so a killed job is submitted again.
#   2. Its forecasts of the test part and of the early-stop windows (pilot/basicts_forecast.py --budget-days) into ROOT/stid/.
# ROOT and DATASET come from the environment (pilot/submit.sh exports them).  DAYS and SEEDS (space lists) select the runs.
# A line "budget ..." gives the seconds of a training.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
cp "$repo/pilot/basicts_stid_budget.py" "$NAS_ROOT/BasicTS/baselines/STID/budget_days.py"
case "${DATASET:-metrla}" in metrla) name=METR-LA ;; pemsbay) name=PEMS-BAY ;; *) echo "unknown dataset $DATASET"; exit 1 ;; esac
echo "start $(date -Is) host $(hostname) dataset $name days ${DAYS:-1 3 7 14 30} seeds ${SEEDS:-0 1 2}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
for b in ${DAYS:-1 3 7 14 30}; do
  for s in ${SEEDS:-0 1 2}; do
    dir=checkpoints/STID_budget/$name/days${b}_s${s}
    if ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "skip budget $b seed $s"; continue; fi
    rm -rf "$dir"
    t0=$(date +%s)
    BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=$s python experiments/train.py -c baselines/STID/budget_days.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
    if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "FAILED budget $b seed $s: no last checkpoint"; continue; fi
    echo "budget $name days $b seed $s elapsed $(( $(date +%s) - t0 )) s"
  done
done
python "$repo/pilot/basicts_forecast.py" --datasets $name --budget-days ${DAYS:-1 3 7 14 30} --seeds ${SEEDS:-0 1 2} --out "$repo/results/fmroute" || echo "FAILED forecasts"
echo "end $(date -Is)"
