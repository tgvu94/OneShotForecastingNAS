#!/usr/bin/env bash
# The neural selector of fmroute on a budget of days (Survey/experiments/fmroute-plan.md, Section 11.9), one city per job.
#   1. K fold models of STID inside the budget (pilot/basicts_stid_budget.py with BUDGET_FOLD; BasicTS at commit 9a10e45, venv
#      ~/basicts-venv), into checkpoints/STID_budget/<NAME>/days<b>_fold<k>of<K>_s0.  A fold with its last checkpoint is skipped.
#   2. Their out-of-fold forecasts (pilot/basicts_forecast.py --budget-days ... --budget-folds K) into ROOT/stid/.
#   3. The trainings of the selector (pilot.fmroute_neural train --days b) into ROOT/neural_days<b>/<form>_s<seed>/.
# ROOT and DATASET come from the environment (pilot/submit.sh exports them).  DAYS, FOLDS, FORMS and SEEDS select the runs.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
cp "$repo/pilot/basicts_stid_budget.py" "$NAS_ROOT/BasicTS/baselines/STID/budget_days.py"
case "${DATASET:-metrla}" in metrla) name=METR-LA ;; pemsbay) name=PEMS-BAY ;; *) echo "unknown dataset $DATASET"; exit 1 ;; esac
K=${FOLDS:-5}
echo "start $(date -Is) host $(hostname) dataset $name days ${DAYS:-30 45} folds $K"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
(
  source "$HOME/basicts-venv/bin/activate"
  cd "$NAS_ROOT/BasicTS"
  for b in ${DAYS:-30 45}; do
    for k in $(seq 0 $((K - 1))); do
      dir=checkpoints/STID_budget/$name/days${b}_fold${k}of${K}_s0
      if ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "skip days $b fold $k"; continue; fi
      rm -rf "$dir"
      t0=$(date +%s)
      BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=0 BUDGET_FOLD=$k BUDGET_FOLDS=$K python experiments/train.py -c baselines/STID/budget_days.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
      if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "FAILED days $b fold $k: no last checkpoint"; exit 1; fi
      echo "fold $name days $b fold $k of $K elapsed $(( $(date +%s) - t0 )) s"
    done
  done
  python "$repo/pilot/basicts_forecast.py" --datasets $name --budget-days ${DAYS:-30 45} --budget-folds $K --out "$repo/results/fmroute"
) || exit 1
cd "$repo"
for b in ${DAYS:-30 45}; do
  for form in ${FORMS:-one one_pool step step_pool}; do
    for s in ${SEEDS:-0 1 2}; do
      python -m pilot.fmroute_neural train --dataset "$DATASET" --form $form --seed $s --days $b || echo "FAILED selector days $b $form seed $s"
    done
  done
done
echo "end $(date -Is)"
