#!/usr/bin/env bash
# The neural selector of fmroute (Survey/experiments/fmroute-plan.md, Section 10.11), one city per job.
#   1. K fold models of STID under BasicTS (pilot/basicts_stid_fold.py, copied to $NAS_ROOT/BasicTS/baselines/STID/fold_out.py;
#      BasicTS at commit 9a10e45, venv ~/basicts-venv), into checkpoints/STID_fold/<NAME>/fold<k>of<K>_s0.  A fold with its
#      last checkpoint is skipped, so a killed job is submitted again.
#   2. The out-of-fold forecasts of the training part (pilot/basicts_forecast.py --folds) into ROOT/stid/.
#   3. The trainings of the selector (pilot.fmroute_neural train) into ROOT/neural/<form>_s<seed>/; a run with log.json is skipped.
# ROOT and DATASET come from the environment (pilot/submit.sh exports them).  FOLDS (default 5), FORMS and SEEDS (space lists)
# select the runs.  A line "fold ..." or "run ..." gives the seconds of a training.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
cp "$repo/pilot/basicts_stid_fold.py" "$NAS_ROOT/BasicTS/baselines/STID/fold_out.py"
case "${DATASET:-metrla}" in metrla) name=METR-LA ;; pemsbay) name=PEMS-BAY ;; *) echo "unknown dataset $DATASET"; exit 1 ;; esac
K=${FOLDS:-5}
echo "start $(date -Is) host $(hostname) dataset $name folds $K"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
(
  source "$HOME/basicts-venv/bin/activate"
  cd "$NAS_ROOT/BasicTS"
  for k in $(seq 0 $((K - 1))); do
    dir=checkpoints/STID_fold/$name/fold${k}of${K}_s0
    if ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "skip fold $k"; continue; fi
    rm -rf "$dir"
    t0=$(date +%s)
    FOLD_DATASET=$name FOLD_K=$K FOLD_INDEX=$k FOLD_SEED=0 python experiments/train.py -c baselines/STID/fold_out.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
    if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "FAILED fold $k: no last checkpoint"; exit 1; fi
    echo "fold $name $k of $K elapsed $(( $(date +%s) - t0 )) s"
  done
  python "$repo/pilot/basicts_forecast.py" --datasets $name --folds $K --out "$repo/results/fmroute"
) || exit 1
cd "$repo"
for form in ${FORMS:-one one_pool step step_pool}; do
  for s in ${SEEDS:-0 1 2}; do
    python -m pilot.fmroute_neural train --dataset "$DATASET" --form $form --seed $s || echo "FAILED selector $form seed $s"
  done
done
echo "end $(date -Is)"
