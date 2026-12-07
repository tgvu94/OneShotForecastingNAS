#!/usr/bin/env bash
# fmroute at a flow city (Survey/experiments/fmroute-plan.md, Section 11.15), one city per job.
#   1. STID under BasicTS (commit 9a10e45, venv ~/basicts-venv): on the full training part (pilot/basicts_stid_embedfit.py with
#      EMBED_DAYS=0, seeds SEEDS), on each budget of DAYS (pilot/basicts_stid_budget.py, seeds SEEDS), and FOLDS fold models
#      inside each budget of FOLD_DAYS (seed 0).  A run with its last checkpoint is skipped.
#   2. Their forecasts (pilot/fmroute_flow.py stid) into ROOT/stid/.
#   3. Chronos-2, zero-shot, joint setting, on every third window of the largest budget (pilot.fmroute chronos --rows-file; the
#      chronos venv and the weights under HF_HOME, as pilot/fmroute_chronos.sbatch has them) into ROOT/chronos_budget/.
#   4. The trainings of the selector (pilot.fmroute_flow train) into ROOT/neural_days<b>/<form>_s<seed>/.
# ROOT (results/fmroute/<city>_in12_out12) and DATASET (pems04 | pems08) come from the environment.
# TABLE (a space list of cities): the job writes results/fmroute/compare/FLOW_BUDGET.md and runs nothing else.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
case "${DATASET:?}" in pems04) name=PEMS04 ;; pems08) name=PEMS08 ;; *) echo "unknown dataset $DATASET"; exit 1 ;; esac
DAYS=${DAYS:-1 3 7 14 21 28}; FOLD_DAYS=${FOLD_DAYS:-14 21 28}; SEEDS=${SEEDS:-0 1 2}; K=${FOLDS:-5}
if [ -n "${TABLE:-}" ]; then   # TABLE="pems04 pems08": the table of these cities only (pilot.fmroute_flow table), no training
  echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) table $TABLE"
  python -m pilot.fmroute_flow table --datasets $TABLE --out results/fmroute/compare/FLOW_BUDGET.md; status=$?
  echo "end $(date -Is)"; exit $status
fi
cp "$repo/pilot/basicts_stid_budget.py" "$NAS_ROOT/BasicTS/baselines/STID/budget_days.py"
cp "$repo/pilot/basicts_stid_embedfit.py" "$NAS_ROOT/BasicTS/baselines/STID/embed_fit.py"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) dataset $name days $DAYS fold days $FOLD_DAYS seeds $SEEDS folds $K"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
(
  deactivate 2>/dev/null; source "$HOME/basicts-venv/bin/activate"
  cd "$NAS_ROOT/BasicTS"
  run() {  # dir label env...
    local dir=$1 label=$2; shift 2
    if ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "skip $label"; return 0; fi
    rm -rf "$dir"; local t0=$(date +%s)
    env "$@" python experiments/train.py -c "$CFG" -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
    if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "FAILED $label: no last checkpoint"; return 1; fi
    echo "stid $name $label elapsed $(( $(date +%s) - t0 )) s"
  }
  for s in $SEEDS; do CFG=baselines/STID/embed_fit.py run checkpoints/STID_embedfit/$name/full_s$s "full seed $s" EMBED_DATASET=$name EMBED_DAYS=0 EMBED_SEED=$s EMBED_REG=none || exit 1; done
  for b in $DAYS; do for s in $SEEDS; do
    CFG=baselines/STID/budget_days.py run checkpoints/STID_budget/$name/days${b}_s$s "days $b seed $s" BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=$s || exit 1
  done; done
  for b in $FOLD_DAYS; do for k in $(seq 0 $((K - 1))); do
    CFG=baselines/STID/budget_days.py run checkpoints/STID_budget/$name/days${b}_fold${k}of${K}_s0 "days $b fold $k" BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=0 BUDGET_FOLD=$k BUDGET_FOLDS=$K || exit 1
  done; done
  python "$repo/pilot/fmroute_flow.py" stid --dataset "$DATASET" --days $DAYS --fold-days $FOLD_DAYS --folds $K --seeds $SEEDS --out "$repo/results/fmroute" | cut -c1-400
) || exit 1
cd "$repo"
out="$ROOT/chronos_budget"
if [ ! -s "$out/forecast_budget.npy" ]; then
(
  deactivate 2>/dev/null; source "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/activate"
  export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
  max=$(echo $DAYS | tr ' ' '\n' | sort -n | tail -1)
  [ -s "$out/rows_budget.npy" ] || python -m pilot.fmroute_flow rows --dataset "$DATASET" --max-days "$max" --out "$out"
  t0=$(date +%s)
  python -m pilot.fmroute chronos --dataset "$DATASET" --split budget --rows-file "$out/rows_budget.npy" --setting joint --out "$out" 2>&1 | grep -v -i "warn" | awk 'NR % 40 == 1 || /^\{/' | cut -c1-600
  echo "chronos $name budget windows elapsed $(( $(date +%s) - t0 )) s"
) || exit 1
fi
[ -s "$out/forecast_budget.npy" ] || { echo "FAILED: no forecast of Chronos-2 on the budget windows"; exit 1; }
for b in $FOLD_DAYS; do for form in ${FORMS:-one one_pool step step_pool}; do for s in $SEEDS; do
  python -m pilot.fmroute_flow train --dataset "$DATASET" --days $b --form $form --seed $s || echo "FAILED selector days $b $form seed $s"
done; done; done
echo "end $(date -Is)"
