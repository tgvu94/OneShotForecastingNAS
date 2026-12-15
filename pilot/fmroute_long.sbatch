#!/usr/bin/env bash
# STID with 288 input steps on the full training part and on budgets of days, one city per job (Survey/experiments/fmroute-plan.md, Section 12).
# STEP=bar (default): these trainings and their forecasts.  STEP=selector: the fold models with the input length of LONG_INPUT.json and the selector.
# DATASET: pems04 | pems08 | metrla | pemsbay.  DAYS and SEEDS are space lists.  A finished run is skipped, so a killed job is submitted again.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
case "${DATASET:?}" in
  pems04) name=PEMS04; days="7 14 21 28"; full="288" ;;
  pems08) name=PEMS08; days="7 14 21 28"; full="288" ;;
  metrla) name=METR-LA; days="7 14 30 45"; full="12 288" ;;
  pemsbay) name=PEMS-BAY; days="7 14 30 45"; full="12 288" ;;
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac
STEP=${STEP:-bar}; [ "$STEP" = selector ] && days=${days#* * }
DAYS=${DAYS:-$days}; SEEDS=${SEEDS:-0 1 2}
# A rename is atomic: a job that starts beside this one never reads a half-written config.
for pair in basicts_stid_budget.py:budget_days.py basicts_stid_inputlen.py:input_length.py; do
  dst="$NAS_ROOT/BasicTS/baselines/STID/${pair#*:}"
  cp "$repo/pilot/${pair%%:*}" "$dst.$SLURM_JOB_ID" && mv "$dst.$SLURM_JOB_ID" "$dst"
done
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) step $STEP dataset $name days $DAYS full $full seeds $SEEDS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
deactivate 2>/dev/null; source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
run() {  # dir label config env...
  local dir=$1 label=$2 cfg=$3; shift 3
  if ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "skip $label"; return 0; fi
  rm -rf "$dir"; local t0=$(date +%s)
  env "$@" python experiments/train.py -c "$cfg" -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
  if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "FAILED $label: no last checkpoint"; return 1; fi
  echo "stid $name $label elapsed $(( $(date +%s) - t0 )) s"
}
if [ "$STEP" = selector ]; then
  for b in $DAYS; do
    L=$(cd "$repo" && python -m pilot.fmroute_long length --dataset "$DATASET" --days $b) || exit 1
    tag=""; [ "$L" = 12 ] || tag="in${L}_"
    for k in 0 1 2 3 4; do
      for s in $SEEDS; do
        run checkpoints/STID_budget/$name/${tag}days${b}_fold${k}of5target_s$s "in$L days $b fold $k seed $s" baselines/STID/budget_days.py \
          BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=$s BUDGET_INPUT=$L BUDGET_FOLD=$k BUDGET_FOLDS=5 BUDGET_FOLD_RULE=target &
      done; wait
    done
  done
  cd "$repo"
  python -m pilot.fmroute_long folds --dataset "$DATASET" --days $DAYS --seeds $SEEDS && python -m pilot.fmroute_long select --dataset "$DATASET" --days $DAYS || echo "FAILED selector"
  echo "end $(date -Is)"; exit 0
fi
for b in $DAYS; do
  for s in $SEEDS; do
    run checkpoints/STID_budget/$name/in288_days${b}_s$s "in288 days $b seed $s" baselines/STID/budget_days.py \
      BUDGET_DATASET=$name BUDGET_DAYS=$b BUDGET_SEED=$s BUDGET_INPUT=288 &
  done; wait
done
for L in $full; do
  for s in $SEEDS; do
    run checkpoints/STID_inputlen/$name/in${L}_s$s "in$L full seed $s" baselines/STID/input_length.py LEN_DATASET=$name LEN_INPUT=$L LEN_SEED=$s &
  done; wait
done
cd "$repo"
python -m pilot.fmroute_long forecast --dataset "$DATASET" --days $DAYS --seeds $SEEDS || echo "FAILED forecasts"
echo "end $(date -Is)"
