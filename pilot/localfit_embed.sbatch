#!/usr/bin/env bash
# The fit of the sensor embedding table alone on frozen STID weights (Survey/experiments/localfit-plan.md, Section 7, the oracle).
#   1. STID under BasicTS on the full training part (pilot/basicts_stid_embedfit.py, copied to
#      $NAS_ROOT/BasicTS/baselines/STID/embed_fit.py), into checkpoints/STID_embedfit/<NAME>/full_s<seed>.
#   2. With these weights frozen, a new table on the first b days, into checkpoints/STID_embedfit/<NAME>/days<b>_s<seed>.
#   3. The error of each best checkpoint on the test part (pilot/localfit.py embed) into ROOT/<city>_h12/embed/.
# ROOT (results/localfit) comes from the environment.  DATASETS, DAYS, SEEDS and REGS (space lists; REGS of none, var, varlow, clu:
# the regulariser of the embedding space, default none) select the runs.  A run with its
# With REGS=shared the frozen weights are one STID of the cities SOURCES (default PEMS03 PEMS04 PEMS07; pilot/localfit_shared.py),
# and DATASETS names the new city of the fit.  A run with its
# last checkpoint is skipped, so a killed job is submitted again.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"
cp "$repo/pilot/basicts_stid_embedfit.py" "$NAS_ROOT/BasicTS/baselines/STID/embed_fit.py"
echo "start $(date -Is) host $(hostname) datasets ${DATASETS:-PEMS08} days ${DAYS:-1 3 7 14 28 35} seeds ${SEEDS:-0 1 2} regs ${REGS:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
for name in ${DATASETS:-PEMS08}; do
 for r in ${REGS:-none}; do
  if [ $r = none ]; then tag=""; else tag="_$r"; fi
  for s in ${SEEDS:-0 1 2}; do
    for b in 0 ${DAYS:-1 3 7 14 28 35}; do
      if [ $b = 0 ]; then dir=checkpoints/STID_embedfit/$name/full${tag}_s${s}; last=STID_100.pt; else dir=checkpoints/STID_embedfit/$name/days${b}${tag}_s${s}; last=STID_300.pt; fi
      if ls $dir/*/$last >/dev/null 2>&1; then echo "skip $name reg $r days $b seed $s"; continue; fi
      base=$(ls checkpoints/STID_embedfit/$name/full${tag}_s${s}/*/STID_best_val_MAE.pt 2>/dev/null | head -1)
      if [ $b != 0 ] && [ -z "$base" ]; then echo "FAILED $name reg $r days $b seed $s: no frozen weights"; continue; fi
      rm -rf "$dir"
      t0=$(date +%s)
      if [ $r = shared ] && [ $b = 0 ]; then
        python "$repo/pilot/localfit_shared.py" --sources ${SOURCES:-PEMS03 PEMS04 PEMS07} --seed $s --out $dir/run 2>&1 | tail -15
      else
      EMBED_DATASET=$name EMBED_DAYS=$b EMBED_SEED=$s EMBED_BASE=$base EMBED_REG=$r python experiments/train.py -c baselines/STID/embed_fit.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
      fi
      if ! ls $dir/*/$last >/dev/null 2>&1; then echo "FAILED $name reg $r days $b seed $s: no last checkpoint"; continue; fi
      echo "embedfit $name reg $r days $b seed $s elapsed $(( $(date +%s) - t0 )) s"
    done
  done
 done
done
python "$repo/pilot/localfit.py" embed --datasets ${DATASETS:-PEMS08} --days ${DAYS:-1 3 7 14 28 35} --seeds ${SEEDS:-0 1 2} --regs ${REGS:-none} --out "$repo/${ROOT:-results/localfit}" || echo "FAILED scores"
echo "end $(date -Is)"
