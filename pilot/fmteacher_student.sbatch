#!/usr/bin/env bash
# STID under the BasicTS pipeline with soft targets of a teacher (Survey/experiments/fmteacher-plan.md, Part B).
# The config is pilot/basicts_stid_soft.py, copied to $NAS_ROOT/BasicTS/baselines/STID/soft_targets.py (BasicTS at commit
# 9a10e45, venv ~/basicts-venv).  One run = one training and one pass that writes the forecasts of the best checkpoint to
# checkpoints/STID_soft/<NAME>/<arm>_s<seed>/*/test_results/.  A run with forecasts is skipped, so a killed job is
# submitted again.  ROOT and DATASET come from the environment (pilot/submit.sh exports them); ROOT/teacher holds the soft
# targets.  ARMS is a space list of name:weight (default: labels:0 chronos2_w025:0.25 chronos2_w050:0.5 chronos2_w100:1);
# SEEDS is a space list (default 0 1 2).  A line "run ..." gives the seconds of the training and of the forecast pass.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
cp "$SLURM_SUBMIT_DIR/pilot/basicts_stid_soft.py" "$NAS_ROOT/BasicTS/baselines/STID/soft_targets.py"
soft="$(cd "$SLURM_SUBMIT_DIR" && cd "${ROOT:?}/teacher" && pwd)"
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
case "${DATASET:-metrla}" in metrla) name=METR-LA ;; pemsbay) name=PEMS-BAY ;; *) name="$DATASET" ;; esac
echo "start $(date -Is) host $(hostname) dataset $name soft $soft basicts $(git rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for arm in ${ARMS:-labels:0 chronos2_w025:0.25 chronos2_w050:0.5 chronos2_w100:1}; do
  run=${arm%%:*}; weight=${arm##*:}
  for s in ${SEEDS:-0 1 2}; do
    dir=checkpoints/STID_soft/$name/${run}_s${s}
    if ls $dir/*/test_results/predictions.npy >/dev/null 2>&1; then echo "skip $name $run seed $s"; continue; fi
    export SOFT_DATASET=$name SOFT_NAME=$run SOFT_WEIGHT=$weight SOFT_SEED=$s SOFT_DIR=$soft
    t0=$(date +%s)
    python experiments/train.py -c baselines/STID/soft_targets.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
    ck=$(ls $dir/*/STID_best_val_MAE.pt 2>/dev/null | head -1)
    if [ -z "$ck" ]; then echo "FAILED $name $run seed $s: no checkpoint"; continue; fi
    python -c "
import os, sys
sys.path.append(os.getcwd())
import basicts
basicts.launch_evaluation(cfg='baselines/STID/soft_targets.py', ckpt_path='$ck', device_type='gpu', gpus='0')" 2>&1 \
      | grep -E "Result <test>|Error|Traceback" | sed "s/.*INFO - //"
    echo "run $name $run weight $weight seed $s elapsed $(( $(date +%s) - t0 )) s"
  done
done
echo "end $(date -Is)"
