#!/usr/bin/env bash
# The downstream training of STD-MAE under BasicTS with the released pre-trained encoders
# (Survey/experiments/inputlength-plan.md, Section 10).  The config is pilot/basicts_stdmae.py, copied to
# $NAS_ROOT/BasicTS/baselines/STDMAE/long_history.py (BasicTS at commit 9a10e45, venv ~/basicts-venv with timm and
# positional_encodings; encoders in $NAS_ROOT/STD-MAE/mask_save).  DATASETS (default "PEMS08"), ARMS (default "stdmae") and SEEDS
# (default "0") are space lists.  One run = one training of STD_EPOCHS epochs (default 300) and one score of the best
# checkpoint on the test targets of the 12-step setting (pilot/inputlength.py), written to
# $ROOT/<dataset>_out12/<arm>/s<seed>.json with the seconds of the run.  A run that has its json is skipped; a killed run
# continues from its last checkpoint when the job is submitted again.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$SLURM_SUBMIT_DIR"
cp "$REPO/pilot/basicts_stdmae.py" "$NAS_ROOT/BasicTS/baselines/STDMAE/long_history.py"
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
OUT="$REPO/${ROOT:-results/inputlength}"
E=${STD_EPOCHS:-300}
echo "start $(date -Is) host $(hostname) basicts $(git rev-parse --short HEAD) torch $(python -c "import torch;print(torch.__version__)")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for name in ${DATASETS:-PEMS08}; do
  for arm in ${ARMS:-stdmae}; do
    for s in ${SEEDS:-0}; do
      json="$OUT/$(tr A-Z a-z <<<"$name")_out12/$arm/s$s.json"
      if [ -s "$json" ] && grep -q seconds_to_best "$json"; then echo "skip $name $arm seed $s"; continue; fi
      dir=checkpoints/STDMAE_longhistory/$name/${arm}_s${s}
      t0=$(date +%s)
      if ! ls $dir/*/STDMAE_$(printf %03d $E).pt >/dev/null 2>&1; then
        STD_DATASET=$name STD_ARM=$arm STD_SEED=$s STD_EPOCHS=$E python experiments/train.py -c baselines/STDMAE/long_history.py -g 0 2>&1 \
          | grep -E "Error|error|Traceback|Killed" | tail -5
      fi
      ck=$(ls $dir/*/STDMAE_best_val_MAE.pt 2>/dev/null | head -1)
      if [ -z "$ck" ]; then echo "FAILED $name $arm seed $s: no checkpoint"; continue; fi
      if ! ls $dir/*/STDMAE_$(printf %03d $E).pt >/dev/null 2>&1; then echo "FAILED $name $arm seed $s: the training did not end"; continue; fi
      python "$REPO/pilot/inputlength.py" score --model $arm --dataset $name --seed $s --batch 8 --ckpt "$ck" --out "$json" 2>&1 | grep -E "^score|Error|Traceback" | cut -c1-400
      python "$REPO/pilot/inputlength.py" cost --ckpt "$ck" --out "$json" 2>&1 | tail -1
      echo "run $name $arm seed $s wall $(( $(date +%s) - t0 )) s"
    done
  done
done
echo "end $(date -Is)"
