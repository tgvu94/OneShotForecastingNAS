#!/usr/bin/env bash
# STID under the stock BasicTS pipeline with a longer input (Survey/experiments/inputlength-plan.md, step I2).
# The config is pilot/basicts_stid_inputlen.py, copied to $NAS_ROOT/BasicTS/baselines/STID/input_length.py (BasicTS at commit
# 9a10e45, venv ~/basicts-venv).  DATASETS (default "PEMS04 PEMS08"), LENGTHS (default "288 864 2016") and SEEDS (default
# "0 1 2 3 4") are space lists.  One run = one training of 100 epochs and one score of the best checkpoint on the test targets
# of the 12-step setting (pilot/inputlength.py), written to $ROOT/<dataset>_out12/in<length>/s<seed>.json with the seconds of
# the run.  A run that has its json is skipped; a killed run continues from its last checkpoint when the job is submitted again.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$SLURM_SUBMIT_DIR"
cp "$REPO/pilot/basicts_stid_inputlen.py" "$NAS_ROOT/BasicTS/baselines/STID/input_length.py"
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
OUT="$REPO/${ROOT:-results/inputlength}"
echo "start $(date -Is) host $(hostname) basicts $(git rev-parse --short HEAD) torch $(python -c "import torch;print(torch.__version__)")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for name in ${DATASETS:-PEMS04 PEMS08}; do
  for L in ${LENGTHS:-288 864 2016}; do
    for s in ${SEEDS:-0 1 2 3 4}; do
      json="$OUT/$(tr A-Z a-z <<<"$name")_out12/in$L/s$s.json"
      if [ -s "$json" ] && grep -q seconds_to_best "$json"; then echo "skip $name in$L seed $s"; continue; fi
      dir=checkpoints/STID_inputlen/$name/in${L}_s${s}
      mem=$(mktemp); ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$mem" 2>/dev/null; sleep 20; done ) & poll=$!
      t0=$(date +%s)
      if ! ls $dir/*/STID_100.pt >/dev/null 2>&1; then
        LEN_DATASET=$name LEN_INPUT=$L LEN_SEED=$s python experiments/train.py -c baselines/STID/input_length.py -g 0 2>&1 \
          | grep -E "Error|error|Traceback|Killed" | tail -5
      fi
      kill $poll 2>/dev/null
      ck=$(ls $dir/*/STID_best_val_MAE.pt 2>/dev/null | head -1)
      if [ -z "$ck" ]; then echo "FAILED $name in$L seed $s: no checkpoint"; continue; fi
      python "$REPO/pilot/inputlength.py" score --dataset $name --input-len $L --seed $s --ckpt "$ck" --out "$json" 2>&1 | grep -E "^score|Error|Traceback" | cut -c1-400
      python "$REPO/pilot/inputlength.py" cost --ckpt "$ck" --out "$json" 2>&1 | tail -1
      echo "run $name in$L seed $s wall $(( $(date +%s) - t0 )) s peak_gpu_mib $(sort -n "$mem" | tail -1)"
    done
  done
done
echo "end $(date -Is)"
