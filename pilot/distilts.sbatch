#!/usr/bin/env bash
# The reproduction of DistilTS at ETTh1 with its released code (Survey/experiments/fmteacher-plan.md, step D2): the DLinear
# student with the TimeMoE-50M teacher, as scripts/TimeMoeDistill/DLinear.sh runs it (kd_alpha 0.5, the default), and the
# same student on the labels alone (kd_alpha 0, which builds no teacher).  ROOT comes from the environment (pilot/submit.sh).
# SETTINGS is a space list of seq_len:pred_len:d_model (default: the two of the released script); ALPHAS and SEEDS are space
# lists.  Output: $ROOT/<run>.log and one line per run in $ROOT/runs.txt.  A run with a line in runs.txt is skipped.
export NAS_VENV="${DISTILTS_VENV:-$HOME/distilts-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
repo="$SLURM_SUBMIT_DIR"; out="$repo/${ROOT:?}"; mkdir -p "$out"
cd "$NAS_ROOT/DistilTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "start $(date -Is) host $(hostname) DistilTS $(git rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for st in ${SETTINGS:-512:96:512 1024:192:1024}; do
  IFS=: read -r seq pred dm <<< "$st"
  for alpha in ${ALPHAS:-0.5 0}; do
    for s in ${SEEDS:-2025 0 1 2 3}; do
      run="ETTh1_${seq}_${pred}_DLinear_TimeMoe_a${alpha}_s${s}"
      if grep -q "^$run " "$out/runs.txt" 2>/dev/null; then echo "skip $run"; continue; fi
      t0=$(date +%s)
      DISTILTS_SEED=$s python -u "$repo/pilot/distilts_run.py" --task_name Exp_DistilTS --is_training 1 --pretrained_path ../TimeMoE-50M \
        --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id "$run" --model DLinear --data ETTh1 --features M \
        --seq_len "$seq" --label_len 0 --pred_len "$pred" --d_model "$dm" --d_ff 1024 --e_layers 1 --d_layers 1 --factor 3 \
        --enc_in 7 --dec_in 7 --c_out 7 --des Exp --vt_loss 0 --TSFModel TimeMoe --kd_alpha "$alpha" --itr 1 \
        --checkpoints "$out/checkpoints/" ${LIMIT_EPOCHS:+--train_epochs $LIMIT_EPOCHS} > "$out/$run.log" 2>&1
      res=$(grep -E "^mse:" "$out/$run.log" | tail -1)
      ep=$(grep -c "^Epoch: .* cost time" "$out/$run.log")
      if [ -z "$res" ]; then echo "FAILED $run: $(tail -2 "$out/$run.log" | tr '\n' ' ')"; continue; fi
      echo "$run epochs $ep seconds $(( $(date +%s) - t0 )) $res" | tee -a "$out/runs.txt"
      rm -rf "$out/checkpoints"
    done
  done
done
echo "end $(date -Is)"
