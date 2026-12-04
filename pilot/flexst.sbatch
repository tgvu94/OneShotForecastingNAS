#!/usr/bin/env bash
# FlexST with its released code (Survey/experiments/fmroute-plan.md, Section 11.12).  No weights are released, so the
# pre-training runs here.  The upstream tree is $NAS_ROOT/FlexST (pilot/flexst_setup.sh, pilot.flexst_data).
#   MODE      pretrain | finetune | few | eval (the modes of run.py; default pretrain)
#   TRAIN     a comma list of datasets for --dataset_use (default: the pre-training list of the paper without the two metro sets)
#   TEST      a comma list for --test_dataset_use (default PEMS04,PEMS08)
#   INPUT     the look-back and the horizon (default 12);  EPOCHS (default: that of run.py);  NUM_DAYS (default 7)
#   MODEL     default FlexST;  SEED (default 1234, that of run.py)
#   OUT_SUB   the folder under ROOT for the log and the result file (default $MODE)
#   KEEP=1    after a pre-training, copy the best weights to log/model_weights/<MODEL>/pretrain_<INPUT>/, where the modes
#             finetune and eval read them.  A timing run leaves KEEP unset.
# ROOT comes from the environment (pilot/submit.sh exports it).
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/FlexST"; R="$REPO/$ROOT/${OUT_SUB:-${MODE:-pretrain}}"; mkdir -p "$R"
MODE=${MODE:-pretrain}; MODEL=${MODEL:-FlexST}; INPUT=${INPUT:-12}
TRAIN=${TRAIN:-PEMS03,PEMS07,sd,NYC_TAXI_inflow2016,NYC_TAXI_outflow2016,TrafficHZ,TrafficJN,TrafficSH,PEMS_BAY,METR_LA,CD_DIDI}
TEST=${TEST:-PEMS04,PEMS08}
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD) mode $MODE model $MODEL input $INPUT train $TRAIN test $TEST epochs ${EPOCHS:-default} days ${NUM_DAYS:-7} seed ${SEED:-1234}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
deactivate 2>/dev/null; source "$HOME/basicts-venv/bin/activate"
cd "$UP"; t0=$(date +%s); log="$R/log_$SLURM_JOB_ID.txt"
PYTHONPATH="$UP/deps" python -u -m run --model "$MODEL" --dataset_use "$TRAIN" --test_dataset_use "$TEST" --input_window "$INPUT" \
  --mode "$MODE" --submode none --batch_size 64 --num_days "${NUM_DAYS:-7}" ${EPOCHS:+--epochs "$EPOCHS"} ${SEED:+--seed "$SEED"} 2>&1 \
  | tee "$log" | grep --line-buffered -E "^epoch:|Val Epoch|Best Epoch|^Dataset |testset of|Total trainable|Load saved|stops|Error|Traceback|error|NaN" \
  | while IFS= read -r line; do echo "[$(( $(date +%s) - t0 )) s] $line"; done
status=${PIPESTATUS[0]}
dir=$(ls -dt "$UP"/log/model_weights/"$MODEL"/*/* 2>/dev/null | head -1)
[ -n "$dir" ] && [ -s "$dir/result" ] && cp "$dir/result" "$R/result_$SLURM_JOB_ID.txt" && echo "run folder $dir"
if [ "$status" -eq 0 ] && [ "$MODE" = pretrain ] && [ "${KEEP:-0}" = 1 ] && [ -s "$dir/${MODEL}_best.pth" ]; then
  mkdir -p "$UP/log/model_weights/$MODEL/pretrain_$INPUT"; cp "$dir/${MODEL}_best.pth" "$UP/log/model_weights/$MODEL/pretrain_$INPUT/"
  sha1sum "$UP/log/model_weights/$MODEL/pretrain_$INPUT/${MODEL}_best.pth"
fi
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit "$status"
