#!/usr/bin/env bash
# AutoCTS++ with its released code at DATASET (pemsbay, sztaxi, pemsd7m; Survey/experiments/autoctspp-plan.md, inputbudget-plan.md).  STEPS is a space list:
#   feature   the task embedding of the released script (TS2Vec, 20 epochs, 100 samples), timed; its encode step holds the
#             embedding of every sensor and step in memory (325 sensors: above 32 GB), so submit with MEM=96G
#   search    the released zero-shot search with the released comparator (SAMPLE_SCALE candidates, default 300000), timed;
#             writes results/autoctspp/<city>_p<P>/searched.npy
#             A run that does not end inside the job stops after an epoch with a checkpoint; the same command continues it.
#             PAUSE_AFTER=n stops after n new epochs and REPEAT=m calls the runner m times (a check of the resume).
#             STOP_EPOCH=n ends each run after n epochs of the EPOCHS schedule and keeps its checkpoint (a short label).
#             NULLS is a space list of pairs train:test (0 or nan; released 0:0): nan counts a target of 0 in the loss and the validation
#             metrics (train) or in the test metrics (test); a pair that is not 0:0 writes to its own output folder.
#             TRAIN_LAST=n trains on the last n windows of the train set; give it its own OUT_SUB.
#   train     pilot.autoctspp_run train on ARCHS (default: searched.npy) with SEEDS, EPOCHS, EVAL_BATCH, SHARD, LIMIT, OUT_SUB
# The upstream tree is $NAS_ROOT/AutoCTS_plusplus (pilot/autoctspp_setup.sh).  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/AutoCTS_plusplus"; P="${SEQ_LEN:-12}"; R="$REPO/results/autoctspp/${DATASET:-pemsbay}_p$P"
case "${DATASET:-pemsbay}" in          # the name of the dataset in the released tree, the loader of the task embedding, the split
  pemsbay) UPDS=PEMS-BAY/pems-bay; LOADER=h5;  RATIO="0.7 0.1 0.2" ;;
  sztaxi)  UPDS=sz_taxi/sz_speed;  LOADER=csv; RATIO="0.7 0.1 0.2" ;;
  pemsd7m) UPDS=PEMSD7M/PEMSD7M;   LOADER=PEMS; RATIO="0.6 0.2 0.2" ;;     # the PEMS loader of the release splits 6:2:2
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac
mkdir -p "$R"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD) steps ${STEPS:-train}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export PYTHONPATH="$UP:$REPO:$PYTHONPATH"
for step in ${STEPS:-train}; do
  t0=$(date +%s)
  case "$step" in
    feature) (cd "$UP/scripts" && python -u -m pilot.autoctspp_upstream ../exps/generate_task_feature.py --dataset "$UPDS" run --loader "$LOADER" --repr_dims 256 --seq_len "$P" --sample_num 100 --epochs 20 --ratio $RATIO 2>&1 | tee "$R/log_feature.txt" | grep -E "Training time|Finished|Error|Traceback" | tail -5)
             cp "$UP/task_feature/$UPDS/${P}_ts2vec_task_feature.npy" "$R/task_feature.npy" || { echo "step $step failed; the later steps do not run"; break; } ;;
    search)  (cd "$UP/scripts" && python -u -m pilot.autoctspp_upstream ../exps/random_search.py --dataset "$UPDS" --mode search --exp_id 0 --sample_scale "${SAMPLE_SCALE:-300000}" --seq_len "$P" 2>&1 | tee "$R/log_search.txt" | grep -E "pred time|^\[\[|Error|Traceback" | tail -5)
             cp "$UP/results/searched_archs/$UPDS/${P}_param_0.npy" "$R/searched.npy" || { echo "step $step failed; the later steps do not run"; break; } ;;
    train)   for rep in $(seq "${REPEAT:-1}"); do for nulls in ${NULLS:-0:0}; do for eb in ${EVAL_BATCH:-1}; do      # more than one value: one output folder per value (a timing of the evaluation)
               sub="${OUT_SUB:-train}"; [ "${EVAL_BATCH:-1}" != "$eb" ] && sub="${sub}_evalbatch$eb"
               [ "$nulls" != "0:0" ] && sub="${sub}_null_${nulls%:*}_${nulls#*:}"
               python -m pilot.autoctspp_run train --up "$UP" --dataset "${DATASET:-pemsbay}" --seq-len "$P" --archs "${ARCHS:-$R/searched.npy}" --seeds ${SEEDS:-0} --epochs "${EPOCHS:-100}" \
                 --eval-batch "$eb" --null-train "${nulls%:*}" --null-test "${nulls#*:}" ${SHARD:+--shard "$SHARD"} ${LIMIT:+--limit "$LIMIT"} ${PAUSE_AFTER:+--pause-after "$PAUSE_AFTER"} ${STOP_EPOCH:+--stop-epoch "$STOP_EPOCH"} ${TRAIN_LAST:+--train-last "$TRAIN_LAST"} --out "$R/$sub" 2>&1 | tee -a "$R/log_${sub}_$SLURM_JOB_ID.txt" | grep -E "^data|^done|^skip|^epoch|^paused|^stopped|^resume|Error|Traceback|error"
             done; done; done ;;
    *) echo "unknown step $step" ;;
  esac
  echo "step $step elapsed $(( $(date +%s) - t0 )) s"
done
echo "end $(date -Is)"
