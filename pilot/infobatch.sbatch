#!/usr/bin/env bash
# InfoBatch [qin2024infobatch]: its CIFAR-100 example as released, and its sampler at LargeST SD with GWNET of LargeST
# (Survey/experiments/infobatch-plan.md).
#   DATASET    cifar100 | sd
#   RUNS       a list of runs, separated by ";".  One run is "<setup> <arm> <ratio> <seed> [epochs]":
#                sd:        setup L | F; arm full | infobatch | random_rescale | random; ratio is unused for the arm full
#                cifar100:  setup is "-"; arm full | infobatch; seed is the number of the run (the example has no seed)
#              e.g. RUNS="L full 0 0;F infobatch 0.5 0"      RUNS="- full 0 0;- infobatch 0.5 0"
#   CIFAR_EPOCHS, MAX_BATCHES   bounded checks only
# Output: results/infobatch/sd_h12/train/... and results/infobatch/cifar100/<arm>/run<k>/.  A finished run is skipped.
# The job ends with status 1 when a run fails; the later runs do not start.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
echo "start $(date -Is) host $(hostname) dataset $DATASET commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s)
IFS=';' read -ra runs <<< "$RUNS"
for run in "${runs[@]}"; do
  read -r setup arm ratio seed epochs <<< "$run"
  echo "run $DATASET $setup $arm $ratio $seed ${epochs:-} ($(( $(date +%s) - t0 )) s)"
  if [ "$DATASET" = cifar100 ]; then
    out="results/infobatch/cifar100/$arm/run$seed"
    [ -s "$out/metrics.json" ] && { echo "done: $out"; continue; }
    work="${SLURM_TMPDIR:-/tmp}/cifar_${arm}_$seed"; mkdir -p "$work"; ln -sfn "$NAS_DATA_ROOT/cifar100" "$work/cifar100"
    if [ "$arm" = infobatch ]; then flags=(--delta 0.875 --ratio "$ratio" --use_info_batch); else flags=(--delta 0.0); fi
    ( cd "$work" && PYTHONPATH="$SLURM_SUBMIT_DIR:$NAS_ROOT/InfoBatch:$NAS_ROOT/InfoBatch/examples" python -u -m pilot.infobatch_run release -- \
        --model r50 --optimizer lars --max-lr 5.2 --batch-size 256 ${CIFAR_EPOCHS:+--num_epoch "$CIFAR_EPOCHS"} "${flags[@]}" ) \
        > "$NAS_ROOT/logs/infobatch_cifar_${arm}_${seed}_${SLURM_JOB_ID}.txt" 2>&1 || { tail -20 "$NAS_ROOT/logs/infobatch_cifar_${arm}_${seed}_${SLURM_JOB_ID}.txt"; echo "failed: $run"; exit 1; }
    grep -c "Test Acc" "$NAS_ROOT/logs/infobatch_cifar_${arm}_${seed}_${SLURM_JOB_ID}.txt"
    [ -n "${CIFAR_EPOCHS:-}" ] || python -m pilot.infobatch_run cifar --log "$NAS_ROOT/logs/infobatch_cifar_${arm}_${seed}_${SLURM_JOB_ID}.txt" --arm "$arm" --run "$seed" || exit 1
    tail -3 "$NAS_ROOT/logs/infobatch_cifar_${arm}_${seed}_${SLURM_JOB_ID}.txt"
  else
    python -u -m pilot.infobatch_run city --setup "$setup" --arm "$arm" --ratio "$ratio" --seed "$seed" ${epochs:+--epochs "$epochs"} \
      ${MAX_BATCHES:+--max-batches "$MAX_BATCHES" --scratch "${SLURM_TMPDIR:-/tmp}"} || { echo "failed: $run"; exit 1; }
  fi
done
echo "elapsed $(( $(date +%s) - t0 )) s"
echo "end $(date -Is)"
