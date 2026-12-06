#!/usr/bin/env bash
# fmprior for one city (Survey/experiments/fmprior-plan.md): zero-shot Chronos-2 with a profile of the first k days, one form
# after the other.  No training.  ROOT / DATASET come from the environment (pilot/submit.sh exports them).
# RUNS is a space list of form:days (days 0 for plain and clock), SPLITS a space list of val and test, TIMING=n runs n windows
# per run and stores the cost only (timing_<split>.json).  The run uses the chronos venv and the weights under HF_HOME, as
# pilot/fmroute_chronos.sbatch.  Output: $ROOT/forms/<form>[_days<k>]/forecast_<split>.{npy,json}.  Resumable: a finished run is
# skipped and an unfinished one continues from its part files.
export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"     # submit.sh submits from the repo root
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
ROOT="${ROOT:?}"; DATASET="${DATASET:?}"
echo "fmprior job $SLURM_JOB_ID on $(hostname) root $ROOT ($DATASET) runs ${RUNS:?} splits ${SPLITS:-val test} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for run in $RUNS; do
  for split in ${SPLITS:-val test}; do
    t0=$(date +%s)
    python -m pilot.fmprior forecast --dataset "$DATASET" --split "$split" --form "${run%%:*}" --days "${run##*:}" --out "$ROOT/forms" \
      ${TIMING:+--limit-windows "$TIMING"} 2>&1 | grep -v -i "warn" | awk 'NR % 20 == 1 || /^\{/ || /Error|Traceback/'
    echo "run $run $split elapsed $(( $(date +%s) - t0 )) s"
  done
done
echo "fmprior job end $(date -Is)"
