#!/usr/bin/env bash
# The teacher pass of fmteacher for one city (Survey/experiments/fmteacher-plan.md, step D3): Chronos-2, zero-shot, joint
# setting, on the training and the validation windows of the published split (pilot.fmteacher_soft rows).  No training.
# ROOT / DATASET come from the environment (pilot/submit.sh exports them); STRIDE is the step between training windows.
# The run uses the chronos venv and the weights under HF_HOME, as pilot/fmroute_chronos.sbatch does.
# Output: $ROOT/teacher/{rows,forecast,quantiles,soft,index}_<part>.npy, chronos_<part>.json, rows.json.  Resumable: a
# finished part is skipped, and an unfinished one continues from its part files.
export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"     # submit.sh submits from the repo root
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
ROOT="${ROOT:?}"; DATASET="${DATASET:?}"; out="$ROOT/teacher"
echo "teacher job $SLURM_JOB_ID on $(hostname) root $ROOT ($DATASET) stride ${STRIDE:-3} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
[ -s "$out/rows.json" ] || python -m pilot.fmteacher_soft rows --dataset "$DATASET" --stride "${STRIDE:-3}" --out "$out"
for part in val train; do
  if [ -s "$out/forecast_$part.npy" ]; then echo "$part: done"; continue; fi
  python -m pilot.fmroute chronos --dataset "$DATASET" --split "$part" --rows-file "$out/rows_$part.npy" --setting joint --out "$out" 2>&1 \
    | grep -v -i "warn" | awk 'NR % 20 == 1 || /^\{/'
done
python -m pilot.fmteacher_soft join --out "$out"
echo "teacher job end $(date -Is)"
