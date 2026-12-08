#!/usr/bin/env bash
# fmresid for one city (Survey/experiments/fmresid-plan.md): STID on the first k days on top of zero-shot Chronos-2.
# ROOT / DATASET come from the environment (pilot/submit.sh exports them).
#   1. Chronos-2, zero-shot, joint setting, on every window of the first CHRONOS_DAYS days (default 45) and of the published test
#      part (pilot.fmresid rows, pilot.fmroute chronos --rows-file; the chronos venv and the weights under HF_HOME).  Output:
#      $ROOT/chronos/forecast_{budget,test}.npy.  A finished part is skipped; an unfinished one continues from its part files.
#   2. STID under BasicTS (pilot/basicts_stid_resid.py, copied to $NAS_ROOT/BasicTS/baselines/STID/resid_days.py; BasicTS at
#      commit 9a10e45, venv ~/basicts-venv), per arm, budget and seed, into checkpoints/STID_resid/<NAME>/<arm>_days<k>_s<seed>.
#      A run with its last checkpoint is skipped, so a killed job is submitted again.
#   3. python -m pilot.fmresid forecast: the masked MAE of each run on the common test windows, as $ROOT/forecasts/*.json.
# ARMS (default: resid add stock), DAYS (default: 7 14 30 45), SEEDS (default: 0 1 2) are space lists; EPOCHS (default 100);
# STEPS (default: chronos train forecast).  A line "train ..." gives the seconds of a training.
repo="$SLURM_SUBMIT_DIR"
ROOT="${ROOT:?}"; DATASET="${DATASET:?}"
case "$DATASET" in metrla) name=METR-LA ;; pemsbay) name=PEMS-BAY ;; *) echo "unknown dataset $DATASET"; exit 1 ;; esac
steps="${STEPS:-chronos train forecast}"
echo "fmresid job $SLURM_JOB_ID on $(hostname) root $ROOT ($name) steps $steps arms ${ARMS:-resid add stock} days ${DAYS:-7 14 30 45} seeds ${SEEDS:-0 1 2} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ " $steps " == *" chronos "* ]]; then
  (
    export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
    source "$repo/pilot/env.sh"
    export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
    cd "$repo"
    out="$ROOT/chronos"
    [ -s "$out/rows.json" ] || python -m pilot.fmresid rows --dataset "$DATASET" --days "${CHRONOS_DAYS:-45}" --out "$out"
    for part in budget test; do
      if [ -s "$out/forecast_$part.npy" ]; then echo "chronos $part: done"; continue; fi
      t0=$(date +%s)
      python -m pilot.fmroute chronos --dataset "$DATASET" --split "$part" --rows-file "$out/rows_$part.npy" --setting joint --out "$out" 2>&1 \
        | grep -v -i "warn" | awk 'NR % 20 == 1 || /^\{/ || /Error|Traceback/'
      echo "chronos $part elapsed $(( $(date +%s) - t0 )) s"
    done
  )
fi

source "$repo/pilot/env.sh"
resid_dir="$(cd "$repo" && cd "$ROOT/chronos" && pwd)"
if [[ " $steps " == *" train "* ]]; then
  for part in budget test; do [ -s "$resid_dir/forecast_$part.npy" ] || { echo "FAILED: $resid_dir/forecast_$part.npy missing"; exit 1; }; done
  cp "$repo/pilot/basicts_stid_resid.py" "$NAS_ROOT/BasicTS/baselines/STID/resid_days.py"
  (
    source "$HOME/basicts-venv/bin/activate"
    cd "$NAS_ROOT/BasicTS"
    echo "basicts $(git rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
    for b in ${DAYS:-7 14 30 45}; do
      for arm in ${ARMS:-resid add stock}; do
        for s in ${SEEDS:-0 1 2}; do
          dir=checkpoints/STID_resid/$name/${arm}_days${b}_s${s}
          if ls $dir/*/STID_${EPOCHS:-100}.pt >/dev/null 2>&1; then echo "skip $arm days $b seed $s"; continue; fi
          rm -rf "$dir"
          t0=$(date +%s)
          RESID_DATASET=$name RESID_DAYS=$b RESID_SEED=$s RESID_ARM=$arm RESID_DIR=$resid_dir RESID_EPOCHS=${EPOCHS:-100} \
            python experiments/train.py -c baselines/STID/resid_days.py -g 0 2>&1 | grep -E "Error|error|Traceback" | tail -5
          if ! ls $dir/*/STID_${EPOCHS:-100}.pt >/dev/null 2>&1; then echo "FAILED $arm days $b seed $s: no last checkpoint"; continue; fi
          echo "train $name $arm days $b seed $s elapsed $(( $(date +%s) - t0 )) s"
        done
      done
    done
  )
fi

if [[ " $steps " == *" forecast "* ]]; then
  (
    source "$HOME/basicts-venv/bin/activate"
    cd "$repo"
    python -m pilot.fmresid forecast --dataset "$DATASET" --root "$ROOT" --arms ${ARMS:-resid add stock} --days ${DAYS:-7 14 30 45} \
      --seeds ${SEEDS:-0 1 2} --basicts "$NAS_ROOT/BasicTS" ${KEEP:+--keep} || echo "FAILED forecasts"
  )
fi
echo "fmresid job end $(date -Is)"
