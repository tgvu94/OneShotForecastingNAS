#!/usr/bin/env bash
# seriesgroup for one city: frozen Chronos-2 on the test windows, one arm after the other.  An arm is a partition of the sensors
# into groups that the model reads together (pilot/seriesgroup.py).  No training.
# ROOT / DATASET come from the environment (pilot/submit.sh exports them).  ARMS is a space list of arm names (default: every arm
# of $ROOT/data/groups.npz but joint, which needs the memory of a whole card at a large city).  STRIDE is the step between test
# windows (default 8).  TIMING=n runs n windows per arm and stores the cost only, with no error.
# The run uses the chronos venv and the weights under HF_HOME, as pilot/fmroute_chronos.sbatch.
# Output: $ROOT/arms/<arm>/{cells.npz,arm.json}, or $ROOT/timing/<arm>/timing.json.  Resumable: a finished arm is skipped and an
# unfinished one continues from its partial file.
export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"     # submit.sh submits from the repo root
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
ROOT="${ROOT:?}"; DATASET="${DATASET:?}"
echo "seriesgroup job $SLURM_JOB_ID on $(hostname) root $ROOT ($DATASET) start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
default_arms="$(python - <<EOF
from pilot.seriesgroup import arm_names
print(" ".join(a for a in arm_names() if a != "joint"))
EOF
)"
for arm in ${ARMS:-$default_arms}; do
  python -m pilot.seriesgroup run --dataset "$DATASET" --root "$ROOT" --arm "$arm" --stride "${STRIDE:-8}" ${TIMING:+--timing "$TIMING"} 2>&1 | grep -v -i "warn"
done
echo "seriesgroup job end $(date -Is)"
