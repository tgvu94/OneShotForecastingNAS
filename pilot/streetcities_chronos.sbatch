#!/usr/bin/env bash
# Zero-shot Chronos-2 on the test windows of a dataset of streetcities (pilot/streetcities_chronos.py), in the venv of the model.
# CONTEXTS is a space list of context lengths in steps (default: one and two weeks at 15 minutes); a context with its score is skipped.
export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
data=$(tr a-z A-Z <<<"$DATASET")
echo "start $(date -Is) host $(hostname) dataset $data root $ROOT commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for c in ${CONTEXTS:-672 1344}; do
  out="$ROOT/frozen/chronos2_ctx$c"
  if [ -s "$out/score.json" ]; then echo "context $c: done"; continue; fi
  python -u -m pilot.streetcities_chronos --dataset "$data" --context-steps "$c" --stride "${STRIDE:-4}" --out "$out" ${LIMIT:+--limit-windows $LIMIT} 2>&1 | grep -v -i "warn"
done
echo "end $(date -Is)"
