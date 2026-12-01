#!/usr/bin/env bash
# TSNN with its released layers at cities of the BasicTS tree (Survey/experiments/tsnn-plan.md).
#   DATASET   a folder name of $NAS_ROOT/BasicTS/datasets (PEMS08, PEMS04, ...);  DATASETS  a space list that replaces it
#   PARTS     a space list of test | valid (default test);  LAYERS, GAMMA, BETA, TOL  the constants of the release by default
# The upstream tree is $NAS_ROOT/TSNN_release (pilot/tsnn_setup.sh).  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/TSNN_release"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s); failed=0
for D in ${DATASETS:-$DATASET}; do
  R="$REPO/results/tsnn/$(tr A-Z a-z <<<"$D" | tr -d -)_in12_out12"; mkdir -p "$R"
  for P in ${PARTS:-test}; do
    python -u -m pilot.tsnn_run --up "$UP" --basicts "$NAS_ROOT/BasicTS" --city "$D" --part "$P" --out "$R/fit" \
      ${LAYERS:+--layers "$LAYERS"} ${GAMMA:+--gamma "$GAMMA"} ${BETA:+--beta "$BETA"} ${TOL:+--tol "$TOL"} 2>&1 \
      | tee -a "$R/log_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|^city|^sensor|Error|Traceback|error"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: city $D part $P"; failed=1; }
  done
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
