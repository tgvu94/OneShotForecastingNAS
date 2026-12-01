#!/usr/bin/env bash
# A merge of the weights of CompactST fits of other cities, read at each city with no fit (Survey/experiments/weightmerge-plan.md).
#   DATASETS  a space list of cities of pilot.compactst_data (default: six small cities);  SEED (default 0)
# Step 1 fits the form C4 at each city and keeps its weights.  Step 2 reads the merged models at each city.  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/CompactST"; W="$REPO/results/weightmerge"
C="${DATASETS:-shenzhen chengdu sd ca_d3 ca_d6 ca_d10}"; S="${SEED:-0}"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s); failed=0
for D in $C; do
  R="$W/${D}_in96_out48"; mkdir -p "$R"
  python -u -m pilot.compactst_run --up "$UP" --city "$D" --forms C4 --seeds "$S" --save-weights --out "$R/fit" 2>&1 \
    | tee -a "$R/log_fit_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|Error|Traceback|error"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: fit at $D"; failed=1; }
done
echo "fits done ($(( $(date +%s) - t0 )) s)"
[ $failed -eq 0 ] || exit 1
for D in $C; do
  R="$W/${D}_in96_out48"
  python -u -m pilot.weightmerge_run --up "$UP" --target "$D" --cities $C --weights "$W" --seed "$S" --out "$R/merge" 2>&1 \
    | tee -a "$R/log_merge_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|^target|^no source|Error|Traceback|error"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: merge at $D"; failed=1; }
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
