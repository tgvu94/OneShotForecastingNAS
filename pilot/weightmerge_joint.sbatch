#!/usr/bin/env bash
# One fit of CompactST on the few-shot data of the other cities of the pool together, read at each target with no fit
# there (Survey/experiments/mergepool-plan.md, the control of the merged model).
#   DATASETS  a space list of target cities of pilot.compactst_data
#   POOL      the cities of the pool (default: the eight flow cities); the sources of a target are the other cities of the pool
#   SEEDS     a space list (default "0")
# Output: <root of the target>/joint/.  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/CompactST"; W="$REPO/results/weightmerge"
C="${DATASETS:?DATASETS is not set}"; POOL="${POOL:-sd gba ca_d3 ca_d6 ca_d7 ca_d8 ca_d10 ca_d12}"; S="${SEEDS:-0}"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s); failed=0
for D in $C; do
  R="$W/${D}_in96_out48"; mkdir -p "$R"; src=()
  for P in $POOL; do [ "$P" = "$D" ] || src+=("$P"); done
  python -u -m pilot.weightmerge_joint --up "$UP" --city "$D" --sources "${src[@]}" --seeds $S --out "$R/joint" 2>&1 \
    | tee -a "$R/log_joint_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|^epoch|Error|Traceback|error"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: city $D"; failed=1; }
  echo "city $D done ($(( $(date +%s) - t0 )) s)"
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
