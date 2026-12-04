#!/usr/bin/env bash
# Rules that select or weight the fitted models of other cities from the first days of each target, by inference only
# (Survey/experiments/mergepool-plan.md): pilot.weightmerge_rule for each target and seed.
#   DATASETS  a space list of target cities of pilot.compactst_data
#   POOL      the cities of the pool, both kinds (default: the eight flow cities and the two speed cities)
#   SEEDS     a space list (default "0 1 2");  BUDGETS a space list of days (default "1 2")
# Output: <root of the target>/rule/rule_seed<s>.json.  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/CompactST"; W="$REPO/results/weightmerge"
C="${DATASETS:?DATASETS is not set}"; POOL="${POOL:-sd gba ca_d3 ca_d6 ca_d7 ca_d8 ca_d10 ca_d12 shenzhen chengdu}"
S="${SEEDS:-0 1 2}"; B="${BUDGETS:-1 2}"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s); failed=0
for D in $C; do
  R="$W/${D}_in96_out48"; mkdir -p "$R"
  for SD in $S; do
    python -u -m pilot.weightmerge_rule --up "$UP" --target "$D" --cities $POOL --weights "$W" --seed "$SD" --days $B --out "$R/rule" 2>&1 \
      | tee -a "$R/log_rule_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|^target|Error|Traceback|error"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: city $D, seed $SD"; failed=1; }
  done
  echo "city $D done ($(( $(date +%s) - t0 )) s)"
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
