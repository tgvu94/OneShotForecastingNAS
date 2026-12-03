#!/usr/bin/env bash
# Fits of CompactST at a city under a strict budget of days, from the released weights and from the merged model of the
# other cities of the pool (Survey/experiments/mergepool-plan.md).
#   DATASETS  a space list of target cities of pilot.compactst_data
#   POOL      the cities of the pool (default: the eight flow cities); the sources of a target are the other cities of the pool
#   BUDGETS   a space list of days of windows (default "1 2 4 8 12.71875"; the last one is the count of windows of the share 0.05)
#   SEEDS     a space list (default "0 1 2"); the merged start of seed s is the mean of the source fits of seed s
#   SUB       the folder of the fits under each root (default budget)
#   FROM      the step of the record where the budget starts (default 0)
#   STARTS    "released merged" (default) or one of the two: the starts of the fit that run
# The source fits are <root>/fit/C4_pretrained_share0.05_seed<s>.pt (pilot/weightmerge.sbatch).  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/CompactST"; W="$REPO/results/weightmerge"
C="${DATASETS:?DATASETS is not set}"; POOL="${POOL:-sd gba ca_d3 ca_d6 ca_d7 ca_d8 ca_d10 ca_d12}"
B="${BUDGETS:-1 2 4 8 12.71875}"; S="${SEEDS:-0 1 2}"; SUB="${SUB:-budget}"; FROM="${FROM:-0}"; ST="${STARTS:-released merged}"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for P in $POOL; do for SD in $S; do
  [ -s "$W/${P}_in96_out48/fit/C4_pretrained_share0.05_seed$SD.pt" ] || { echo "failed: no fit of $P, seed $SD"; exit 1; }
done; done
t0=$(date +%s); failed=0
fit() {   # fit <days> [options of the start]
  local days=$1; shift
  python -u -m pilot.compactst_run --up "$UP" --city "$D" --forms C4 --seeds $S --days "$days" --from-step "$FROM" --out "$R/$SUB" "$@" 2>&1 \
    | tee -a "$R/log_${SUB}_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|Error|Traceback|error"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: city $D, days $days $*"; failed=1; }
}
for D in $C; do
  R="$W/${D}_in96_out48"; mkdir -p "$R"; src=()
  for P in $POOL; do [ "$P" = "$D" ] || src+=("$W/${P}_in96_out48/fit/C4_pretrained_share0.05_seed{seed}.pt"); done
  for DAYS in $B; do
    case " $ST " in *" released "*) fit "$DAYS";; esac
    case " $ST " in *" merged "*) fit "$DAYS" --start-mean "${src[@]}";; esac
  done
  echo "city $D done ($(( $(date +%s) - t0 )) s)"
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
