#!/usr/bin/env bash
# Fits of CompactST at a city under a strict budget of days, from the released weights and from the merged model of the
# other cities of the pool (Survey/experiments/mergepool-plan.md).
#   DATASETS  a space list of target cities of pilot.compactst_data
#   POOL      the cities of the pool (default: the eight flow cities); the sources of a target are the other cities of the pool
#   BUDGETS   a space list of days of windows (default "1 2 4 8 12.71875"; the last one is the count of windows of the share 0.05)
#   SEEDS     a space list (default "0 1 2"); the merged start of seed s is the mean of the source fits of seed s
#   SUB       the folder of the fits under each root (default budget)
#   FROM      the step of the record where the budget starts (default 0)
#   STARTS    "released merged" (default), or a part of "released merged joint": the starts of the fit that run; joint is the
#             model of pilot/weightmerge_joint.sbatch, for the seeds that have one
#   FORM      C4 (default), or C8 for a read of each start with no fit
#   EXP       the experiment folder of the outputs under results/ (default weightmerge); the sources stay in results/weightmerge
#   EPOCH_PATH  with NEAR: epochs of a fit with no early stop; the near part is read at each of them (default: none, the fit of the release)
#   LR_SCALES   factors on the learning rate of the release, one fit for each (default "1")
#   NEAR      days of windows for a read after the budget (default: none); NEAR_AFTER is the budget whose record the near
#             part follows (default 4), so that every budget of one start has the same near part
# The source fits are <root>/fit/C4_pretrained_share0.05_seed<s>.pt (pilot/weightmerge.sbatch).  A finished run is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/CompactST"; W="$REPO/results/weightmerge"
C="${DATASETS:?DATASETS is not set}"; POOL="${POOL:-sd gba ca_d3 ca_d6 ca_d7 ca_d8 ca_d10 ca_d12}"
B="${BUDGETS:-1 2 4 8 12.71875}"; S="${SEEDS:-0 1 2}"; SUB="${SUB:-budget}"; FROM="${FROM:-0}"; ST="${STARTS:-released merged}"; FORM="${FORM:-C4}"; EXP="${EXP:-weightmerge}"
NEAROPT=(); [ -z "${NEAR:-}" ] || NEAROPT=(--near-days "$NEAR" --near-after-days "${NEAR_AFTER:-4}")
[ -z "${EPOCH_PATH:-}" ] || NEAROPT+=(--path-epochs $EPOCH_PATH)
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for P in $POOL; do for SD in $S; do
  [ -s "$W/${P}_in96_out48/fit/C4_pretrained_share0.05_seed$SD.pt" ] || { echo "failed: no fit of $P, seed $SD"; exit 1; }
done; done
t0=$(date +%s); failed=0
fit() {   # fit <days> [options of the start]
  local days=$1; shift
  python -u -m pilot.compactst_run --up "$UP" --city "$D" --forms "$FORM" --seeds $S --days "$days" --from-step "$FROM" "${NEAROPT[@]}" --out "$R/$SUB" "$@" 2>&1 \
    | tee -a "$R/log_${SUB}_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|Error|Traceback|error"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: city $D, days $days $*"; failed=1; }
}
for D in $C; do
  R="$REPO/results/$EXP/${D}_in96_out48"; mkdir -p "$R"; src=()
  for P in $POOL; do [ "$P" = "$D" ] || src+=("$W/${P}_in96_out48/fit/C4_pretrained_share0.05_seed{seed}.pt"); done
  for DAYS in $B; do for LS in ${LR_SCALES:-1}; do
    case " $ST " in *" released "*) fit "$DAYS" --lr-scale "$LS";; esac
    case " $ST " in *" merged "*) fit "$DAYS" --lr-scale "$LS" --start-mean "${src[@]}";; esac
    case " $ST " in *" joint "*) for SD in $S; do J="$W/${D}_in96_out48/joint/C4_joint_share0.05_seed$SD.pt"
      if [ -s "$J" ]; then fit "$DAYS" --lr-scale "$LS" --start-mean "$J" --start-tag joint --seeds "$SD"; else echo "no joint model of $D, seed $SD"; fi; done;; esac
  done; done
  echo "city $D done ($(( $(date +%s) - t0 )) s)"
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
