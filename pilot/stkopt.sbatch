#!/usr/bin/env bash
# Survey/experiments/stkopt-plan.md on one GPU unit.  STEP selects the work:
#   search   the STKOpt search (pilot.stkopt_search run): CITY, ARM (scratch | warm ...), BRACKETS, SECONDS_CAP, PRIOR (space list of
#            eval folders), SEED; it stops cleanly after STOP_AFTER seconds (default 7.3 h) and the next job continues
#   final    final trainings: RUNS, ";" between runs, each "<what> <seed> <fit_part> [epochs]"; <what> is uctb (the default knowledge
#            of UCTB, step R1), best:<arm> (the best configuration of a search) or a path to a json file with one configuration;
#            EVAL_ARGS adds options of pilot.stkopt_eval (--batch, --workday); TAG adds a suffix to the output names and writes
#            the loss of each epoch to <output>.curve.json
#   export   the arrays of the 60-minute split for STID: $ROOT/data/split.npz
#   stid     STID with the clock (pilot.stkopt_stid) in the venv of the repo, not in the container: SEEDS (space list)
#   stidgrid every configuration of the windows with STID (plan Section 8, arm B): PART, PARTS, SEED -> $ROOT/stidgrid/grid/
#   stidfinal STID with one configuration: CFG (json {lc, ld, lw}), LABEL, SEEDS -> $ROOT/stidgrid/final/<LABEL>_seed<k>.json
#   search reads TRANSFER (warm | meta; meta is control A of plan Section 8)
# Output: $ROOT/search/<arm>/..., $ROOT/final/<label>_seed<k>_<fit_part>.json, $ROOT/stid/seed<k>.json.  A finished file is skipped.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
echo "start $(date -Is) host $(hostname) step $STEP city $CITY root $ROOT commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s)
module load apptainer
SIF=${STKOPT_SIF:-$HOME/scratch/stkopt/sif/tf1.sif}
box() { apptainer exec --nv --cleanenv -B /project,/scratch,/home${SLURM_TMPDIR:+,$SLURM_TMPDIR} "$SIF" env \
          PYTHONPATH="$NAS_REPO:$NAS_ROOT/stkopt-deps" STKOPT_UCTB="$NAS_ROOT/UCTB" STKOPT_DATA="$NAS_DATA_ROOT/UCTB" \
          SLURM_TMPDIR="${SLURM_TMPDIR:-}" SLURM_JOB_ID="${SLURM_JOB_ID:-}" ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} TF_CPP_MIN_LOG_LEVEL=2 "$@"; }
mkdir -p "$ROOT"
case "$STEP" in
  search)
    box python -u -m pilot.stkopt_search run --root "$ROOT" --city "$CITY" --arm "${ARM:-scratch}" --seed "${SEED:-0}" \
        --stop-after "${STOP_AFTER:-26300}" ${BRACKETS:+--brackets "$BRACKETS"} ${SECONDS_CAP:+--seconds-cap "$SECONDS_CAP"} \
        ${PRIOR:+--prior $PRIOR} ${TRANSFER:+--transfer "$TRANSFER"} || exit 1
    box python -m pilot.stkopt_search best --root "$ROOT" --arm "${ARM:-scratch}" || true ;;
  final)
    IFS=';' read -ra runs <<< "$RUNS"
    for run in "${runs[@]}"; do
      read -r what seed part epochs <<< "$run"
      case "$what" in
        uctb) label=uctb; args=(uctb) ;;
        best:*) label="best_${what#best:}"; cfg=$(box python -m pilot.stkopt_search best --root "$ROOT" --arm "${what#best:}" | python3 -c "import json,sys;print(json.dumps(json.load(sys.stdin)['best']))"); args=(one --cfg "$cfg") ;;
        *) label=$(basename "$what" .json); args=(one --cfg "$(cat "$what")") ;;
      esac
      label="$label${TAG:+_$TAG}"
      out="$ROOT/final/${label}_seed${seed}_${part}.json"
      [ -s "$out" ] && { echo "done: $out"; continue; }
      mkdir -p "$ROOT/final"
      echo "run $label seed $seed $part ${epochs:-3000} ($(( $(date +%s) - t0 )) s)"
      box python -u -m pilot.stkopt_eval "${args[@]}" --city "$CITY" --seed "$seed" --fit-part "$part" --epochs "${epochs:-3000}" --out "$out" \
        ${EVAL_ARGS:-} ${TAG:+--curve "${out%.json}.curve.json"} \
        > "$ROOT/final/${label}_seed${seed}_${part}.log" 2>&1 || { tail -30 "$ROOT/final/${label}_seed${seed}_${part}.log"; echo "failed: $run"; exit 1; }
      tail -1 "$ROOT/final/${label}_seed${seed}_${part}.log"
    done ;;
  export)
    mkdir -p "$ROOT/data"
    box python -u -m pilot.stkopt_eval export --city "$CITY" --out "$ROOT/data/split.npz" || exit 1 ;;
  stid)
    for seed in ${SEEDS:-0 1 2}; do
      out="$ROOT/stid/seed$seed.json"
      [ -s "$out" ] && { echo "done: $out"; continue; }
      python -u -m pilot.stkopt_stid --npz "$ROOT/data/split.npz" --seed "$seed" --out "$out" || exit 1
    done ;;
  stidgrid)
    python -u -m pilot.stkopt_stid --npz "$ROOT/data/split.npz" --grid "$ROOT/stidgrid/grid" --part "${PART:-0}" --parts "${PARTS:-1}" \
        --seed "${SEED:-0}" || exit 1 ;;
  stidfinal)
    for seed in ${SEEDS:-0 1 2}; do
      out="$ROOT/stidgrid/final/${LABEL}_seed$seed.json"
      [ -s "$out" ] && { echo "done: $out"; continue; }
      python -u -m pilot.stkopt_stid --npz "$ROOT/data/split.npz" --cfg "$CFG" --seed "$seed" --out "$out" || exit 1
    done ;;
  *) echo "unknown STEP $STEP"; exit 1 ;;
esac
echo "elapsed $(( $(date +%s) - t0 )) s"
echo "end $(date -Is)"
