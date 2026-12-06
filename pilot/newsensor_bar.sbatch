#!/usr/bin/env bash
# MoGERNN with its released code as the bar for a sensor with zero history (Survey/experiments/newsensor-plan.md, Section 5c).
#   STEPS     a space list of metrla | run (default "run")
#   DATASET   one district for `run` (pems03 | pems06)
#   TARGETS   the target years for `run` (default "2020 2025")
#   GRAPHS    the graphs for `run` (default "dataset kernel")
#   SEEDS     the seeds (default "32 33 34"; `metrla` uses the first)
# The released tree is $NAS_ROOT/MoGERNN and the Python is $MOGERNN_VENV (default ~/mogernn-venv).  A finished run is skipped.
# The job ends with status 1 when a run fails; the later runs still start.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
PY="${MOGERNN_VENV:-$HOME/mogernn-venv}/bin/python"; export MOGERNN_UPSTREAM="$NAS_ROOT/MoGERNN"
unset PYTHONPATH
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$MOGERNN_UPSTREAM" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
t0=$(date +%s); failed=0
set -- ${SEEDS:-32 33 34}
for step in ${STEPS:-run}; do
  case "$step" in
    metrla) "$PY" -u pilot/newsensor_bar.py metrla --seed "$1" || { echo "failed: metrla"; failed=1; } ;;
    run)    for y in ${TARGETS:-2020 2025}; do for g in ${GRAPHS:-dataset kernel}; do for s in ${SEEDS:-32 33 34}; do
              echo "run $DATASET $y $g $s ($(( $(date +%s) - t0 )) s)"
              "$PY" -u pilot/newsensor_bar.py run --district "$DATASET" --year "$y" --graph "$g" --seed "$s" || { echo "failed: $DATASET $y $g $s"; failed=1; }
            done; done; done ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
echo "elapsed $(( $(date +%s) - t0 )) s"
echo "end $(date -Is)"
exit $failed
