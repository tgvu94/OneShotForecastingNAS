#!/usr/bin/env bash
# One run of the release of the city-traffic benchmark with its paper preset (Survey/experiments/citytraffic-plan.md).
# Tree: $NAS_ROOT/urban-traffic-benchmark (commit d57ce29) and the venv ~/citytraffic-venv (pilot/citytraffic_setup.sh).
# ARM S is SVR-GNN; ARM R is the same preset with --model_class ResNet (no neighbour aggregation).  TARGET is m_speed, m_volume,
# l_speed or l_volume.  SEED (default 1), BUDGET (hours of the wall-clock budget of the release, default 12), CKPT (steps between
# two saves of the state, default 1000).  The run folder is $ROOT/${ARM}_s$SEED, or $ROOT/${ARM}_${TAG}_s$SEED with TAG.
# INIT is the best.pt of a run at another city: pilot/citytransfer_warm.py starts the run from its weights except the node
# embeddings (Survey/experiments/citytransfer-plan.md); with MAP=1 the node embeddings come from pilot/citytransfer_map.py; MAP=shuffle permutes their rows over the segments; MAP=zero starts them at zero (Survey/experiments/embedstart-plan.md).
# VAL sets --validation_interval_seconds (the preset has 3600).
# --nirvana with LOCAL=1 makes the release save its state to the run folder and load it at the next start, so a run of 12 hours
# continues in a second job; the time between the last save and the end of a job is lost and is not charged to the budget.
# Every line of the release is printed with the epoch seconds before it.  The end line gives the peak GPU memory from nvidia-smi.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
deactivate 2>/dev/null || true
source "${CITYTRAFFIC_VENV:-$HOME/citytraffic-venv}/bin/activate"
export DGLBACKEND=pytorch LOCAL=1
out="$SLURM_SUBMIT_DIR/$ROOT/${ARM:?ARM is required}${TAG:+_$TAG}_s${SEED:-1}"; mkdir -p "$out"
if find "$out" -name result.json | grep -q .; then echo "done already: $(find "$out" -name result.json)"; exit 0; fi
model=(); [ "$ARM" = R ] && model=(--model_class ResNet)
run=(python -u run_single_experiment.py)
if [ -n "$INIT" ]; then INIT=$(cd "$SLURM_SUBMIT_DIR" && realpath -e "$INIT") || exit 1; run=(python -u "$SLURM_SUBMIT_DIR/pilot/citytransfer_warm.py" "$INIT" --); fi
cd "$NAS_ROOT/urban-traffic-benchmark"
echo "start $(date -Is) host $(hostname) release $(git rev-parse --short HEAD) arm $ARM target ${TARGET:?TARGET is required} budget ${BUDGET:-12} ckpt ${CKPT:-1000} init ${INIT:-none} map ${MAP:-0} val ${VAL:-preset} out $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
mem=$(mktemp); ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$mem" 2>/dev/null; sleep 30; done ) & poll=$!
"${run[@]}" --name run --config configs/paper.json --preset SVR-GNN --dataset "city_traffic_$TARGET" \
  --device cuda:0 --num_runs 1 --seed "${SEED:-1}" --save_dir "$out" --nirvana --checkpoint_steps_interval "${CKPT:-1000}" \
  --time_budget_hours "${BUDGET:-12}" ${VAL:+--validation_interval_seconds "$VAL"} "${model[@]}" 2>&1 | while IFS= read -r l; do printf '%s %s\n' "$(date +%s)" "$l"; done
rc=${PIPESTATUS[0]}
kill $poll 2>/dev/null
echo "end $(date -Is) rc $rc peak_gpu_mib $(cut -d, -f1 "$mem" | sort -n | tail -1) mean_gpu_use $(awk -F, '{s+=$2;n++} END{if(n) printf "%.0f", s/n}' "$mem")"
find "$out" -name result.json -exec cat {} \;
