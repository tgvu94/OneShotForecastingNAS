#!/usr/bin/env bash
# The runs of one hand design under the BasicTS pipeline at one dataset (Survey/experiments/streetcities-plan.md); the config is pilot/basicts_streetcities.py.
# A run that has its last checkpoint is skipped.  A killed run continues from its last checkpoint when the job is submitted again.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
MODEL=${MODEL:-STID}; NAME=${NAME:-full}; EPOCHS=${EPOCHS:-100}
cfg="$NAS_ROOT/BasicTS/baselines/$MODEL/street_cities.py"
cmp -s "$SLURM_SUBMIT_DIR/pilot/basicts_streetcities.py" "$cfg" || cp "$SLURM_SUBMIT_DIR/pilot/basicts_streetcities.py" "$cfg"
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
data=$(tr a-z A-Z <<<"$DATASET")
echo "start $(date -Is) host $(hostname) dataset $data model $MODEL basicts $(git rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for s in ${SEEDS:-0}; do
  dir=checkpoints/streetcities/$data/${MODEL}_${NAME}_s${s}
  if ls $dir/*/*_${EPOCHS}.pt >/dev/null 2>&1; then echo "skip $data $MODEL $NAME seed $s"; else
    export STREET_DATASET=$data STREET_NAME=$NAME STREET_SEED=$s STREET_EPOCHS=$EPOCHS
    mem=$(mktemp)
    ( while true; do nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits >> "$mem" 2>/dev/null; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$mem" 2>/dev/null; sleep 20; done ) & poll=$!
    t0=$(date +%s)
    python experiments/train.py -c baselines/$MODEL/street_cities.py -g 0 2>&1 | grep -E "Error|error|Traceback|Killed" | tail -5
    kill $poll 2>/dev/null
    echo "run $data $MODEL $NAME seed $s wall $(( $(date +%s) - t0 )) s peak_gpu_mib $(grep -E '^[0-9]+$' "$mem" | sort -n | tail -1)"
  fi
  python - "$dir" <<'PY'
import glob, json, re, sys
d = sys.argv[1]
tot = {"train": 0.0, "val": 0.0, "test": 0.0}; n = {"train": 0, "val": 0, "test": 0}
for f in sorted(glob.glob(d + "/*/training_log_*.log")):
    for line in open(f, errors="ignore"):
        m = re.search(r"Result <(train|val|test)>: \[(?:train|val|test)/time: ([0-9.]+) \(s\)", line)
        if m:
            tot[m.group(1)] += float(m.group(2)); n[m.group(1)] += 1
print("cost", d, json.dumps({k + "_seconds": round(v, 1) for k, v in tot.items()}), "passes", json.dumps(n))
for f in sorted(glob.glob(d + "/*/test_metrics.json")):
    print("best", f, open(f).read().replace("\n", " ")[:600])
PY
done
echo "end $(date -Is)"
