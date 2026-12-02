#!/usr/bin/env bash
# One full training of STID under the stock BasicTS pipeline at a LargeST network, with its cost
# (Survey/experiments/sensorsample-plan.md, step C1).  The config is pilot/basicts_stid_large.py, copied to
# $NAS_ROOT/BasicTS/baselines/STID/large_network.py (BasicTS at commit 9a10e45, venv ~/basicts-venv).
# DATASET (ca | gla | gba | sd) comes from the environment (pilot/submit.sh exports it); SEEDS is a space list (default 0);
# NAME is the run name (default full); INPUT_LEN is the count of input steps (default: the stock value, 12; give NAME with it).  A run that has its last checkpoint is skipped.  A killed run continues from its
# last checkpoint when the job is submitted again; the cost lines then sum the epochs of every training log of the run.
# Output: the lines "cost ..." (seconds of the training passes, of the validation passes and of the test passes, summed over
# the epochs; the peak GPU memory that nvidia-smi saw) and "best ..." (the test metrics at the best validation epoch).
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
cp "$SLURM_SUBMIT_DIR/pilot/basicts_stid_large.py" "$NAS_ROOT/BasicTS/baselines/STID/large_network.py"
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/BasicTS"
name=$(tr a-z A-Z <<<"${DATASET:-ca}")
echo "start $(date -Is) host $(hostname) dataset $name basicts $(git rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for s in ${SEEDS:-0}; do
  dir=checkpoints/STID_large/$name/${NAME:-full}_s${s}
  if ls $dir/*/STID_100.pt >/dev/null 2>&1; then echo "skip $name ${NAME:-full} seed $s"; else
    export LARGE_DATASET=$name LARGE_NAME=${NAME:-full} LARGE_SEED=$s LARGE_INPUT_LEN=${INPUT_LEN:-}
    mem=$(mktemp); ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$mem" 2>/dev/null; sleep 20; done ) & poll=$!
    t0=$(date +%s)
    python experiments/train.py -c baselines/STID/large_network.py -g 0 2>&1 | grep -E "Error|error|Traceback|Killed" | tail -5
    kill $poll 2>/dev/null
    echo "run $name ${NAME:-full} seed $s wall $(( $(date +%s) - t0 )) s peak_gpu_mib $(sort -n "$mem" | tail -1)"
  fi
  python - "$dir" <<'PY'
import glob, json, re, sys
d = sys.argv[1]
tot = {"train": 0.0, "val": 0.0, "test": 0.0}; n = {"train": 0, "val": 0, "test": 0}; seen = {}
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
