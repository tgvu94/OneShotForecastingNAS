#!/usr/bin/env bash
# PatchSTG with its released code and its stock config at LargeST CA, 12 steps in and 12 steps out
# (Survey/experiments/largecost-plan.md).  Tree: $NAS_ROOT/PatchSTG (github.com/LMissher/PatchSTG, commit 8b298b2), venv
# ~/basicts-venv with timm and scikit-learn.  data/CA/flowca.npz is a link to the his.npz of pilot/largecost_data.py (the release
# reads the key `data` and its first channel).  The release builds data/CA/adj.npy from the training data when the file is absent.
# EPOCHS (default 3) is the epoch count: 3 gives a cost projection, 50 is the stock value.  NAME (default probe) names the log and
# the weights.  BATCH (default: the value of config/CA.conf, 16) and SEED (default: the value of the config, 1111) override.
# The release has no checkpoint to continue from: a killed run starts again.
# main.py of the release parses --config alone first and refuses every other argument; the launcher below makes that first parse
# keep the unknown arguments, and leaves the files of the release unchanged.
# Output: "run ..." (wall time, peak GPU memory, mean GPU use), "cost ..." (seconds of each training pass from the log of the
# release, the median, and the projection for 50 epochs), "marks ..." (the seconds after the start of the run at which the release wrote
# each pass line of its log; the release prints no time for its validation and test passes), and the last lines of the log.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
source "$HOME/basicts-venv/bin/activate"
cd "$NAS_ROOT/PatchSTG"; mkdir -p cpt log
name=${NAME:-probe}_e${EPOCHS:-3}; logf=log/largecost_$name
echo "start $(date -Is) host $(hostname) release $(git rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
rm -f "$logf"
mem=$(mktemp); ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$mem" 2>/dev/null; sleep 10; done ) & poll=$!
t0=$(date +%s); stamps=$(mktemp); : > "$logf"
( tail -n +1 -F "$logf" 2>/dev/null | while IFS= read -r l; do echo "$(date +%s) $l"; done >> "$stamps" ) & stamp=$!
python -c 'import argparse, runpy; argparse.ArgumentParser.parse_args = lambda s, *a, **k: s.parse_known_args(*a, **k)[0]; runpy.run_path("main.py", run_name="__main__")' \
  --config ./config/CA.conf --cuda 0 --num_workers ${WORKERS:-16} --max_epoch ${EPOCHS:-3} ${BATCH:+--batch_size $BATCH} ${SEED:+--seed $SEED} \
  --model_file ./cpt/largecost_$name --log_file "$logf" 2>&1 | grep -E "Error|error|Traceback|Killed" | tail -5
sleep 3; kill $poll $stamp 2>/dev/null
echo "run patchstg CA $name wall $(( $(date +%s) - t0 )) s peak_gpu_mib $(cut -d, -f1 "$mem" | sort -n | tail -1) mean_gpu_use $(awk -F, '{s+=$2;n++} END{if(n) printf "%.0f", s/n}' "$mem")"
python - "$logf" "$stamps" "$t0" <<'PY'
import json, re, statistics, sys
t = [float(m.group(1)) for line in open(sys.argv[1], errors="ignore") for m in [re.search(r"^epoch \d+, .* time ([0-9.]+) sec", line)] if m]
med = statistics.median(t) if t else None
print("cost", sys.argv[1], json.dumps({"train_seconds": t, "median": med, "stock_epochs": 50, "projection_gpu_hours": round(med * 50 / 3600, 2) if med else None}))
# wall-clock marks of the log lines of the release, in seconds after the start of the run: where the time between the passes goes
t0 = int(sys.argv[3]); marks = []
for line in open(sys.argv[2], errors="ignore"):
    w, _, rest = line.partition(" ")
    if w.isdigit() and re.match(r"(-+ (Loading Data|End) -+|=+(TRAIN|TEST) MODE=+|epoch \d+,|average,|Best epoch)", rest.strip()):
        marks.append((int(w) - t0, rest.strip()[:40]))
print("marks", json.dumps(marks))
PY
grep -E "batch_size|seed|Best epoch|average" "$logf" | tail -8
echo "end $(date -Is)"
