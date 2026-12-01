#!/usr/bin/env bash
# Cost projection of one model at LargeST CA from a few epochs (Survey/experiments/largecost-plan.md, step L1), in the BasicTS
# tree of the FaST release ($NAS_ROOT/FaST/main-master, commit c94a627, venv ~/basicts-venv).
# RUNS is a space list of config paths relative to the tree with no ".py" (default: FaST/CA_96_672 baselines/STID/CA_96_672).
# EPOCHS is the epoch count of each run (default 3).  The script writes, next to each config, a file that imports the stock
# config and changes two values only: the epoch count and the checkpoint folder.  WORKERS (default: the value of the stock
# config, 4) sets the count of data loader processes for the three passes; the tag of the run then ends in _w<count>.
# MODELTIME=1 runs pilot/largecost_modeltime.py for each config in place of the training: one line "modeltime ..." per config.
# Output per run: "run ..." (wall time, peak GPU memory, mean GPU use from nvidia-smi), "cost ..." (the seconds of each training
# and validation pass from the log of BasicTS, and the epoch count of the stock config), "best ..." (the test metrics).
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
source "$HOME/basicts-venv/bin/activate"
tree="$NAS_ROOT/FaST/main-master"; cd "$tree"
echo "start $(date -Is) host $(hostname) release $(git -C "$NAS_ROOT/FaST" rev-parse --short HEAD) torch $(python -c 'import torch;print(torch.__version__)')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ -n "${MODELTIME:-}" ]; then   # the time of the model alone, with no data loader (pilot/largecost_modeltime.py)
  for r in ${RUNS:-FaST/CA_96_672 baselines/STID/CA_96_672}; do
    python "$SLURM_SUBMIT_DIR/pilot/largecost_modeltime.py" --config "$r" 2>&1 | grep -E "^modeltime|Error|error|Traceback" | tail -5
  done
  echo "end $(date -Is)"; exit 0
fi
for r in ${RUNS:-FaST/CA_96_672 baselines/STID/CA_96_672}; do
  d=$(dirname "$r"); b=$(basename "$r"); tag=$(tr / _ <<<"$r")_e${EPOCHS:-3}${WORKERS:+_w$WORKERS}
  cat > "$d/costprobe_$b.py" <<PY
import os
from .$b import *                                  # the stock config of the release
STOCK_EPOCHS = CFG.TRAIN.NUM_EPOCHS
CFG.TRAIN.NUM_EPOCHS = int(os.environ.get("PROBE_EPOCHS", "3"))
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join("checkpoints", "costprobe", "$tag")
if os.environ.get("PROBE_WORKERS"):                # the count of data loader processes; it changes the speed, not the result
    for part in (CFG.TRAIN, CFG.VAL, CFG.TEST): part.DATA.NUM_WORKERS = int(os.environ["PROBE_WORKERS"])
CFG.DESCRIPTION = f"cost projection of $r, stock epochs {STOCK_EPOCHS}"
PY
  stock=$(grep -m1 -E "^NUM_EPOCHS *=" "$r.py" | tr -dc 0-9)
  mem=$(mktemp); ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$mem" 2>/dev/null; sleep 10; done ) & poll=$!
  t0=$(date +%s)
  PROBE_EPOCHS=${EPOCHS:-3} PROBE_WORKERS=${WORKERS:-} python experiments/train_seed.py -c "$d/costprobe_$b.py" -g 0 2>&1 | grep -E "Error|error|Traceback|Killed" | tail -5
  kill $poll 2>/dev/null
  echo "run $r epochs ${EPOCHS:-3} workers ${WORKERS:-stock} wall $(( $(date +%s) - t0 )) s peak_gpu_mib $(cut -d, -f1 "$mem" | sort -n | tail -1) mean_gpu_use $(awk -F, '{s+=$2;n++} END{if(n) printf "%.0f", s/n}' "$mem")"
  python - "checkpoints/costprobe/$tag" "$stock" <<'PY'
import glob, json, re, statistics, sys
d, stock = sys.argv[1], int(sys.argv[2] or 0)
t = {"train": [], "val": [], "test": []}
for f in sorted(glob.glob(d + "/*/training_log_*.log")):
    for line in open(f, errors="ignore"):
        m = re.search(r"Result <(train|val|test)>: \[(?:train|val|test)/time: ([0-9.]+) \(s\)", line)
        if m: t[m.group(1)].append(float(m.group(2)))
med = {k: (statistics.median(v) if v else None) for k, v in t.items()}
proj = {k: round(med[k] * stock / 3600, 2) for k in ("train", "val") if med[k]}
print("cost", d, json.dumps({"seconds": t, "median": med, "stock_epochs": stock, "projection_gpu_hours": proj}))
for f in sorted(glob.glob(d + "/*/test_metrics.json")):
    print("best", f, open(f).read().replace("\n", " ")[:400])
PY
done
echo "end $(date -Is)"
