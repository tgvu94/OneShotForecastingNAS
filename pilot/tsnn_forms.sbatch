#!/usr/bin/env bash
# Hand forms that add the graph neighbours to TSNN at one city of the BasicTS tree (Survey/experiments/tsnn-plan.md, Part B).
#   DATASET   a folder name of $NAS_ROOT/BasicTS/datasets (PEMS08, PEMS04, ...)
#   FORMS     a space list of form:k (default: base:0, then key, bank and res with their k)
# The form base:0 runs first.  Its test MAE must equal that of the released layers (fit/, pilot/tsnn.sbatch), else the job stops.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/TSNN_release"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
R="$REPO/results/tsnn/$(tr A-Z a-z <<<"$DATASET" | tr -d -)_in12_out12"; mkdir -p "$R"
t0=$(date +%s); failed=0
for F in ${FORMS:-base:0 res:0 res:1 res:2 res:4 key:1 key:2 key:4 bank:1 bank:2 bank:4}; do
  python -u -m pilot.tsnn_forms --up "$UP" --basicts "$NAS_ROOT/BasicTS" --city "$DATASET" --form "${F%%:*}" --k "${F##*:}" --out "$R/forms" 2>&1 \
    | tee -a "$R/log_$SLURM_JOB_ID.txt" | grep --line-buffered -E "^done|^skip|^city|^layer|Error|Traceback|error"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "failed: form $F"; failed=1; }
  if [ "$F" = base:0 ]; then
    python - "$R" <<'PY' || { echo "stop: the form base does not give the MAE of the released layers"; exit 1; }
import json, sys
r = sys.argv[1]
a = json.load(open(r + "/forms/base_k0.json"))["test"]["masked_metric"]["mae"]
b = json.load(open(r + "/fit/layers10_gamma10_beta1.5_tol3_test.json"))["masked_metric"]["mae"]
print(f"check of the form base: {a:.4f} against the released layers {b:.4f}")
sys.exit(0 if abs(a - b) <= 1e-3 else 1)
PY
  fi
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
