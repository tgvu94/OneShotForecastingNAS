#!/usr/bin/env bash
# FlexST on budgets of days at one city, with the split of the plan (pilot/flexst_budget.py; Survey/experiments/fmroute-plan.md,
# Section 11.15).  It reads the pre-trained weights of log/model_weights/FlexST/pretrain_12/ (pilot/flexst.sbatch, KEEP=1).
#   CITY    PEMS04 | PEMS08 (required)
#   DAYS    a space list of budgets (default "1 3 7 14 28");  SEEDS  a space list (default "0 1 2")
# One run with no fit, then one fit for each budget and seed.  A run with its score file is skipped.
# Output: $ROOT/budget/<city>/forecast_test_<tag>.npy and score_<tag>.json.  ROOT comes from the environment.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
REPO="$PWD"; UP="$NAS_ROOT/FlexST"; CITY=${CITY:?CITY is required}
lc=$(echo "$CITY" | tr 'A-Z' 'a-z'); R="$REPO/$ROOT/budget/$lc"; mkdir -p "$R"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD) city $CITY days ${DAYS:-1 3 7 14 28} seeds ${SEEDS:-0 1 2} weights $(sha1sum "$UP/log/model_weights/FlexST/pretrain_12/FlexST_best.pth" | cut -c1-8)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
deactivate 2>/dev/null; source "$HOME/basicts-venv/bin/activate"
cd "$UP"; status=0
one() {  # mode days seed tag
  [ -s "$R/score_$4.json" ] && { echo "skip $4"; return; }
  local t0=$(date +%s)
  PYTHONPATH="$UP/deps" python -u "$REPO/pilot/flexst_budget.py" --city "$CITY" --mode "$1" --days "$2" --seed "$3" --out "$R" > "$R/log_$4.txt" 2>&1 || status=1
  grep -E "^split |Best Epoch|^Dataset |Traceback|Error" "$R/log_$4.txt" | tail -3
  echo "run $CITY $4 elapsed $(( $(date +%s) - t0 )) s"
}
one eval 7 0 nofit
for d in ${DAYS:-1 3 7 14 28}; do for s in ${SEEDS:-0 1 2}; do one finetune "$d" "$s" "days${d}_seed${s}"; done; done
echo "end $(date -Is)"
exit "$status"
