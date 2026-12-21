#!/usr/bin/env bash
# Chronos-2 with a borrowed context at the sensors that were added to a network (Survey/experiments/fmcontext-plan.md).
#   PERIODS   space list of <district>:<year> (default: the four periods)
#   PORTIONS  space list of val | test (default "val");  CELLS  space list of cells (pilot/fmcontext.py);  STRIDE (default 8)
#   CHECK=1   the bounded checks K3 and K4 and the seconds per series, on PERIODS;  STORED  the stored forecasts for K3
#   MODEL     chronos2 (default) | tirex2g, each in its own venv
#             tirex2g runs with torch.compile off: its venv has no Triton, which torch.compile needs on a GPU
#   READ      a subcommand of pilot/fmcontext_read.py that runs on the GPU from the stored cells (mix); no forecast
MODEL=${MODEL:-chronos2}
if [ "$MODEL" = tirex2g ]; then export NAS_VENV="$HOME/tirex2-venv" TORCHDYNAMO_DISABLE=1; else export NAS_VENV="${CHRONOS_VENV:-$HOME/chronos-venv}"; fi
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
export HF_HOME="${HF_HOME:-$(dirname "$NAS_ROOT")/hf}" HF_HUB_OFFLINE=1
echo "fmcontext job $SLURM_JOB_ID on $(hostname) start $(date -Is) commit $(git rev-parse --short HEAD) model $MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ -n "${READ:-}" ]; then
  python -u -m pilot.fmcontext_read "$READ" --device cuda; failed=$?
  echo "fmcontext job end $(date -Is) failed $failed"
  exit $failed
fi
failed=0
for p in ${PERIODS:-pems06:2020 pems06:2025 pems03:2020 pems03:2025}; do
  if [ "${CHECK:-0}" = 1 ]; then
    python -u -m pilot.fmcontext check --period "$p" ${STORED:+--stored "$STORED"} || failed=1
    python -u -m pilot.fmcontext run --model "$MODEL" --period "$p" --portion val --limit 16 --root "$SCRATCH/fmcontext_check" --cells ${CELLS:?} || failed=1
    continue
  fi
  for portion in ${PORTIONS:-val}; do
    python -u -m pilot.fmcontext run --model "$MODEL" --period "$p" --portion "$portion" --stride "${STRIDE:-8}" --cells ${CELLS:?} || failed=1
  done
done
echo "fmcontext job end $(date -Is) failed $failed"
exit $failed
