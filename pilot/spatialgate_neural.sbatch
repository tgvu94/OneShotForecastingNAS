#!/usr/bin/env bash
# The neural gate of spatialgate: a gate over (window, sensor) cells fit on the forecast dumps of $ROOT/train_dump, read as a
# composite.  No forecast model is trained.  SG_SET (sd | gla) comes from the environment; pilot/submit.sh sgneural submits this file.
source "$SLURM_SUBMIT_DIR/pilot/env.sh"     # submit.sh submits from the repo root
echo "spatialgate neural gate job $SLURM_JOB_ID on $(hostname) set ${SG_SET:-sd} start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m pilot.spatialgate_neural --set "${SG_SET:-sd}" || echo "FAILED neural gate"
echo "spatialgate neural gate job end $(date -Is)"
