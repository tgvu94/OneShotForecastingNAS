#!/usr/bin/env bash
# AgentNAS with its released code (Survey/experiments/llmsearch-plan.md).  The upstream tree runs the code that the LLM writes
# as plain subprocesses with the rights of the account.  So every step runs inside a bwrap sandbox: the file system is
# read-only, the home folder is empty, and only $ROOT (without its data) and the temporary folder of the job accept a write.  The API key
# enters the main process through a file descriptor: it is not in the environment, and its file is not in the sandbox.
#   DATASET      the task name: a task of the upstream registry (cifar100, ...) or the task that $TASK_FILE registers
#   STEP         a space list (default check):
#                check     the sandbox, the GPU and one short LLM call
#                toy       the toy data of the upstream example, into $DATA_ROOT
#                validate  agentnas validate-task on $TASK_FILE (no LLM call)
#                phase     agentnas run --phase $PHASE (default 1) with --budget $BUDGET; the planner proposes $PROPOSALS
#                          architectures in one turn (default 1; the upstream --n-gpu), and the job trains them one after the other
#                full      scripts/run_production.py: the four phases
#                train     pilot/agentnas_train.py for every model of $MODELS (stid, staeformer, arch_<n> of the run, or chosen) and every
#                          seed of $SEEDS (default "0 1 2") with $FRACTION of the epochs (default 1): no LLM call
#   TASK_FILE    a file that registers a custom task (toy_task: the upstream example by default)
#   DATA_ROOT    the data root of the task (default $ROOT/data);  the run folder is $ROOT/run
#   LLM_MODEL (default claude-sonnet-4-6), SEED, CONFIG (a YAML of the upstream format), EXTRA (more flags of the upstream command)
#   MAX_DOLLARS  the cap on the LLM cost of this job: the LLM calls stop above it
#   BUDGET=done  closes the loop of the LLM refinement at the count of evaluations that the run folder holds
#   NO_TEST_FINAL=1  the LLM refinement does not run its trainings on the train and validation parts
# pilot/agentnas_setup.sh makes the upstream tree and its venv.  The key file is $AGENTNAS_KEY (default ~/.anthropic.env).
source "$SLURM_SUBMIT_DIR/pilot/env.sh"
deactivate 2>/dev/null || true
REPO="$(readlink -f "$PWD")"; UP="$(readlink -f "$NAS_ROOT")/AgentNAS"; AV="${AGENTNAS_VENV:-$HOME/agentnas-venv}"
KEY="${AGENTNAS_KEY:-$HOME/.anthropic.env}"; R="$(readlink -f "$ROOT")"; DATA="$(readlink -m "${DATA_ROOT:-$R/data}")"
MODEL="${LLM_MODEL:-claude-sonnet-4-6}"; TASK="${TASK_FILE:+$(readlink -f "$TASK_FILE")}"; CFG="${CONFIG:+$(readlink -f "$CONFIG")}"
[ "$DATASET" = toy_task ] && TASK="${TASK:-$UP/examples/custom_task/toy_task.py}"
mkdir -p "$R/run" "$DATA"
echo "start $(date -Is) host $(hostname) commit $(git rev-parse --short HEAD) upstream $(git -C "$UP" rev-parse --short HEAD) model $MODEL cap $MAX_DOLLARS dollars"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
box=(bwrap --ro-bind / / --dev-bind /dev /dev --bind "$SLURM_TMPDIR" /tmp --tmpfs "$HOME" --ro-bind "$AV" "$AV" --bind "$R" "$R"
     --unshare-pid --proc /proc --die-with-parent --chdir "$REPO" --setenv TMPDIR /tmp
     --setenv PYTHONPATH "${PYTHONPATH//$PWD/$REPO}" --setenv PATH "$AV/bin:$PATH" --setenv AGENTNAS_MAX_DOLLARS "$MAX_DOLLARS"
     --setenv AGENTNAS_MAX_PARALLEL_TRAINING 1 --setenv AGENTNAS_NO_TEST_FINAL "${NO_TEST_FINAL:-}" --setenv NAS_ROOT "$(readlink -f "$NAS_ROOT")" --ro-bind "$DATA" "$DATA")
llm() { AGENTNAS_KEY_FD=3 "${box[@]}" "$AV/bin/python" -u -m pilot.agentnas_run "$@" 3< "$KEY"; }
train() {
  local m seed bad=0
  for m in $MODELS; do for seed in ${SEEDS:-0 1 2}; do
    "${box[@]}" "$AV/bin/python" -u -m pilot.agentnas_train --model "$m" --run "$R/run" --task "$DATASET" ${TASK:+--benchmark-file "$TASK"} \
      --data-root "$DATA" --seed "$seed" --fraction "${FRACTION:-1}" --out "$R/seeds" 2>&1 | grep -v "Warning\|warn" || bad=1
  done; done
  return $bad
}
[ "${BUDGET:-}" = done ] && BUDGET=$("$AV/bin/python" -c 'import glob, json, sys; print(json.load(open(sorted(glob.glob(sys.argv[1] + "/run/*/state.json"))[0]))["planner_state"]["budget_used"])' "$R")
t0=$(date +%s); failed=0
for s in ${STEP:-check}; do
  echo "step $s $(date -Is)"
  case "$s" in
    check)    "${box[@]}" "$AV/bin/python" -u -m pilot.agentnas_run check "$R/run" && llm cli test-llm --model "$MODEL" ;;
    toy)      [ -s "$DATA/toy_task/test_y.npy" ] || "${box[@]}" --bind "$DATA" "$DATA" "$AV/bin/python" "$UP/examples/custom_task/make_toy_data.py" --out "$DATA" ;;
    validate) "${box[@]}" "$AV/bin/agentnas" validate-task "$TASK" --data-root "$DATA" ;;
    phase)    llm cli run --task "$DATASET" --phase "${PHASE:-1}" ${TASK:+--benchmark-file "$TASK"} --data-root "$DATA" --n-gpu "${PROPOSALS:-1}" \
                --experiment-dir "$R/run" --llm-model "$MODEL" ${BUDGET:+--budget "$BUDGET"} ${SEED:+--seed "$SEED"} ${CFG:+--config "$CFG"} ${EXTRA:-} ;;
    full)     llm full "$UP/scripts/run_production.py" --task "$DATASET" ${TASK:+--benchmark-file "$TASK"} --data-root "$DATA" \
                --experiment-dir "$R/run" --llm-model "$MODEL" ${SEED:+--seed "$SEED"} ${CFG:+--config "$CFG"} ${EXTRA:-} ;;
    train)    train ;;
    *)        echo "unknown step $s"; false ;;
  esac || { echo "failed: step $s"; failed=1; break; }
done
echo "elapsed $(( $(date +%s) - t0 )) s"; echo "end $(date -Is)"
exit $failed
