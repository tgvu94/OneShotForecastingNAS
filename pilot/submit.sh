#!/usr/bin/env bash
# The only way jobs get submitted; never call sbatch directly.  Guards: no job of the same name queued, < 5 jobs in total,
# the root exists and holds archs.jsonl.  Usage:
#   pilot/submit.sh train   [ROOT] [DATASET] [HORIZON]   -> ground-truth runner, job array: 6 tasks, at most $ARRAY_MAX (default 3) running, 8 h each
#   pilot/submit.sh trainone [ROOT] [DATASET] [HORIZON] -> one unsharded job (default 3 h, TIME overrides) of the same runner: pre-checks
#                                                          (LIMIT=2 trains two archs), no proxies and no seed subset unless set
#   Env for train/trainone: JOB_NAME, MAX_EPOCHS, PATIENCE, MIN_EPOCHS, TRAIN_EXTRA (e.g. --mask-zeros), SCORE_PROXIES, SEED_SUBSET, LIMIT
#   pilot/submit.sh spatial [ROOT] [DATASET] [HORIZON]   -> spatial-sensitivity proxies: one job (default 2 h, TIME overrides; no training);
#                                                          MASK_ZEROS=1 masks the raw zeros (benchst), SPATIAL_BASE lists the base proxies,
#                                                          JOB_NAME names the job (default spatial; needed for two roots at once, same for proxies)
#   pilot/submit.sh proxies [ROOT] [DATASET] [HORIZON]   -> score the proxies named in $PROXIES (default all: only the names missing
#                                                          from the stored files are computed) on ROOT and on $EXTRA_ROOTS: one 2 h job
#   pilot/submit.sh basicts [ROOT] [DATASET] [HORIZON]   -> one timed BasicTS baseline run (MODEL=STID by default, CONFIG overrides the
#                                                          config path) on $NAS_ROOT/BasicTS: one 2 h job; ROOT is unused
#   pilot/submit.sh streetcities [ROOT] DATASET       -> the runs of one hand design under BasicTS at a dataset of streetcities (pilot/streetcities.sbatch): one 8 h job
#                                                          named sc_<MODEL>_<DATASET> (JOB_NAME and TIME override); MODEL (STID | STAEformer | GWNet), SEEDS,
#                                                          NAME and EPOCHS select the runs; ROOT is unused
#   pilot/submit.sh streetchronos ROOT DATASET         -> zero-shot Chronos-2 on the test windows of a dataset of streetcities (pilot/streetcities_chronos.sbatch): one job
#                                                          named sc_chronos_<DATASET>, 3 h (TIME overrides); CONTEXTS, STRIDE and LIMIT select the run
#   pilot/submit.sh sgtrain ROOT DATASET [HORIZON]       -> the neural stage of spatialgate (pilot/spatialgate_train.sbatch): the runs of
#                                                          $ROOT/$RUNS (default runs_main.txt) as a job array of NSHARD tasks
#                                                          (default 4), one GPU unit each, 8 h (TIME overrides); JOB_NAME names it
#   pilot/submit.sh sgneural ROOT                        -> the neural gate of spatialgate (pilot/spatialgate_neural.sbatch): one GPU unit,
#                                                          2 h (TIME overrides); SG_SET (sd | gla) names the set; needs $ROOT/train_dump
#                                                          SG_MODULE=spatialgate_refit: the gate that is fit again in the test period
#   pilot/submit.sh linear                               -> the linear stage of spatialgate (pilot/spatialgate_linear.sbatch): one CPU job,
#                                                          8 cores, 64 GB (MEM overrides), 3 h (TIME overrides), account def-rwpazzi_cpu;
#                                                          SG_DATASETS lists the datasets; ROOT, DATASET and HORIZON are unused
#   pilot/submit.sh ablation [ROOT] [DATASET] [HORIZON]  -> the STID single-part ablation replication on DATASET (6 variants x 3 seeds,
#                                                          pilot/basicts_ablation.sbatch): one 8 h job named abl_<DATASET>; ROOT is unused
#   pilot/submit.sh gwnetablation [ROOT] DATASET         -> the same replication with Graph WaveNet (pilot/basicts_gwnet_ablation.sbatch): one 8 h job
#                                                          named gwa_<DATASET> (JOB_NAME overrides); VARIANTS and SEEDS select the runs; ROOT is unused
#   pilot/submit.sh chronos [ROOT] [DATASET]             -> the frozen side of fmroute (pilot/fmroute_chronos.sbatch): Chronos-2 on the val and
#                                                          test windows of DATASET, one 8 h job named fz_<DATASET>; needs ~/chronos-venv and
#                                                          the weights under hf/ next to the nas tree; the root needs no data/ folder
#   pilot/submit.sh autoctspp [ROOT] DATASET            -> AutoCTS++ with its released code (pilot/autoctspp.sbatch): one job named
#                                                          ap_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides); STEPS lists
#                                                          feature, search, train; ROOT is unused
#   pilot/submit.sh compactst [ROOT] DATASET            -> CompactST with its released code and weights (pilot/compactst.sbatch): one
#                                                          job named cs_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides); FORMS,
#                                                          SEEDS, SHARE, INIT select the runs; MEM overrides the memory; EXCLUDE names nodes to leave out; ROOT is unused
#   pilot/submit.sh opencity [ROOT] DATASET             -> OpenCity with its released code and weights (pilot/opencity.sbatch): one
#                                                          job named oc_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides); SIZES, FORMS,
#                                                          SEEDS, SHARE, DAYS, INIT select the runs; MEM, EXCLUDE as for compactst; ROOT is unused
#   pilot/submit.sh newsensorbar [ROOT] DATASET         -> MoGERNN with its released code as the bar for a sensor with zero history
#                                                          (pilot/newsensor_bar.sbatch): one job named bar_<DATASET> (JOB_NAME overrides),
#                                                          8 h (TIME overrides); STEPS lists metrla, run; TARGETS, GRAPHS, SEEDS select
#                                                          the runs; MEM overrides the memory; ROOT is unused
#   pilot/submit.sh evost [ROOT] DATASET                -> EvoST with its released code (pilot/evost.sbatch): one job named
#                                                          ev_<DATASET> (JOB_NAME overrides), 8 h (TIME overrides); STEPS lists
#                                                          train, export, maintain; YEARS, SEEDS, TARGETS, EVAL_SEEDS, STUDIES select
#                                                          the runs; MEM overrides the memory; ROOT is unused
#   pilot/submit.sh calibparts [ROOT] DATASET            -> STID under BasicTS with one part of our pipeline at a time
#                                                          (pilot/calibration_parts.sbatch): one 3 h job named cp_<DATASET> (TIME
#                                                          overrides); VARIANTS and SEEDS select the runs; ROOT is unused
#   pilot/submit.sh sgp [ROOT] DATASET                  -> SGP with our runner and the closed-form readouts (pilot/sgp.sbatch): one job
#                                                          named sgp_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides); SETTINGS,
#                                                          SPLITS, SEEDS, FORMS select the runs; MEM overrides the memory; ROOT is unused
#   pilot/submit.sh infobatch [ROOT] DATASET            -> InfoBatch: its CIFAR-100 example, or its sampler at LargeST SD (pilot/infobatch.sbatch):
#                                                          DATASET is cifar100 or sd; one job named ib_<DATASET> (JOB_NAME overrides),
#                                                          8 h (TIME overrides); RUNS lists the runs, ";" between them; ROOT is unused
#   STEP="check toy validate phase" BUDGET=6 MAX_DOLLARS=4 pilot/submit.sh agentnas ROOT TASK -> AgentNAS with its released code inside a
#                                                          sandbox (pilot/agentnas.sbatch, Survey/experiments/llmsearch-plan.md): one job named
#                                                          an_<TASK> (JOB_NAME overrides), 3 h (TIME overrides); STEP is a space list; MAX_DOLLARS
#                                                          caps the LLM cost of the job; needs pilot/agentnas_setup.sh and the key file;
#                                                          STEP=train trains $MODELS with $SEEDS and no LLM call (pilot/agentnas_train.py)
#   pilot/submit.sh tsnn [ROOT] DATASET                 -> TSNN with its released layers (pilot/tsnn.sbatch): one job named
#                                                          tsnn_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides); DATASET is a folder
#                                                          name of BasicTS/datasets; DATASETS, PARTS, LAYERS, GAMMA, BETA, TOL select the runs; ROOT is unused
#   pilot/submit.sh weightmerge [ROOT]                  -> a merge of the weights of CompactST fits of other cities (pilot/weightmerge.sbatch):
#                                                          one job named weightmerge (JOB_NAME overrides), 3 h (TIME overrides); DATASETS and SEEDS select the runs, SUB, SETS, ALPHAS, DRAWS and NOSUM the readings; ROOT and DATASET are unused
#   pilot/submit.sh weightjoint [ROOT]                  -> one fit on the few-shot data of the other cities of the pool together, read at each target (pilot/weightmerge_joint.sbatch):
#                                                          one job named weightjoint (JOB_NAME overrides), 4 h (TIME overrides); DATASETS, POOL and SEEDS select the runs; ROOT and DATASET are unused
#   pilot/submit.sh weightrule [ROOT]                   -> rules that select or weight the fitted models of other cities from the first days of each target (pilot/weightmerge_rule.sbatch):
#                                                          one job named weightrule (JOB_NAME overrides), 4 h (TIME overrides); DATASETS, POOL, SEEDS and BUDGETS select the runs; ROOT and DATASET are unused
#   pilot/submit.sh stkopt ROOT DATASET                 -> Survey/experiments/stkopt-plan.md (pilot/stkopt.sbatch): one GPU unit, 8 h (TIME overrides); DATASET metrla | pemsbay | largestsd;
#                                                          STEP search | final | export | stid selects the work (see the sbatch); job name sk_<STEP>_<ARM>_<DATASET>
#   pilot/submit.sh weightbudget [ROOT]                 -> fits under a strict budget of days from the released weights and from the merged model (pilot/weightmerge_budget.sbatch):
#                                                          one job named weightbudget (JOB_NAME overrides), 8 h (TIME overrides); DATASETS, POOL, BUDGETS, SEEDS and SUB select the runs; ROOT and DATASET are unused
#   pilot/submit.sh tsnnforms [ROOT] DATASET            -> hand forms that add the graph neighbours to TSNN (pilot/tsnn_forms.sbatch): one job
#                                                          named tsnnf_<DATASET> (JOB_NAME overrides), 4 h (TIME overrides); FORMS selects the form:k runs; ROOT is unused
#   pilot/submit.sh fmteacher [ROOT] DATASET            -> the teacher pass of fmteacher (pilot/fmteacher_teacher.sbatch): Chronos-2 on the
#                                                          training and validation windows of the published split of DATASET (metrla,
#                                                          pemsbay), one job named ft_<DATASET>, 8 h (TIME overrides); STRIDE sets the
#                                                          step between training windows (default 3); needs the chronos venv and weights
#   pilot/submit.sh fmstudent [ROOT] DATASET            -> STID under BasicTS with soft targets (pilot/fmteacher_student.sbatch): one job
#                                                          named fs_<DATASET> (JOB_NAME overrides), 8 h (TIME overrides); ARMS and SEEDS
#                                                          select the runs; ROOT holds teacher/ with the soft targets
#   pilot/submit.sh fmneural [ROOT] DATASET             -> the neural selector of fmroute (pilot/fmroute_neural.sbatch): the fold models of
#                                                          STID under BasicTS, their out-of-fold forecasts and the trainings of the
#                                                          selector; one job named fn_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides);
#                                                          FOLDS, FORMS and SEEDS select the runs; ROOT is results/fmroute/<DATASET>_in12_out12
#   pilot/submit.sh localembed [ROOT]                   -> STID on the full training part, then the fit of the embedding table alone on budgets of days with
#                                                          these weights frozen (pilot/localfit_embed.sbatch): one job named localembed, 3 h (TIME overrides);
#                                                          DATASETS (default PEMS08), DAYS, SEEDS and REGS (none, var, varlow, clu, shared; with shared, SOURCES names the cities of the frozen weights) select the runs; ROOT is results/localfit; DATASET is unused
#   pilot/submit.sh localfit [ROOT]                     -> STID under BasicTS on budgets of days at flow cities, with its error on the test part
#                                                          (pilot/localfit_stid.sbatch): one job named localfit (JOB_NAME overrides), 3 h (TIME overrides);
#                                                          DATASETS (BasicTS folder names), DAYS and SEEDS select the runs; ROOT is results/localfit; DATASET is unused
#   pilot/submit.sh fmbudget [ROOT] DATASET             -> STID under BasicTS on budgets of days of data, for fmroute
#                                                          (pilot/fmroute_budget.sbatch): one job named fb_<DATASET> (JOB_NAME overrides),
#                                                          3 h (TIME overrides); DAYS and SEEDS select the runs; ROOT is results/fmroute/<DATASET>_in12_out12
#   pilot/submit.sh fmflow ROOT DATASET                 -> fmroute at a flow city (pems04 | pems08): STID on budgets, its folds, Chronos-2 on the budget windows, the selector (pilot/fmroute_flow.sbatch)
#   pilot/submit.sh fmlong ROOT DATASET                 -> STID with 288 input steps on the full training part and on budgets (pilot/fmroute_long.sbatch): DAYS, SEEDS
#   STEP=source DATASETS="pems03" pilot/submit.sh fmcross -> a selector of fmroute that is learned on other cities (pilot/fmroute_cross.sbatch):
#                                                          STEP is source, choice (one SEED per job) or final; JOB_NAME and TIME override; ROOT and DATASET are unused
#   STEP=check pilot/submit.sh fmtune                   -> Chronos-2 fine-tuned on other cities (pilot/fmtune.sbatch, Survey/experiments/fmtune-plan.md):
#                                                          STEP is check, zero, choice (ARM, PAIRS, RATES) or final (ARM, TARGETS, SEEDS);
#                                                          JOB_NAME and TIME override; needs the chronos venv; ROOT and DATASET are unused
#   STEP=check pilot/submit.sh fmshort                  -> a new city with less than one week of data (pilot/fmshort.sbatch, Survey/experiments/fmshort-plan.md):
#                                                          STEP is check, zero (PARTS), choice (ARM, PAIRS, RATES) or final (ARM, TARGETS, SEEDS);
#                                                          JOB_NAME and TIME override; needs ~/chronos3-venv; ROOT and DATASET are unused
#   STEP=check pilot/submit.sh fmyearly                 -> a frozen foundation model in place of the yearly re-fit (pilot/fmyearly.sbatch,
#                                                          Survey/experiments/fmyearly-plan.md): STEP is a space list of check, refit (LABELS),
#                                                          zero (DISTRICTS), table, stidcheck, stid (DISTRICTS, LENGTHS, SEEDS, HISTORY) and longtable;
#                                                          JOB_NAME and TIME override; needs ~/chronos3-venv and pilot/fmyearly_setup.sh
#   STEP=check pilot/submit.sh crossdistill             -> one small model for many cities (pilot/crossdistill.sbatch, Survey/experiments/crossdistill-plan.md):
#                                                          STEP is a space list of check, bars, label, teacher and distill; JOB_NAME and TIME
#                                                          override; needs ~/chronos3-venv and the weights of three sizes; ROOT and DATASET are unused
#   STEP="check bank fit run table" pilot/submit.sh learnedborrow -> donor weights for a new sensor, learned on other cities (pilot/learnedborrow.sbatch,
#                                                          Survey/experiments/learnedborrow-plan.md): STEP is a space list; LIMIT bounds run; JOB_NAME and
#                                                          TIME override; needs ~/chronos3-venv; ROOT and DATASET are unused
#   STEP="check train run" PERIODS=pems06:2020 pilot/submit.sh ctxwriter -> a learned writer of the borrowed context, trained through the
#                                                          frozen Chronos-2 (pilot/ctxwriter.sbatch, Survey/experiments/ctxwriter-plan.md): STEP and
#                                                          PERIODS are space lists; JOB_NAME and TIME override; needs the chronos venv; ROOT and DATASET are unused
#   pilot/submit.sh fmbudgetsel [ROOT] DATASET          -> the neural selector of fmroute on budgets of days
#   CITY=PEMS08 pilot/submit.sh flexstbudget [ROOT]     -> FlexST on budgets of days with the split of the plan (pilot/flexst_budget.sbatch): DAYS, SEEDS
#   pilot/submit.sh flexst [ROOT]                       -> FlexST with its released code (pilot/flexst.sbatch): MODE, TRAIN, TEST, EPOCHS, KEEP
#                                                          (pilot/fmroute_budget_neural.sbatch): fold models of STID inside the budget,
#                                                          their out-of-fold forecasts, the trainings of the selector; one job named
#                                                          fs_<DATASET> (JOB_NAME overrides), 3 h (TIME overrides); DAYS, FOLDS, FORMS, SEEDS
#   pilot/submit.sh largestid [ROOT] DATASET            -> one full training of STID under BasicTS at a LargeST network, with its cost
#                                                          (pilot/sensorsample_stid.sbatch): one job named ls_<DATASET> (JOB_NAME overrides),
#                                                          8 h (TIME overrides); SEEDS and NAME select the runs; ROOT is unused
#   ARM=S TARGET=m_speed pilot/submit.sh citytraffic results/citytraffic/m_speed -> one run of the release of the city-traffic benchmark
#                                                          (pilot/citytraffic.sbatch, Survey/experiments/citytraffic-plan.md); NARVAL_GPU=a100 MEM=...; TAG INIT: a warm start
#   pilot/submit.sh largecost [ROOT]                    -> cost projection of models at LargeST CA from a few epochs, in the tree of the
#                                                          FaST release (pilot/largecost_probe.sbatch): one job named lc_probe (JOB_NAME
#                                                          overrides), 8 h (TIME overrides); RUNS and EPOCHS select the runs; ROOT is unused
#   pilot/submit.sh patchstg [ROOT]                     -> PatchSTG with its released code at LargeST CA (pilot/largecost_patchstg.sbatch): one job
#                                                          named lc_patchstg (JOB_NAME overrides), 8 h (TIME overrides); EPOCHS, NAME, BATCH,
#                                                          SEED select the run; ROOT is unused
#   pilot/submit.sh distilts [ROOT]                     -> the reproduction of DistilTS at ETTh1 with its released code (pilot/distilts.sbatch):
#                                                          one job named distilts (JOB_NAME overrides), 8 h (TIME overrides); SETTINGS,
#                                                          ALPHAS, SEEDS select the runs; DATASET and HORIZON are unused
#   pilot/submit.sh inputlength [ROOT]                  -> STID under BasicTS with a longer input (pilot/inputlength.sbatch): one job
#                                                          named il (JOB_NAME overrides), 8 h (TIME overrides); DATASETS, LENGTHS and
#                                                          SEEDS select the runs; ROOT defaults to results/inputlength
#   pilot/submit.sh stdmae [ROOT]                       -> the downstream training of STD-MAE under BasicTS with the released encoders
#                                                          (pilot/stdmae.sbatch): one job named sm (JOB_NAME overrides), 8 h (TIME
#                                                          overrides); DATASETS, ARMS, SEEDS and STD_EPOCHS select the runs
#   pilot/submit.sh seriesgroup ROOT DATASET             -> frozen Chronos-2 by the group of sensors that it reads together (pilot/seriesgroup.sbatch):
#                                                          one 8 h job named grp_<DATASET> (JOB_NAME, TIME override); ARMS is a space list of arms
#                                                          (default: every arm but joint), STRIDE the step between test windows, TIMING=n a cost
#                                                          run on n windows; needs the chronos venv, the weights and $ROOT/data/groups.npz
#   pilot/submit.sh fmprior ROOT DATASET                 -> zero-shot Chronos-2 with a profile of the first k days (pilot/fmprior.sbatch,
#                                                          Survey/experiments/fmprior-plan.md): one 8 h job named fp_<DATASET> (JOB_NAME, TIME
#                                                          override); RUNS is a space list of form:days, SPLITS of val and test, TIMING=n a cost run
#   pilot/submit.sh fmresid ROOT DATASET                 -> STID on the first k days on top of zero-shot Chronos-2 (pilot/fmresid.sbatch,
#                                                          Survey/experiments/fmresid-plan.md): one 8 h job named fr_<DATASET> (JOB_NAME, TIME
#                                                          override); ARMS, DAYS, SEEDS and STEPS are space lists; needs the chronos venv, the
#                                                          weights and the BasicTS venv
#   pilot/submit.sh fmcontext                            -> Chronos-2 with a borrowed context at the sensors that were added to a network (pilot/fmcontext.sbatch,
#                                                          Survey/experiments/fmcontext-plan.md): one job named fmctx (JOB_NAME overrides), 8 h (TIME overrides);
#                                                          PERIODS, PORTIONS, CELLS, STRIDE, CHECK select the work; READ=mix runs that reader instead;
#                                                          needs the chronos venv and the weights; ROOT and DATASET are unused
# Cluster: the resource flags come from $CC_CLUSTER.  Default (Nibi, Fir, Rorqual): one 3g.40gb slice of an H100, 8 CPUs, 32 GB,
#   account def-rwpazzi_gpu.  trillium: one whole H100 (no slices there; 24 cores and the memory share come with the card),
#   account def-rwpazzi; Trillium refuses --cpus-per-task, --mem and the slice string.  Submit there from the GPU login node, with
#   the clone in scratch.  narval: one 3g.20gb slice of an A100 40 GB (no H100 there), 8 CPUs, 32 GB, account def-rwpazzi_gpu;
#   NARVAL_GPU=a100 asks for the whole card.  A root trained on another unit than the Nibi slice carries its cost ratio in
#   <root>/COST.json (pilot.evalcost).
#   H100_UNIT=h100 asks for a whole H100 (80 GB) in place of the 3g.40gb slice on Nibi, Fir and Rorqual: for a run that does not
#   fit 40 GB.  The fair-share charge is that of a whole card, and a cost on it is not comparable with a cost on the slice.
# TEST_ONLY=1 passes --test-only to sbatch: the scheduler checks the request and submits nothing.
# AFTER=<jobid> adds --dependency=afterany:<jobid>; a dependent job waits, so only *running* jobs count toward the cap of 5.
# CAP (default 5) is the total number of queued or running jobs allowed; ARRAY_MAX (default 3) throttles the train array.
# Defaults: ROOT=results/stzero/pems04_h12 DATASET=pems04 HORIZON=12.  E.g.  pilot/submit.sh train results/stzero/pems04_h36 pems04 36
# Every script resumes / skips finished work, so a killed job is simply resubmitted (resubmit it).
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"          # the repo, wherever it lives; NAS_ROOT is its parent
NAS_ROOT="$(dirname "$PWD")"
mode="${1:-train}"
ROOT="${2:-results/stzero/pems04_h12}"; DATASET="${3:-pems04}"; HORIZON="${4:-12}"
tag="${DATASET}h${HORIZON}"
case "${CC_CLUSTER:-}" in
  trillium) res=(--account=def-rwpazzi --nodes=1 --gpus-per-node=1) ;;
  narval)   res=(--cpus-per-task=8 --mem=32G --account=def-rwpazzi_gpu --gpus=${NARVAL_GPU:-a100_3g.20gb}:1) ;;
  *)        res=(--cpus-per-task=8 --mem=32G --account=def-rwpazzi_gpu --gres=gpu:${H100_UNIT:-nvidia_h100_80gb_hbm3_3g.40gb}:1) ;;
esac
common=("${res[@]}" --export="ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON")   # --export stays last: the modes replace common[-1]
case "$mode" in
  train)   name=${JOB_NAME:-stzero};  extra=(--array=0-5%${ARRAY_MAX:-3} --time=08:00:00 --output="$NAS_ROOT/logs/${JOB_NAME:-stzero}_${tag}_%A_%a.log");  script=pilot/run_train_all.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,MAX_EPOCHS=${MAX_EPOCHS:-20},PATIENCE=${PATIENCE:-5},MIN_EPOCHS=${MIN_EPOCHS:-8},TRAIN_EXTRA=${TRAIN_EXTRA:-},SCORE_PROXIES=${SCORE_PROXIES:-1},SEED_SUBSET=${SEED_SUBSET:-5},LIMIT=${LIMIT:-}" ;;
  trainone) name=${JOB_NAME:-trainone}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/${JOB_NAME:-trainone}_${tag}_%j.log"); script=pilot/run_train_all.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,MAX_EPOCHS=${MAX_EPOCHS:-20},PATIENCE=${PATIENCE:-5},MIN_EPOCHS=${MIN_EPOCHS:-8},TRAIN_EXTRA=${TRAIN_EXTRA:-},SCORE_PROXIES=${SCORE_PROXIES:-0},SEED_SUBSET=${SEED_SUBSET:-0},LIMIT=${LIMIT:-}" ;;
  spatial) name=${JOB_NAME:-spatial}; extra=(--time=${TIME:-02:00:00} --output="$NAS_ROOT/logs/spatial_${tag}_%j.log");            script=pilot/score_spatial.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,MASK_ZEROS=${MASK_ZEROS:-0}" ;;   # SPATIAL_BASE is a comma list: ALL carries it; a listed value would be split
  proxies) name=${JOB_NAME:-proxies}; extra=(--time=02:00:00 --output="$NAS_ROOT/logs/proxies_${tag}_%j.log");                    script=pilot/score_proxies.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,EXTRA_ROOTS=${EXTRA_ROOTS:-},MASK_ZEROS=${MASK_ZEROS:-0},LIMIT=${LIMIT:-}" ;;   # PROXIES is a comma list: ALL carries it; LIMIT=n scores the first n archs
  basicts) name=basicts; extra=(--time=02:00:00 --output="$NAS_ROOT/logs/basicts_${MODEL:-STID}_${tag}_%j.log");     script=pilot/basicts_stid.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,MODEL=${MODEL:-STID},CONFIG=${CONFIG:-}" ;;
  streetcities) name=${JOB_NAME:-sc_${MODEL:-STID}_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/streetcities_${JOB_NAME:-${MODEL:-STID}_$DATASET}_%j.log"); script=pilot/streetcities.sbatch ;;   # MODEL, SEEDS, NAME and EPOCHS: ALL carries them
  streetchronos) name=${JOB_NAME:-sc_chronos_$DATASET}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/streetcities_chronos_${DATASET}_%j.log"); script=pilot/streetcities_chronos.sbatch ;;   # CONTEXTS, STRIDE and LIMIT: ALL carries them
  gwnetablation) name=${JOB_NAME:-gwa_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/ablation_GWNet_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/basicts_gwnet_ablation.sbatch ;;   # VARIANTS and SEEDS are space lists: ALL carries them
  ablation) name=abl_$DATASET; extra=(--time=08:00:00 --output="$NAS_ROOT/logs/ablation_STID_${tag}_%j.log");   script=pilot/basicts_ablation.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,VARIANTS=${VARIANTS:-},SEEDS=${SEEDS:-}" ;;
  sgtrain) name=${JOB_NAME:-sg_$DATASET}; extra=(--array=0-$((${NSHARD:-4} - 1)) --time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/${JOB_NAME:-sg_$DATASET}_%A_%a.log"); script=pilot/spatialgate_train.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET,HORIZON=$HORIZON,RUNS=${RUNS:-runs_main.txt},NSHARD=${NSHARD:-4}" ;;
  sgneural) name=${JOB_NAME:-sg_neural}; extra=(--time=${TIME:-02:00:00} --output="$NAS_ROOT/logs/spatialgate_neural_%j.log"); script=pilot/spatialgate_neural.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # SG_SET, SG_MODULE, SG_EXTRA: ALL carries them
  linear)  name=sg_linear; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/spatialgate_linear_%j.log"); script=pilot/spatialgate_linear.sbatch
           common=(--cpus-per-task=8 --mem=${MEM:-64G} --account=def-rwpazzi_cpu "--export=ALL") ;;   # no GPU; SG_DATASETS is a comma list: ALL carries it
  fmcontext) name=${JOB_NAME:-fmctx}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/fmcontext_${JOB_NAME:-fmctx}_%j.log"); script=pilot/fmcontext.sbatch ;;   # PERIODS, PORTIONS and CELLS are space lists: ALL carries them
  fmprior) name=${JOB_NAME:-fp_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/fmprior_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmprior.sbatch ;;   # RUNS and SPLITS are space lists: ALL carries them
  fmresid) name=${JOB_NAME:-fr_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/fmresid_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmresid.sbatch ;;   # ARMS, DAYS, SEEDS and STEPS are space lists: ALL carries them
  seriesgroup) name=${JOB_NAME:-grp_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/seriesgroup_${DATASET}_%j.log"); script=pilot/seriesgroup.sbatch ;;   # ARMS is a space list: ALL carries it
  chronos) name=fz_$DATASET; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/fmroute_chronos_${DATASET}_%j.log"); script=pilot/fmroute_chronos.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # SETTINGS and SPLITS are space lists: ALL carries them
  calibparts) name=cp_$DATASET; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/calibration_parts_${DATASET}_%j.log"); script=pilot/calibration_parts.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # VARIANTS and SEEDS are space lists: ALL carries them
  calibours) name=${JOB_NAME:-co_$DATASET}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/calibration_ours_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/calibration_ours.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # VARIANTS, SEEDS, ARCH_FILE, SHARD, OUT_SUB, DUMP, PATIENCE: ALL carries them
  autoctspp) name=${JOB_NAME:-ap_$DATASET}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/autoctspp_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/autoctspp.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # STEPS, SEEDS, ARCHS, EPOCHS, EVAL_BATCH, SHARD, LIMIT, OUT_SUB, STOP_EPOCH, SAMPLE_SCALE: ALL carries them
  compactst) name=${JOB_NAME:-cs_$DATASET}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} ${EXCLUDE:+--exclude=$EXCLUDE} --output="$NAS_ROOT/logs/compactst_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/compactst.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DATASETS, FORMS, RANDOM_FORMS, SEEDS, SHARE, INIT, MAX_EPOCHS, OUT_SUB: ALL carries them
  opencity) name=${JOB_NAME:-oc_$DATASET}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} ${EXCLUDE:+--exclude=$EXCLUDE} --output="$NAS_ROOT/logs/opencity_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/opencity.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DATASETS, SIZES, FORMS, RANDOM_FORMS, SEEDS, SHARE, DAYS, INIT, MAX_EPOCHS, BATCH_SIZE, OUT_SUB, EXPERIMENT: ALL carries them
  agentnas) name=${JOB_NAME:-an_$DATASET}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/agentnas_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/agentnas.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # STEP, PHASE, BUDGET, NO_TEST_FINAL, PROPOSALS, LLM_MODEL, SEED, TASK_FILE, DATA_ROOT, CONFIG, EXTRA, MAX_DOLLARS, MODELS, SEEDS, FRACTION: ALL carries them
  tsnn)    name=${JOB_NAME:-tsnn_$DATASET}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/tsnn_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/tsnn.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DATASETS, PARTS, LAYERS, GAMMA, BETA, TOL: ALL carries them
  weightmerge) name=${JOB_NAME:-weightmerge}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} ${EXCLUDE:+--exclude=$EXCLUDE} --output="$NAS_ROOT/logs/weightmerge_%j.log"); script=pilot/weightmerge.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, SEEDS, SUB, SETS, ALPHAS, DRAWS, NOSUM: ALL carries them
  weightjoint) name=${JOB_NAME:-weightjoint}; extra=(--time=${TIME:-04:00:00} ${MEM:+--mem=$MEM} ${EXCLUDE:+--exclude=$EXCLUDE} --output="$NAS_ROOT/logs/weightjoint_%j.log"); script=pilot/weightmerge_joint.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, POOL, SEEDS: ALL carries them
  weightrule) name=${JOB_NAME:-weightrule}; extra=(--time=${TIME:-04:00:00} ${MEM:+--mem=$MEM} ${EXCLUDE:+--exclude=$EXCLUDE} --output="$NAS_ROOT/logs/weightrule_%j.log"); script=pilot/weightmerge_rule.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, POOL, SEEDS, BUDGETS: ALL carries them
  weightbudget) name=${JOB_NAME:-weightbudget}; extra=(--time=${TIME:-08:00:00} ${MEM:+--mem=$MEM} ${EXCLUDE:+--exclude=$EXCLUDE} --output="$NAS_ROOT/logs/weightbudget_%j.log"); script=pilot/weightmerge_budget.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, POOL, BUDGETS, SEEDS, SUB: ALL carries them
  tsnnforms) name=${JOB_NAME:-tsnnf_$DATASET}; extra=(--time=${TIME:-04:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/tsnnforms_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/tsnn_forms.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # FORMS: ALL carries it
  newsensorbar) name=${JOB_NAME:-bar_$DATASET}; extra=(--time=${TIME:-08:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/newsensor_bar_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/newsensor_bar.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # STEPS, TARGETS, GRAPHS, SEEDS: ALL carries them
  evost)   name=${JOB_NAME:-ev_$DATASET}; extra=(--time=${TIME:-08:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/evost_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/evost.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # STEPS, YEARS, SEEDS, TARGETS, EVAL_SEEDS, STUDIES, MAX_EPOCHS, MAX_WINDOWS, WORKERS: ALL carries them
  sgp)     name=${JOB_NAME:-sgp_$DATASET}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/sgp_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/sgp.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # SETTINGS, SPLITS, SEEDS, FORMS, EPOCHS, MAX_ROWS: ALL carries them
  infobatch) name=${JOB_NAME:-ib_$DATASET}; extra=(--time=${TIME:-08:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/infobatch_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/infobatch.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # RUNS, CIFAR_EPOCHS, MAX_BATCHES: ALL carries them
  fmteacher) name=ft_$DATASET; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/fmteacher_teacher_${DATASET}_%j.log"); script=pilot/fmteacher_teacher.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # STRIDE: ALL carries it
  fmstudent) name=${JOB_NAME:-fs_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/fmteacher_student_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmteacher_student.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # ARMS and SEEDS are space lists: ALL carries them
  fmneural) name=${JOB_NAME:-fn_$DATASET}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/fmroute_neural_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmroute_neural.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # FOLDS, FORMS and SEEDS: ALL carries them
  localfit) name=${JOB_NAME:-localfit}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/localfit_${JOB_NAME:-stid}_%j.log"); script=pilot/localfit_stid.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, DAYS and SEEDS are space lists: ALL carries them
  localembed) name=${JOB_NAME:-localembed}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/localfit_${JOB_NAME:-embed}_%j.log"); script=pilot/localfit_embed.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, DAYS and SEEDS are space lists: ALL carries them
  fmbudget) name=${JOB_NAME:-fb_$DATASET}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/fmroute_budget_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmroute_budget.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DAYS and SEEDS: ALL carries them
  flexstbudget) name=${JOB_NAME:-fxb_${CITY:?CITY is required}}; extra=(--time=${TIME:-02:00:00} --output="$NAS_ROOT/logs/flexst_budget_${CITY}_%j.log"); script=pilot/flexst_budget.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # CITY, DAYS, SEEDS: ALL carries them
  flexst)  name=${JOB_NAME:-fx_${MODE:-pretrain}}; extra=(--time=${TIME:-03:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/flexst_${JOB_NAME:-${MODE:-pretrain}}_%j.log"); script=pilot/flexst.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # MODE, TRAIN, TEST, INPUT, EPOCHS, NUM_DAYS, MODEL, SEED, OUT_SUB, KEEP: ALL carries them
  fmflow)  name=${JOB_NAME:-fl_$DATASET}; extra=(--time=${TIME:-04:00:00} --output="$NAS_ROOT/logs/fmroute_flow_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmroute_flow.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DAYS, FOLD_DAYS, FOLDS, FORMS and SEEDS: ALL carries them
  fmlong)  name=${JOB_NAME:-fi_$DATASET}; extra=(--time=${TIME:-06:00:00} --output="$NAS_ROOT/logs/fmroute_long_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmroute_long.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DAYS and SEEDS: ALL carries them
  fmcross) name=${JOB_NAME:-fc_${STEP:?STEP is required}}; extra=(--time=${TIME:-04:00:00} --output="$NAS_ROOT/logs/fmroute_cross_${JOB_NAME:-$STEP}_%j.log"); script=pilot/fmroute_cross.sbatch ;;   # DATASETS, DAYS, SEEDS and SEED: ALL carries them
  fmtune)  name=${JOB_NAME:-ft_${STEP:?STEP is required}}; extra=(--time=${TIME:-04:00:00} --output="$NAS_ROOT/logs/fmtune_${JOB_NAME:-$STEP}_%j.log"); script=pilot/fmtune.sbatch ;;   # ARM, PAIRS, RATES, TARGETS and SEEDS: ALL carries them
  fmshort) name=${JOB_NAME:-fh_${STEP:?STEP is required}}; extra=(--time=${TIME:-04:00:00} --output="$NAS_ROOT/logs/fmshort_${JOB_NAME:-$STEP}_%j.log"); script=pilot/fmshort.sbatch ;;   # PARTS, ARM, PAIRS, RATES, TARGETS and SEEDS: ALL carries them
  fmyearly) : "${STEP:?STEP is required}"; name=${JOB_NAME:-fy_${STEP// /_}}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/fmyearly_${JOB_NAME:-${STEP// /_}}_%j.log"); script=pilot/fmyearly.sbatch ;;   # LABELS, DISTRICTS, LENGTHS, SEEDS and HISTORY: ALL carries them
  ctxwriter) : "${STEP:?STEP is required}"; : "${PERIODS:?PERIODS is required}"; name=${JOB_NAME:-cw}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/ctxwriter_${name}_%j.log"); script=pilot/ctxwriter.sbatch ;;   # STEP and PERIODS are space lists: ALL carries them
  learnedborrow) name=${JOB_NAME:-learnedborrow}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/learnedborrow_${name}_%j.log"); script=pilot/learnedborrow.sbatch; : "${STEP:?STEP is required}" ;;   # STEP is a space list: ALL carries it
  crossdistill) name=${JOB_NAME:-cd_${STEP:?STEP is required}}; extra=(--time=${TIME:-06:00:00} --output="$NAS_ROOT/logs/crossdistill_${name}_%j.log"); script=pilot/crossdistill.sbatch ;;   # STEP is a space list: ALL carries it
  fmbudgetsel) name=${JOB_NAME:-fs_$DATASET}; extra=(--time=${TIME:-03:00:00} --output="$NAS_ROOT/logs/fmroute_budget_neural_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/fmroute_budget_neural.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # DAYS, FOLDS, FORMS and SEEDS: ALL carries them
  stdmae)  [ "$ROOT" = results/stzero/pems04_h12 ] && ROOT=results/inputlength
           name=${JOB_NAME:-sm}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/inputlength_${JOB_NAME:-sm}_%j.log"); script=pilot/stdmae.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, ARMS, SEEDS and STD_EPOCHS: ALL carries them
  inputlength) [ "$ROOT" = results/stzero/pems04_h12 ] && ROOT=results/inputlength
           name=${JOB_NAME:-il}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/inputlength_${JOB_NAME:-il}_%j.log"); script=pilot/inputlength.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # DATASETS, LENGTHS and SEEDS are space lists: ALL carries them
  largestid) name=${JOB_NAME:-ls_$DATASET}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/sensorsample_stid_${JOB_NAME:-$DATASET}_%j.log"); script=pilot/sensorsample_stid.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,DATASET=$DATASET" ;;   # SEEDS is a space list: ALL carries it
  citytraffic) name=${JOB_NAME:-ct_${ARM:?ARM is required}_${TARGET:-m_speed}}; extra=(--time=${TIME:-08:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/citytraffic_${JOB_NAME:-${ARM}_${TARGET:-m_speed}}_%j.log"); script=pilot/citytraffic.sbatch ;;   # ARM, TARGET, SEED, BUDGET and CKPT: ALL carries them
  largecost) name=${JOB_NAME:-lc_probe}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/largecost_${JOB_NAME:-probe}_%j.log"); script=pilot/largecost_probe.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # RUNS is a space list: ALL carries it
  patchstg) name=${JOB_NAME:-lc_patchstg}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/largecost_${JOB_NAME:-patchstg}_%j.log"); script=pilot/largecost_patchstg.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;
  stkopt)  name=${JOB_NAME:-sk_${STEP:-search}_${ARM:-scratch}_$DATASET}; extra=(--time=${TIME:-08:00:00} ${MEM:+--mem=$MEM} --output="$NAS_ROOT/logs/stkopt_${JOB_NAME:-${STEP:-search}_${ARM:-scratch}_$DATASET}_%j.log"); script=pilot/stkopt.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT,CITY=$DATASET" ;;   # STEP, ARM, SEED, BRACKETS, SECONDS_CAP, PRIOR, RUNS, SEEDS, STOP_AFTER: ALL carries them
  distilts) name=${JOB_NAME:-distilts}; extra=(--time=${TIME:-08:00:00} --output="$NAS_ROOT/logs/distilts_${JOB_NAME:-etth1}_%j.log"); script=pilot/distilts.sbatch
           common[-1]="--export=ALL,ROOT=$ROOT" ;;   # SETTINGS, ALPHAS, SEEDS, LIMIT_EPOCHS are space lists or values: ALL carries them
  *) echo "unknown mode $mode (agentnas | ctxwriter | learnedborrow | fmyearly | crossdistill | citytraffic | fmshort | fmtune | fmcross | fmcontext | fmlong | fmflow | flexstbudget | fmprior | fmresid | stkopt | newsensorbar | sgneural | localfit | localembed | seriesgroup | flexst | fmbudgetsel | fmbudget | fmneural | weightmerge | weightjoint | weightrule | weightbudget | patchstg | largecost | largestid | distilts | fmteacher | fmstudent | tsnn | tsnnforms | infobatch | sgp | evost | autoctspp | compactst | opencity | calibours | calibparts | train | trainone | spatial | proxies | basicts | ablation | gwnetablation | linear | sgtrain | chronos)"; exit 1 ;;
esac
if [ "$mode" = basicts ] || [ "$mode" = ablation ] || [ "$mode" = gwnetablation ] || [ "$mode" = calibparts ]; then
  if [ ! -d "$NAS_ROOT/BasicTS/datasets/$(tr a-z A-Z <<<"$DATASET" | sed "s/METRLA/METR-LA/;s/PEMSBAY/PEMS-BAY/")" ]; then echo "refusing: BasicTS dataset folder for $DATASET missing (run its scripts/data_preparation script)"; exit 1; fi
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
elif [ "$mode" = streetcities ]; then
  if [ ! -s "$NAS_ROOT/BasicTS/datasets/$(tr a-z A-Z <<<"$DATASET")/data.dat" ]; then echo "refusing: BasicTS/datasets/$(tr a-z A-Z <<<"$DATASET")/data.dat is missing (pilot.streetcities_data)"; exit 1; fi
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing (pilot/basicts_setup.sh)"; exit 1; fi
elif [ "$mode" = streetchronos ]; then
  if [ ! -s "$NAS_ROOT/BasicTS/datasets/$(tr a-z A-Z <<<"$DATASET")/data.dat" ]; then echo "refusing: BasicTS/datasets/$(tr a-z A-Z <<<"$DATASET")/data.dat is missing (pilot.streetcities_data)"; exit 1; fi
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = sgneural ]; then
  if [ ! -s "$ROOT/train_dump/full/seed0/forecast_test.npy" ]; then echo "refusing: $ROOT/train_dump has no forecast dump of the full model"; exit 1; fi
elif [ "$mode" = sgtrain ]; then
  if [ ! -s "$ROOT/${RUNS:-runs_main.txt}" ]; then echo "refusing: $ROOT/${RUNS:-runs_main.txt} missing or empty (python -m pilot.spatialgate_root prepare)"; exit 1; fi
elif [ "$mode" = chronos ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = fmprior ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  if [ -z "${RUNS:-}" ]; then echo "refusing: RUNS is empty (pilot/fmprior.sbatch)"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = fmresid ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  if [ ! -x "$HOME/basicts-venv/bin/python" ] || [ ! -d "$NAS_ROOT/BasicTS/baselines/STID" ]; then echo "refusing: the BasicTS venv or tree is missing"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = fmcontext ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  if [ -z "${CELLS:-}" ] && [ -z "${READ:-}" ]; then echo "refusing: CELLS is empty"; exit 1; fi
elif [ "$mode" = seriesgroup ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  if [ ! -s "$ROOT/data/groups.npz" ]; then echo "refusing: $ROOT/data/groups.npz missing (python -m pilot.seriesgroup groups)"; exit 1; fi
elif [ "$mode" = citytraffic ]; then
  if [ ! -s "$NAS_ROOT/urban-traffic-benchmark/run_single_experiment.py" ] || [ ! -x "${CITYTRAFFIC_VENV:-$HOME/citytraffic-venv}/bin/python" ]; then echo "refusing: the release or its venv is missing (pilot/citytraffic_setup.sh)"; exit 1; fi
  if [ ! -e "$NAS_ROOT/urban-traffic-benchmark/data/city_traffic_${TARGET:-m_speed}.npz" ]; then echo "refusing: data/city_traffic_${TARGET:-m_speed}.npz is missing (pilot/citytraffic_setup.sh)"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = distilts ]; then
  if [ ! -s "$NAS_ROOT/DistilTS/run.py" ] || [ ! -s "$NAS_ROOT/TimeMoE-50M/config.json" ] || [ ! -x "${DISTILTS_VENV:-$HOME/distilts-venv}/bin/python" ]; then echo "refusing: the upstream tree, the teacher weights or the venv is missing (pilot/distilts_setup.sh)"; exit 1; fi
elif [ "$mode" = fmteacher ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = localfit ] || [ "$mode" = localembed ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  for d in ${DATASETS:-PEMS04 PEMS08} $([[ " ${REGS:-} " == *" shared "* ]] && echo ${SOURCES:-PEMS03 PEMS04 PEMS07}); do if [ ! -s "$NAS_ROOT/BasicTS/datasets/$d/data.dat" ]; then echo "refusing: BasicTS dataset folder $d missing"; exit 1; fi; done
  mkdir -p "$ROOT"
elif [ "$mode" = largecost ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ ! -s "$NAS_ROOT/FaST/main-master/datasets/CA/his.npz" ]; then echo "refusing: the FaST tree or its CA data is missing (python -m pilot.largecost_data)"; exit 1; fi
elif [ "$mode" = patchstg ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ ! -s "$NAS_ROOT/PatchSTG/main.py" ] || [ ! -e "$NAS_ROOT/PatchSTG/data/CA/flowca.npz" ]; then echo "refusing: the PatchSTG tree or data/CA/flowca.npz is missing"; exit 1; fi
elif [ "$mode" = stdmae ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  for d in ${DATASETS:-PEMS08}; do if [ ! -s "$NAS_ROOT/BasicTS/datasets/$d/data.dat" ] || ! ls "$NAS_ROOT/STD-MAE/mask_save/TMAE_${d}_"*.pt >/dev/null 2>&1; then echo "refusing: BasicTS/datasets/$d/data.dat or the released encoders of $d are missing"; exit 1; fi; done
elif [ "$mode" = inputlength ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  for d in ${DATASETS:-PEMS04 PEMS08} $([[ " ${REGS:-} " == *" shared "* ]] && echo ${SOURCES:-PEMS03 PEMS04 PEMS07}); do if [ ! -s "$NAS_ROOT/BasicTS/datasets/$d/data.dat" ]; then echo "refusing: BasicTS/datasets/$d/data.dat is missing"; exit 1; fi; done
elif [ "$mode" = largestid ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ ! -s "$NAS_ROOT/BasicTS/datasets/$(tr a-z A-Z <<<"$DATASET")/data.dat" ]; then echo "refusing: the BasicTS dataset folder of $DATASET is missing (python -m pilot.sensorsample_data --write)"; exit 1; fi
elif [ "$mode" = flexstbudget ]; then
  if [ ! -s "$NAS_ROOT/FlexST/log/model_weights/FlexST/pretrain_12/FlexST_best.pth" ]; then echo "refusing: the pre-trained weights are missing (pilot/flexst.sbatch with KEEP=1)"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = flexst ]; then
  if [ ! -s "$NAS_ROOT/FlexST/data/sd/sd.npz" ] || [ ! -s "$NAS_ROOT/FlexST/data/data/pems08.dat" ]; then echo "refusing: the upstream tree or its data files are missing (pilot/flexst_setup.sh, pilot.flexst_data)"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = fmlong ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ "$ROOT" != "results/fmroute/${DATASET}_in288_out12" ]; then echo "refusing: the root of fmlong is results/fmroute/${DATASET}_in288_out12"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = fmcross ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ] || [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: ~/basicts-venv or the chronos venv is missing"; exit 1; fi
  if [ ! -s results/fmroute/compare/LONG_INPUT.json ]; then echo "refusing: results/fmroute/compare/LONG_INPUT.json is missing (python -m pilot.fmroute_long table)"; exit 1; fi
  mkdir -p results/fmroute/crosscity_in288_out12
elif [ "$mode" = fmtune ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ] || [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: ~/basicts-venv or the chronos venv is missing"; exit 1; fi
  if [ ! -s results/fmroute/compare/LONG_INPUT.json ]; then echo "refusing: results/fmroute/compare/LONG_INPUT.json is missing (python -m pilot.fmroute_long table)"; exit 1; fi
  mkdir -p results/fmtune/crosscity_out12
elif [ "$mode" = fmyearly ]; then
  if [ ! -x "${CHRONOS3_VENV:-$HOME/chronos3-venv}/bin/python" ]; then echo "refusing: the venv with chronos-forecasting 3 is missing (CHRONOS3_VENV)"; exit 1; fi
  if [ ! -s "$NAS_ROOT/EvoXXLTraffic/benchmark_release/formal_run_relocated.py" ]; then echo "refusing: the release of EvoXXLTraffic is missing (pilot/fmyearly_setup.sh)"; exit 1; fi
  for d in ${DISTRICTS:-pems05 pems06}; do if [ ! -d "results/fmyearly/${d}_h12/refit" ]; then echo "refusing: the prepared runs of $d are missing (pilot/fmyearly_setup.sh)"; exit 1; fi; done
  mkdir -p results/fmyearly/compare
elif [ "$mode" = learnedborrow ]; then
  if [ ! -x "${CHRONOS3_VENV:-$HOME/chronos3-venv}/bin/python" ]; then echo "refusing: the venv with chronos-forecasting 3 is missing (CHRONOS3_VENV)"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  for f in PEMS03 PEMS04 PEMS07 PEMS08 METR-LA PEMS-BAY CHENGDU SHENZHEN; do if [ ! -s "$(dirname "$NAS_ROOT")/all_datasets/PEMS/$f.npz" ]; then echo "refusing: $f.npz is missing under all_datasets/PEMS"; exit 1; fi; done
  mkdir -p results/learnedborrow/crosscity_h12
elif [ "$mode" = ctxwriter ]; then
  if [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: the chronos venv is missing"; exit 1; fi
  if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--chronos-2" ]; then echo "refusing: the weights of amazon/chronos-2 are missing under hf/"; exit 1; fi
  mkdir -p results/ctxwriter
elif [ "$mode" = crossdistill ]; then
  if [ ! -x "${CHRONOS3_VENV:-$HOME/chronos3-venv}/bin/python" ]; then echo "refusing: the venv with chronos-forecasting 3 is missing (CHRONOS3_VENV)"; exit 1; fi
  for m in chronos-2 chronos-3-tiny chronos-3-small; do if [ ! -d "${HF_HOME:-$(dirname "$NAS_ROOT")/hf}/hub/models--amazon--$m" ]; then echo "refusing: the weights of amazon/$m are missing under hf/"; exit 1; fi; done
  for f in PEMS03 PEMS04 PEMS07 PEMS08 METR-LA PEMS-BAY; do if [ ! -s "$(dirname "$NAS_ROOT")/all_datasets/PEMS/$f.npz" ]; then echo "refusing: $f.npz is missing under all_datasets/PEMS"; exit 1; fi; done
  mkdir -p results/crossdistill/crosscity_out12
elif [ "$mode" = fmshort ]; then
  if [ ! -x "${CHRONOS3_VENV:-$HOME/chronos3-venv}/bin/python" ]; then echo "refusing: the venv with chronos-forecasting 3 is missing (CHRONOS3_VENV)"; exit 1; fi
  if [ ! -d results/fmtune/crosscity_out12/final ]; then echo "refusing: results/fmtune/crosscity_out12 is missing, this root reads its models and forecasts"; exit 1; fi
  mkdir -p results/fmshort/crosscity_out12
elif [ "$mode" = fmflow ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ] || [ ! -x "${CHRONOS_VENV:-$HOME/chronos-venv}/bin/python" ]; then echo "refusing: ~/basicts-venv or the chronos venv is missing"; exit 1; fi
  if [ ! -d "$NAS_ROOT/BasicTS/datasets" ]; then echo "refusing: the BasicTS tree is missing"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = fmbudgetsel ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ ! -s "results/fmteacher/${DATASET}_in12_out12/teacher/soft_train.npy" ] || [ ! -s "$ROOT/stid/forecast_stop_days30_seed0.npy" ]; then echo "refusing: the stored forecasts of Chronos-2 or of STID of the budget are missing"; exit 1; fi
elif [ "$mode" = fmbudget ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
elif [ "$mode" = fmneural ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ ! -s "results/fmteacher/${DATASET}_in12_out12/teacher/soft_train.npy" ] || [ ! -s "$ROOT/stid/forecast_val_seed0.npy" ]; then echo "refusing: the stored forecasts of Chronos-2 or of STID are missing"; exit 1; fi
elif [ "$mode" = fmstudent ]; then
  if [ ! -x "$HOME/basicts-venv/bin/python" ]; then echo "refusing: ~/basicts-venv missing"; exit 1; fi
  if [ ! -s "$ROOT/teacher/soft_train.npy" ]; then echo "refusing: $ROOT/teacher/soft_train.npy is missing (pilot/submit.sh fmteacher, then pull-results)"; exit 1; fi
elif [ "$mode" = autoctspp ]; then
  if [ ! -s "$NAS_ROOT/AutoCTS_plusplus/NAS_Net/AHC/AHC_param/AHC_0.pth" ]; then echo "refusing: the upstream tree is missing (pilot/autoctspp_setup.sh)"; exit 1; fi
elif [ "$mode" = weightmerge ] || [ "$mode" = weightbudget ] || [ "$mode" = weightjoint ] || [ "$mode" = weightrule ]; then
  if [ ! -s "$NAS_ROOT/CompactST/checkpoint/stmixer.pt" ]; then echo "refusing: the upstream tree is missing (pilot/compactst_setup.sh)"; exit 1; fi
elif [ "$mode" = compactst ]; then
  if [ ! -s "$NAS_ROOT/CompactST/checkpoint/stmixer.pt" ]; then echo "refusing: the upstream tree is missing (pilot/compactst_setup.sh)"; exit 1; fi
  [ -n "${DATASETS:-}" ] || if ! ls "$(dirname "$NAS_ROOT")"/all_datasets/compactst/data/"$(sed "s/chengdu/chengdu_traffic/;s/shenzhen/shenzhen_traffic/" <<<"$DATASET")".dat >/dev/null 2>&1; then echo "refusing: the dataset file of $DATASET is missing (python -m pilot.compactst_data --city $DATASET)"; exit 1; fi
elif [ "$mode" = newsensorbar ]; then
  if [ ! -s "$NAS_ROOT/MoGERNN/main.py" ] || [ ! -x "${MOGERNN_VENV:-$HOME/mogernn-venv}/bin/python" ]; then echo "refusing: the released tree of MoGERNN or its venv is missing"; exit 1; fi
elif [ "$mode" = evost ]; then
  if [ ! -s "$NAS_ROOT/EvoST/main.py" ] || [ ! -x "${EVOST_VENV:-$HOME/evost-venv}/bin/python" ]; then echo "refusing: the upstream tree or its venv is missing (pilot/evost_setup.sh)"; exit 1; fi
  if [ ! -e "$(dirname "$NAS_ROOT")/all_datasets/evoxxl/$DATASET/RawData" ]; then echo "refusing: the files of $DATASET are missing (pilot/evost_setup.sh)"; exit 1; fi
elif [ "$mode" = stkopt ]; then
  case "$DATASET" in metrla|pemsbay|largestsd) ;; *) echo "refusing: stkopt runs metrla, pemsbay or largestsd"; exit 1 ;; esac
  case "${STEP:-search}" in
    stid|stidgrid|stidfinal) if [ ! -s "$ROOT/data/split.npz" ]; then echo "refusing: $ROOT/data/split.npz is missing (STEP=export first)"; exit 1; fi ;;
    *) if [ ! -s "${STKOPT_SIF:-$HOME/scratch/stkopt/sif/tf1.sif}" ] || [ ! -f "$NAS_ROOT/stkopt-deps/.done" ] || [ ! -d "$NAS_ROOT/UCTB/UCTB" ]; then echo "refusing: the container, the packages or UCTB is missing (bash pilot/stkopt_setup.sh)"; exit 1; fi ;;
  esac
  if [ "${STEP:-search}" = final ] && [ -z "${RUNS:-}" ]; then echo "refusing: RUNS is empty (pilot/stkopt.sbatch)"; exit 1; fi
  if [ "${STEP:-search}" = stidfinal ] && { [ -z "${CFG:-}" ] || [ -z "${LABEL:-}" ]; }; then echo "refusing: CFG or LABEL is empty (pilot/stkopt.sbatch)"; exit 1; fi
  if [ "${TRANSFER:-}" = meta ] && [ -z "${PRIOR:-}" ]; then echo "refusing: TRANSFER=meta needs PRIOR"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = infobatch ]; then
  if [ -z "${RUNS:-}" ]; then echo "refusing: RUNS is empty (pilot/infobatch.sbatch)"; exit 1; fi
  if [ ! -s "$NAS_ROOT/InfoBatch/infobatch/infobatch.py" ] || [ ! -s "$NAS_ROOT/LargeST/src/base/engine.py" ]; then echo "refusing: an upstream tree is missing (pilot/infobatch_setup.sh)"; exit 1; fi
  case "$DATASET" in cifar100) f=cifar100/cifar-100-python/train ;; sd) f=largest_sd/2019/his.npz ;; *) echo "refusing: infobatch runs cifar100 or sd"; exit 1 ;; esac
  if [ ! -s "$(dirname "$NAS_ROOT")/all_datasets/$f" ]; then echo "refusing: $f is missing under all_datasets (pilot/infobatch_setup.sh)"; exit 1; fi
elif [ "$mode" = sgp ]; then
  case "$DATASET" in metrla) f=METR-LA.h5 ;; pemsbay) f=PEMS-BAY.h5 ;; *) echo "refusing: sgp runs metrla or pemsbay"; exit 1 ;; esac
  if [ ! -s "$(dirname "$NAS_ROOT")/all_datasets/PEMS/$f" ]; then echo "refusing: $f is missing under all_datasets/PEMS (pilot/sgp_setup.sh)"; exit 1; fi
elif [ "$mode" = agentnas ]; then
  if [ ! -d "$NAS_ROOT/AgentNAS/src/agentnas" ] || [ ! -x "${AGENTNAS_VENV:-$HOME/agentnas-venv}/bin/agentnas" ]; then echo "refusing: the upstream tree or its venv is missing (pilot/agentnas_setup.sh)"; exit 1; fi
  if [ "$(stat -c %a "${AGENTNAS_KEY:-$HOME/.anthropic.env}" 2>/dev/null)" != 600 ]; then echo "refusing: the key file is missing or its mode is not 600 (AGENTNAS_KEY, default ~/.anthropic.env)"; exit 1; fi
  if [ -z "${MAX_DOLLARS:-}" ]; then echo "refusing: MAX_DOLLARS is empty (the cap on the LLM cost of the job)"; exit 1; fi
  mkdir -p "$ROOT"
elif [ "$mode" = tsnn ] || [ "$mode" = tsnnforms ]; then
  if [ ! -s "$NAS_ROOT/TSNN_release/layers.py" ]; then echo "refusing: the upstream tree is missing (pilot/tsnn_setup.sh)"; exit 1; fi
  for d in ${DATASETS:-$DATASET}; do if [ ! -s "$NAS_ROOT/BasicTS/datasets/$d/data.dat" ]; then echo "refusing: BasicTS/datasets/$d/data.dat is missing"; exit 1; fi; done
elif [ "$mode" = opencity ]; then
  if [ ! -s "$NAS_ROOT/OpenCity/model_weights/OpenCity/OpenCity-mini.pth" ]; then echo "refusing: the upstream tree is missing (pilot/opencity_setup.sh)"; exit 1; fi
elif [ "$mode" = calibours ]; then
  if [ -n "${ARCH_FILE:-}" ]; then
    if [ ! -s "$ARCH_FILE" ]; then echo "refusing: $ARCH_FILE missing or empty"; exit 1; fi
    if [ ! -s "$ROOT/data/${DATASET}_adj.npy" ]; then echo "refusing: $ROOT/data/${DATASET}_adj.npy missing"; exit 1; fi
  elif ! grep -q '"stid_trueclock"' "$ROOT/archs.jsonl" 2>/dev/null; then echo "refusing: $ROOT/archs.jsonl has no record stid_trueclock"; exit 1; fi
elif [ "$mode" != linear ]; then
  if [ ! -s "$ROOT/archs.jsonl" ]; then echo "refusing: $ROOT/archs.jsonl missing or empty"; exit 1; fi
  if [ ! -s "$ROOT/data/${DATASET}_probe_batch.pt" ]; then echo "refusing: $ROOT/data/${DATASET}_probe_batch.pt missing (python -m pilot.data --save-probe-batch --root $ROOT)"; exit 1; fi
  if [ ! -s "$ROOT/data/${DATASET}_adj.npy" ]; then echo "refusing: $ROOT/data/${DATASET}_adj.npy missing (python -m pilot.adjacency --root $ROOT)"; exit 1; fi
fi
n=$(squeue -u "$USER" -h --name="$name" | wc -l)
if [ "$n" -ge 1 ]; then echo "refusing: a $name job is already queued/running ($n) for $USER"; exit 1; fi
if [ -n "${AFTER:-}" ]; then
  extra+=(--dependency="afterany:$AFTER")
  n_all=$(squeue -u "$USER" -h -t RUNNING | wc -l)
else
  n_all=$(squeue -u "$USER" -h | wc -l)
fi
CAP=${CAP:-5}
if [ "$n_all" -ge "$CAP" ]; then echo "refusing: $n_all jobs already queued/running for $USER (cap $CAP)"; exit 1; fi
mkdir -p "$NAS_ROOT/logs"
[ "${TEST_ONLY:-0}" = 1 ] && extra+=(--test-only)
echo "submitting $mode for ROOT=$ROOT DATASET=$DATASET HORIZON=$HORIZON on ${CC_CLUSTER:-unknown cluster}: ${res[*]}${TEST_ONLY:+ (test only)}"
sbatch "${common[@]}" "${extra[@]}" --job-name="$name" "$script"
