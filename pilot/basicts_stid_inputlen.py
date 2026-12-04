# STID under the stock BasicTS pipeline with a longer input (Survey/experiments/inputlength-plan.md).
# The job script pilot/inputlength.sbatch copies this file to $NAS_ROOT/BasicTS/baselines/STID/input_length.py.
# It is the stock config baselines/STID/<DATASET>.py (BasicTS commit 9a10e45) with these values from the environment:
#   LEN_DATASET  PEMS04 | PEMS08 | ...      LEN_SEED  integer (default 0)      LEN_INPUT  count of input steps (default 288)
# Differences from the stock config, all forced by the long input:
#   overlap=True in the dataset: a window belongs to the part that holds its targets, so the validation and the test part keep
#     their targets at every input length (without it a window of 2,016 steps leaves 40 % of the test targets at PEMS04).
#     The test part then starts 11 targets before the test part of the 12-step setting; pilot.inputlength drops them.
#   the test batch size divides the count of test windows (the save function of this BasicTS commit writes a last partial
#     batch at a wrong offset); 4 loader workers; a test pass at the last epoch only (the job script scores the best checkpoint).
import os
import sys

from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + "/../../.."))

from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings, load_dataset_desc

from .arch import STID

DATA_NAME = os.environ.get("LEN_DATASET", "PEMS04")
SEED = int(os.environ.get("LEN_SEED", "0"))
INPUT_LEN = int(os.environ.get("LEN_INPUT", "288"))

regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
NUM_STEPS, NUM_NODES = desc["shape"][0], desc["shape"][1]
OUTPUT_LEN = regular_settings["OUTPUT_LEN"]
TRAIN_VAL_TEST_RATIO = regular_settings["TRAIN_VAL_TEST_RATIO"]
NULL_VAL = regular_settings["NULL_VAL"]
NUM_EPOCHS = 100
N_TEST = int(NUM_STEPS * TRAIN_VAL_TEST_RATIO[2]) - OUTPUT_LEN          # with overlap=True
TEST_BATCH = max(d for d in range(1, 65) if N_TEST % d == 0)
if TEST_BATCH < 8:
    TEST_BATCH = N_TEST

CFG = EasyDict()
CFG.DESCRIPTION = f"STID, stock config, {INPUT_LEN} input steps, on {DATA_NAME}, seed {SEED}"
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = TimeSeriesForecastingDataset
CFG.DATASET.PARAM = EasyDict({"dataset_name": DATA_NAME, "train_val_test_ratio": TRAIN_VAL_TEST_RATIO,
                              "input_len": INPUT_LEN, "output_len": OUTPUT_LEN, "overlap": True})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({"dataset_name": DATA_NAME, "train_ratio": TRAIN_VAL_TEST_RATIO[0],
                             "norm_each_channel": regular_settings["NORM_EACH_CHANNEL"], "rescale": regular_settings["RESCALE"]})

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = "STID"
CFG.MODEL.ARCH = STID
CFG.MODEL.PARAM = {
    "num_nodes": NUM_NODES, "input_len": INPUT_LEN, "input_dim": 3, "embed_dim": 32, "output_len": OUTPUT_LEN,
    "num_layer": 3, "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True,
    "temp_dim_tid": 32, "temp_dim_diw": 32, "time_of_day_size": 288, "day_of_week_size": 7,
}
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({"MAE": masked_mae, "MAPE": masked_mape, "RMSE": masked_rmse})
CFG.METRICS.TARGET = "MAE"
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join("checkpoints", "STID_inputlen", DATA_NAME, f"in{INPUT_LEN}_s{SEED}")
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {"lr": 0.002, "weight_decay": 0.0001}
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {"milestones": [1, 50, 80], "gamma": 0.5}
CFG.TRAIN.CLIP_GRAD_PARAM = {"max_norm": 5.0}
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True
CFG.TRAIN.DATA.NUM_WORKERS = 4

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64
CFG.VAL.DATA.NUM_WORKERS = 4

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = NUM_EPOCHS
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = TEST_BATCH
CFG.TEST.DATA.NUM_WORKERS = 4

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
