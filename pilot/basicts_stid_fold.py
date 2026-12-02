# STID under the stock BasicTS pipeline, with one block of the training part held out (Survey/experiments/fmroute-plan.md,
# Section 10.11).  The job script pilot/fmroute_neural.sbatch copies this file to $NAS_ROOT/BasicTS/baselines/STID/fold_out.py.
#   FOLD_DATASET  METR-LA | PEMS-BAY     FOLD_K  count of blocks (default 5)     FOLD_INDEX  the held-out block     FOLD_SEED  default 0
# The training part is cut into FOLD_K blocks of rows in time.  A training window (12 history rows, 12 target rows) that touches
# the held-out block leaves the training set.  The validation part, the scaler and every other setting are the stock ones of
# baselines/STID/<DATASET>.py; pilot/basicts_forecast.py --folds writes the forecasts of the held-out block.
import os
import sys

import numpy as np
from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + '/../../..'))

from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings, load_dataset_desc

from .arch import STID

DATA_NAME = os.environ.get('FOLD_DATASET', 'METR-LA')
K = int(os.environ.get('FOLD_K', '5'))
INDEX = int(os.environ.get('FOLD_INDEX', '0'))
SEED = int(os.environ.get('FOLD_SEED', '0'))
assert 0 <= INDEX < K

regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
NUM_STEPS, NUM_NODES = desc['shape'][0], desc['shape'][1]
INPUT_LEN, OUTPUT_LEN = regular_settings['INPUT_LEN'], regular_settings['OUTPUT_LEN']
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NULL_VAL = regular_settings['NULL_VAL']
NUM_EPOCHS = 100


class FoldDataset(TimeSeriesForecastingDataset):
    """The stock dataset; in the mode train, the windows that touch block `fold` of `folds` leave."""

    def __init__(self, dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap=False, overlap=False,
                 logger=None, folds=5, fold=0):
        super().__init__(dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap, overlap, logger)
        self.keep = None
        if mode == 'train':
            edges = np.linspace(0, len(self.data), folds + 1).astype(int)
            b0, b1 = int(edges[fold]), int(edges[fold + 1])
            i = np.arange(len(self.data) - input_len - output_len + 1)
            self.keep = i[(i + input_len + output_len <= b0) | (i >= b1)]

    def __len__(self):
        return len(self.keep) if self.keep is not None else super().__len__()

    def __getitem__(self, index):
        return super().__getitem__(int(self.keep[index]) if self.keep is not None else index)


CFG = EasyDict()
CFG.DESCRIPTION = f'STID without block {INDEX} of {K} of the training part on {DATA_NAME}, seed {SEED}'
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = FoldDataset
CFG.DATASET.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
                              'input_len': INPUT_LEN, 'output_len': OUTPUT_LEN, 'folds': K, 'fold': INDEX})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_ratio': TRAIN_VAL_TEST_RATIO[0],
                             'norm_each_channel': regular_settings['NORM_EACH_CHANNEL'], 'rescale': regular_settings['RESCALE']})

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = 'STID'
CFG.MODEL.ARCH = STID
CFG.MODEL.PARAM = {
    "num_nodes": NUM_NODES, "input_len": INPUT_LEN, "input_dim": 3, "embed_dim": 32, "output_len": OUTPUT_LEN,
    "num_layer": 3, "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True,
    "temp_dim_tid": 32, "temp_dim_diw": 32, "time_of_day_size": 288, "day_of_week_size": 7,
}
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'STID_fold', DATA_NAME, f'fold{INDEX}of{K}_s{SEED}')
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {"lr": 0.002, "weight_decay": 0.0001}
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {"milestones": [1, 50, 80], "gamma": 0.5}
CFG.TRAIN.CLIP_GRAD_PARAM = {'max_norm': 5.0}
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = NUM_EPOCHS                                   # the runner needs a test loader; no output of this plan reads its log line
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
