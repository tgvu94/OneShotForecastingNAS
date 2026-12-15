# STID under the stock BasicTS pipeline on a budget of days of data (Survey/experiments/fmroute-plan.md, Section 11).
# The job script pilot/fmroute_budget.sbatch copies this file to $NAS_ROOT/BasicTS/baselines/STID/budget_days.py.
#   BUDGET_DATASET  METR-LA | PEMS-BAY     BUDGET_DAYS  days of data (288 rows per day)     BUDGET_SEED  default 0
# The budget is the first 288 * BUDGET_DAYS rows of the record.  Training windows: every row of the window is inside the first
# four fifths of the budget.  Early-stop windows (the mode valid): the 12 target rows are inside the last fifth.  The scaler
# reads the first four fifths.  No row after the budget is read before the test part; pilot/basicts_forecast.py --budget-days
# writes the forecasts.
#   BUDGET_FOLD  -1 (default: no held-out block) or the block of BUDGET_FOLDS (default 5) blocks of the first four fifths that
#   the training does not read (Section 11.9 of the plan); a training window that touches the block leaves.
#   BUDGET_FOLD_RULE  window (default: no row of a training window is inside the block) or target (no target row is).
#   BUDGET_INPUT  input steps (default: the stock 12); the checkpoint folder of another length starts with in<length>_.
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

DATA_NAME = os.environ.get('BUDGET_DATASET', 'METR-LA')
DAYS = int(os.environ.get('BUDGET_DAYS', '7'))
SEED = int(os.environ.get('BUDGET_SEED', '0'))
ROWS = 288 * DAYS                                                # rows of the budget
FIT_ROWS = int(ROWS * 0.8)                                       # rows of the training windows and of the scaler
FOLD, FOLDS = int(os.environ.get('BUDGET_FOLD', '-1')), int(os.environ.get('BUDGET_FOLDS', '5'))
FOLD_RULE = os.environ.get('BUDGET_FOLD_RULE', 'window')

regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
NUM_STEPS, NUM_NODES = desc['shape'][0], desc['shape'][1]
INPUT_LEN, OUTPUT_LEN = int(os.environ.get('BUDGET_INPUT', regular_settings['INPUT_LEN'])), regular_settings['OUTPUT_LEN']
TAG = '' if INPUT_LEN == regular_settings['INPUT_LEN'] else f'in{INPUT_LEN}_'
WORKERS = 4 if TAG else 0
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NULL_VAL = regular_settings['NULL_VAL']
NUM_EPOCHS = 100


class BudgetDataset(TimeSeriesForecastingDataset):
    """The stock dataset; the modes train and valid read windows of the first `rows` rows of the record only."""

    def __init__(self, dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap=False, overlap=False,
                 logger=None, rows=0, fit_rows=0, fold=-1, folds=5, fold_rule='window'):
        super().__init__(dataset_name, train_val_test_ratio, 'test' if mode == 'test' else 'train', input_len, output_len, memmap, overlap, logger)
        self.keep = None
        if mode != 'test':
            assert rows <= len(self.data), 'the budget is longer than the training part'
            i = np.arange(rows - input_len - output_len + 1)
            self.keep = i[i + input_len + output_len <= fit_rows] if mode == 'train' else i[i + input_len >= fit_rows]
            if mode == 'train' and fold >= 0:
                edges = np.linspace(0, fit_rows, folds + 1).astype(int)
                b0, b1 = int(edges[fold]), int(edges[fold + 1])
                self.keep = self.keep[(self.keep + input_len + output_len <= b0) | (self.keep + (input_len if fold_rule == 'target' else 0) >= b1)]

    def __len__(self):
        return len(self.keep) if self.keep is not None else super().__len__()

    def __getitem__(self, index):
        return super().__getitem__(int(self.keep[index]) if self.keep is not None else index)


CFG = EasyDict()
CFG.DESCRIPTION = f'STID on the first {DAYS} days of {DATA_NAME}, seed {SEED}'
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = BudgetDataset
CFG.DATASET.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
                              'input_len': INPUT_LEN, 'output_len': OUTPUT_LEN, 'rows': ROWS, 'fit_rows': FIT_ROWS, 'fold': FOLD, 'folds': FOLDS, 'fold_rule': FOLD_RULE})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_ratio': (FIT_ROWS + 0.5) / NUM_STEPS,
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
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'STID_budget', DATA_NAME, TAG + (f'days{DAYS}_s{SEED}' if FOLD < 0 else f"days{DAYS}_fold{FOLD}of{FOLDS}{'target' if FOLD_RULE == 'target' else ''}_s{SEED}"))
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
CFG.TRAIN.DATA.NUM_WORKERS = WORKERS

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64
CFG.VAL.DATA.NUM_WORKERS = WORKERS

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = NUM_EPOCHS                                   # the runner needs a test loader; no output of this plan reads its log line
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64
CFG.TEST.DATA.NUM_WORKERS = WORKERS

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
