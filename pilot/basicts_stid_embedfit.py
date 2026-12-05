# STID under BasicTS for the fit of the sensor embedding table alone (Survey/experiments/localfit-plan.md, Section 7).
# The job script pilot/localfit_embed.sbatch copies this file to $NAS_ROOT/BasicTS/baselines/STID/embed_fit.py.
#   EMBED_DATASET  PEMS08 | PEMS04      EMBED_SEED  default 0
#   EMBED_DAYS     0 (default): STID on the full training part, the stock split and schedule (the shared weights of the oracle).
#                  b > 0: the weights of EMBED_BASE (a checkpoint of the run with EMBED_DAYS=0) are frozen, the table node_emb
#                  gets new random values and is the only weight that the training changes.  The budget is the first 288 * b
#                  rows of the record: training windows inside the first four fifths, early-stop windows with their 12 target
#                  rows inside the last fifth.  The scaler is the scaler of the frozen weights (the full training part).
import os
import sys

import numpy as np
import torch
from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + '/../../..'))

from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings, load_dataset_desc

from .arch import STID

DATA_NAME = os.environ.get('EMBED_DATASET', 'PEMS08')
DAYS = int(os.environ.get('EMBED_DAYS', '0'))
SEED = int(os.environ.get('EMBED_SEED', '0'))
BASE = os.environ.get('EMBED_BASE', '')
ROWS = 288 * DAYS
FIT_ROWS = int(ROWS * 0.8)

regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
NUM_STEPS, NUM_NODES = desc['shape'][0], desc['shape'][1]
INPUT_LEN, OUTPUT_LEN = regular_settings['INPUT_LEN'], regular_settings['OUTPUT_LEN']
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NULL_VAL = regular_settings['NULL_VAL']
NUM_EPOCHS = 300 if DAYS else 100


class BudgetDataset(TimeSeriesForecastingDataset):
    """The stock dataset; with rows > 0 the modes train and valid read windows of the first `rows` rows of the record only."""

    def __init__(self, dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap=False, overlap=False,
                 logger=None, rows=0, fit_rows=0):
        super().__init__(dataset_name, train_val_test_ratio, mode if (mode == 'test' or not rows) else 'train', input_len, output_len, memmap, overlap, logger)
        self.keep = None
        if mode != 'test' and rows:
            assert rows <= len(self.data), 'the budget is longer than the training part'
            i = np.arange(rows - input_len - output_len + 1)
            self.keep = i[i + input_len + output_len <= fit_rows] if mode == 'train' else i[i + input_len >= fit_rows]

    def __len__(self):
        return len(self.keep) if self.keep is not None else super().__len__()

    def __getitem__(self, index):
        return super().__getitem__(int(self.keep[index]) if self.keep is not None else index)


class STIDTable(STID):
    """STID; with a base checkpoint, every weight but node_emb comes from it and is frozen, and node_emb keeps its new random values."""

    def __init__(self, base='', **kw):
        super().__init__(**kw)
        if base:
            state = torch.load(base, map_location='cpu')
            state = state['model_state_dict'] if 'model_state_dict' in state else state
            state = {k: v for k, v in state.items() if k != 'node_emb'}
            missing, unexpected = self.load_state_dict(state, strict=False)
            assert list(missing) == ['node_emb'] and not unexpected, (missing, unexpected)
            for k, p in self.named_parameters():
                p.requires_grad = k == 'node_emb'


CFG = EasyDict()
CFG.DESCRIPTION = f'STID at {DATA_NAME}, seed {SEED}: ' + (f'the embedding table alone on the first {DAYS} days' if DAYS else 'the full training part')
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = BudgetDataset
CFG.DATASET.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
                              'input_len': INPUT_LEN, 'output_len': OUTPUT_LEN, 'rows': ROWS, 'fit_rows': FIT_ROWS})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_ratio': TRAIN_VAL_TEST_RATIO[0],
                             'norm_each_channel': regular_settings['NORM_EACH_CHANNEL'], 'rescale': regular_settings['RESCALE']})

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = 'STID'
CFG.MODEL.ARCH = STIDTable
CFG.MODEL.PARAM = {
    "num_nodes": NUM_NODES, "input_len": INPUT_LEN, "input_dim": 3, "embed_dim": 32, "output_len": OUTPUT_LEN,
    "num_layer": 3, "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True,
    "temp_dim_tid": 32, "temp_dim_diw": 32, "time_of_day_size": 288, "day_of_week_size": 7,
    "base": BASE if DAYS else '',
}
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'STID_embedfit', DATA_NAME, f'days{DAYS}_s{SEED}' if DAYS else f'full_s{SEED}')
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {"lr": 0.002, "weight_decay": 0.0001}
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {"milestones": [150, 250] if DAYS else [1, 50, 80], "gamma": 0.5}
CFG.TRAIN.CLIP_GRAD_PARAM = {'max_norm': 5.0}
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = NUM_EPOCHS
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
