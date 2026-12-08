# STID under the stock BasicTS pipeline on a budget of days, on top of the forecast of zero-shot Chronos-2
# (Survey/experiments/fmresid-plan.md).  The job script pilot/fmresid.sbatch copies this file to
# $NAS_ROOT/BasicTS/baselines/STID/resid_days.py.  Selected by environment variables, so that one config serves every run:
#   RESID_DATASET  METR-LA | PEMS-BAY        RESID_DAYS  days of data (288 rows per day)        RESID_SEED  default 0
#   RESID_ARM      stock   STID alone, the stock budget run (the Chronos-2 channel is in the sample and the model does not read it)
#                  add     forecast = Chronos-2 + STID(history); STID does not read the forecast of Chronos-2
#                  resid   forecast = Chronos-2 + STID(history, forecast of Chronos-2)   (the arm of the lines)
#   RESID_DIR      folder with rows_budget.npy, forecast_budget.npy, rows_test.npy, forecast_test.npy (pilot.fmresid rows and
#                  the Chronos-2 pass): the median forecast [windows, 12, sensors] at each first target row
#   RESID_EPOCHS   default 100 (a smoke test uses 2)
# The budget, the training windows, the early-stop windows and the scaler are those of pilot/basicts_stid_budget.py: the
# budget is the first 288 * RESID_DAYS rows; a training window lies inside the first four fifths; an early-stop window has its
# 12 target rows inside the last fifth; the scaler reads the first four fifths.  The forecast of Chronos-2 for a window reads
# the week before its first target row only, so no row after the budget is read before the test part.
# The forecast of Chronos-2 goes into the sample as channel 3 of the inputs, in the z-score of the scaler.  The loss is the
# stock masked MAE of the final forecast, so the arms add and resid learn the residual of Chronos-2.  The target gets the same channel 3,
# because the runner selects FORWARD_FEATURES of the target as well; nothing reads it there.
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

DATA_NAME = os.environ.get('RESID_DATASET', 'METR-LA')
DAYS = int(os.environ.get('RESID_DAYS', '7'))
SEED = int(os.environ.get('RESID_SEED', '0'))
ARM = os.environ.get('RESID_ARM', 'resid')
RESID_DIR = os.environ.get('RESID_DIR', '')
NUM_EPOCHS = int(os.environ.get('RESID_EPOCHS', '100'))
assert ARM in ('stock', 'add', 'resid'), ARM
assert RESID_DIR, 'RESID_DIR is not set'
ROWS = 288 * DAYS                                                # rows of the budget
FIT_ROWS = int(ROWS * 0.8)                                       # rows of the training windows and of the scaler

regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
NUM_STEPS, NUM_NODES = desc['shape'][0], desc['shape'][1]
INPUT_LEN, OUTPUT_LEN = regular_settings['INPUT_LEN'], regular_settings['OUTPUT_LEN']
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NULL_VAL = regular_settings['NULL_VAL']
NORM_EACH = regular_settings['NORM_EACH_CHANNEL']


def budget_scaler(data_name, fit_rows, norm_each):
    """The mean and the std of ZScoreScaler for train_ratio (fit_rows + 0.5) / rows, as numpy arrays."""
    d = load_dataset_desc(data_name)
    raw = np.memmap(f'datasets/{data_name}/data.dat', dtype='float32', mode='r', shape=tuple(d['shape']))
    tr = np.array(raw[:fit_rows, :, 0])
    if norm_each:
        mean, std = tr.mean(axis=0, keepdims=True), tr.std(axis=0, keepdims=True)
        std[std == 0] = 1.0
    else:
        mean, std = np.float32(tr.mean()), np.float32(tr.std())
        std = std if std != 0 else np.float32(1.0)
    return mean, std


class ResidDataset(TimeSeriesForecastingDataset):
    """The windows of pilot/basicts_stid_budget.py; the inputs get the forecast of Chronos-2 for the window as channel 3."""

    def __init__(self, dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap=False, overlap=False,
                 logger=None, rows=0, fit_rows=0, resid_dir='', norm_each=False):
        super().__init__(dataset_name, train_val_test_ratio, 'test' if mode == 'test' else 'train', input_len, output_len, memmap, overlap, logger)
        self.keep = None
        n = int(load_dataset_desc(dataset_name)['shape'][0])
        if mode != 'test':
            assert rows <= len(self.data), 'the budget is longer than the training part'
            i = np.arange(rows - input_len - output_len + 1)
            self.keep = i[i + input_len + output_len <= fit_rows] if mode == 'train' else i[i + input_len >= fit_rows]
            self.offset, part = 0, 'budget'
        else:
            self.offset, part = n - int(n * train_val_test_ratio[2]), 'test'
        f_rows = np.load(os.path.join(resid_dir, f'rows_{part}.npy'))
        self.fc = np.load(os.path.join(resid_dir, f'forecast_{part}.npy'), mmap_mode='r')
        assert self.fc.shape[0] == len(f_rows) and self.fc.shape[1:] == (output_len, self.data.shape[1]), (self.fc.shape, len(f_rows))
        self.pos = {int(r): j for j, r in enumerate(f_rows)}
        first = self.offset + input_len + (self.keep if self.keep is not None else np.arange(super().__len__()))
        missing = [int(r) for r in first if int(r) not in self.pos]
        assert not missing, f'{len(missing)} windows of mode {mode} have no forecast of Chronos-2, first rows {missing[:3]}'
        self.mean, self.std = budget_scaler(dataset_name, fit_rows, norm_each)

    def __len__(self):
        return len(self.keep) if self.keep is not None else super().__len__()

    def __getitem__(self, index):
        i = int(self.keep[index]) if self.keep is not None else index
        sample = super().__getitem__(i)
        c = np.array(self.fc[self.pos[self.offset + self.input_len + i]], dtype=np.float32)          # [12, sensors], raw unit
        c = np.nan_to_num((c - self.mean) / self.std).astype(np.float32)                             # a NaN forecast is the mean
        sample['inputs'] = np.concatenate([np.asarray(sample['inputs'], dtype=np.float32), c[..., None]], axis=-1)
        # the runner selects FORWARD_FEATURES of the target too; the loss and the metrics read channel 0 of the target only
        sample['target'] = np.concatenate([np.asarray(sample['target'], dtype=np.float32), c[..., None]], axis=-1)
        return sample


class STIDResid(STID):
    """STID; the arms add and resid add channel 3 of the inputs (the forecast of Chronos-2, z-score) to the output.  The arm
    resid reads channel 3 as a fourth input channel (input_dim 4).  No weight is added to STID."""

    def __init__(self, arm='resid', **kwargs):
        super().__init__(**kwargs)
        self.arm = arm

    def forward(self, history_data, future_data, batch_seen, epoch, train, **kwargs):
        prediction = super().forward(history_data, future_data, batch_seen, epoch, train, **kwargs)
        if self.arm != 'stock':
            prediction = prediction + history_data[..., 3:4]
        return prediction


CFG = EasyDict()
CFG.DESCRIPTION = f'STID ({ARM}) on top of Chronos-2, first {DAYS} days of {DATA_NAME}, seed {SEED}'
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = ResidDataset
CFG.DATASET.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
                              'input_len': INPUT_LEN, 'output_len': OUTPUT_LEN, 'rows': ROWS, 'fit_rows': FIT_ROWS,
                              'resid_dir': RESID_DIR, 'norm_each': NORM_EACH})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_ratio': (FIT_ROWS + 0.5) / NUM_STEPS,
                             'norm_each_channel': NORM_EACH, 'rescale': regular_settings['RESCALE']})

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = 'STID'
CFG.MODEL.ARCH = STIDResid
CFG.MODEL.PARAM = {
    "arm": ARM,
    "num_nodes": NUM_NODES, "input_len": INPUT_LEN, "input_dim": 4 if ARM == 'resid' else 3, "embed_dim": 32, "output_len": OUTPUT_LEN,
    "num_layer": 3, "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True,
    "temp_dim_tid": 32, "temp_dim_diw": 32, "time_of_day_size": 288, "day_of_week_size": 7,
}
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2, 3]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'STID_resid', DATA_NAME, f'{ARM}_days{DAYS}_s{SEED}')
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
CFG.TEST.INTERVAL = NUM_EPOCHS                                   # the runner needs a test loader; pilot.fmresid forecast writes the forecasts
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
