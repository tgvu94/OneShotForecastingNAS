# STID under the stock BasicTS pipeline with soft targets of a teacher in the training loss
# (Survey/experiments/fmteacher-plan.md, Part B).  The job script pilot/fmteacher_student.sbatch copies this file to
# $NAS_ROOT/BasicTS/baselines/STID/soft_targets.py.  Selected by environment variables, so that one config serves every run:
#   SOFT_DATASET  METR-LA | PEMS-BAY          SOFT_SEED  integer (default 0)
#   SOFT_WEIGHT   the weight of the soft-target term (default 0: the stock run, the labels alone)
#   SOFT_DIR      folder with soft_train.npy [windows, 12, sensors] and index_train.npy [training windows] (pilot.fmteacher_soft join)
#   SOFT_NAME     name of the run folder under checkpoints/STID_soft/<DATASET>/ (default labels)
# Loss of a training batch = masked MAE on the labels + SOFT_WEIGHT * (mean absolute difference between the forecast and the
# soft target, over the targets that have a soft target and a valid label).  Both terms are in the raw unit.  The validation
# loss and every metric are the stock ones.  Everything else is the stock config of baselines/STID/<DATASET>.py.
# The test batch size divides the number of test windows, because the save function of this BasicTS commit writes a last
# partial batch at a wrong offset.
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

DATA_NAME = os.environ.get('SOFT_DATASET', 'METR-LA')
SEED = int(os.environ.get('SOFT_SEED', '0'))
WEIGHT = float(os.environ.get('SOFT_WEIGHT', '0'))
SOFT_DIR = os.environ.get('SOFT_DIR', '')
RUN_NAME = os.environ.get('SOFT_NAME', 'labels')
assert WEIGHT == 0 or SOFT_DIR, 'SOFT_WEIGHT above 0 needs SOFT_DIR'

regular_settings = get_regular_settings(DATA_NAME)
desc = load_dataset_desc(DATA_NAME)
NUM_STEPS, NUM_NODES = desc['shape'][0], desc['shape'][1]
INPUT_LEN, OUTPUT_LEN = regular_settings['INPUT_LEN'], regular_settings['OUTPUT_LEN']
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NULL_VAL = regular_settings['NULL_VAL']
NUM_EPOCHS = 100
N_TEST = int(NUM_STEPS * TRAIN_VAL_TEST_RATIO[2]) - INPUT_LEN - OUTPUT_LEN + 1
TEST_BATCH = max(d for d in range(1, 257) if N_TEST % d == 0)
if TEST_BATCH < 16:
    TEST_BATCH = N_TEST


class SoftTargetDataset(TimeSeriesForecastingDataset):
    """The stock dataset; a training sample also holds 'soft' [12, sensors, 1], NaN where the window has no soft target."""

    def __init__(self, dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap=False, overlap=False,
                 logger=None, soft_dir=''):
        super().__init__(dataset_name, train_val_test_ratio, mode, input_len, output_len, memmap, overlap, logger)
        self.soft = None
        if mode == 'train' and soft_dir:
            self.soft = np.load(os.path.join(soft_dir, 'soft_train.npy'), mmap_mode='r')
            self.index = np.load(os.path.join(soft_dir, 'index_train.npy'))
            assert len(self.index) == len(self) and self.soft.shape[1:] == (output_len, self.data.shape[1]), \
                (len(self.index), len(self), self.soft.shape)
            self.blank = np.full((output_len, self.data.shape[1], 1), np.nan, dtype=np.float32)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.soft is not None:
            j = int(self.index[index])
            sample['soft'] = np.array(self.soft[j], dtype=np.float32)[..., None] if j >= 0 else self.blank
        return sample


class SoftTargetRunner(SimpleTimeSeriesForecastingRunner):
    """The stock runner; it hands the soft targets of a training batch to the loss, in the raw unit."""

    def forward(self, data, epoch=None, iter_num=None, train=True, **kwargs):
        soft = data.get('soft') if train else None
        out = super().forward(data=data, epoch=epoch, iter_num=iter_num, train=train, **kwargs)
        if soft is not None:
            out['soft'] = self.to_running_device(soft)
        return out


def soft_target_mae(prediction, target, soft=None, null_val=np.nan):
    loss = masked_mae(prediction, target, null_val)
    if soft is None or WEIGHT == 0:
        return loss
    valid = torch.isfinite(soft) & ~torch.isclose(target, torch.full_like(target, null_val), atol=5e-5, rtol=0.0)
    if not valid.any():
        return loss
    return loss + WEIGHT * torch.abs(prediction - torch.nan_to_num(soft))[valid].mean()


CFG = EasyDict()
CFG.DESCRIPTION = f'STID with soft targets ({RUN_NAME}, weight {WEIGHT}) on {DATA_NAME}, seed {SEED}'
CFG.GPU_NUM = 1
CFG.RUNNER = SoftTargetRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = SoftTargetDataset
CFG.DATASET.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
                              'input_len': INPUT_LEN, 'output_len': OUTPUT_LEN, 'soft_dir': SOFT_DIR if WEIGHT > 0 else ''})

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
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'STID_soft', DATA_NAME, f'{RUN_NAME}_s{SEED}')
CFG.TRAIN.LOSS = soft_target_mae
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
CFG.TEST.INTERVAL = NUM_EPOCHS                                   # the test part is read once, at the last epoch
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = TEST_BATCH

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
