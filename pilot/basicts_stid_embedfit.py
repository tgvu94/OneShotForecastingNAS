# STID under BasicTS for the fit of the sensor embedding table alone (Survey/experiments/localfit-plan.md, Section 7).
# The job script pilot/localfit_embed.sbatch copies this file to $NAS_ROOT/BasicTS/baselines/STID/embed_fit.py.
#   EMBED_DATASET  PEMS08 | PEMS04      EMBED_SEED  default 0
#   EMBED_DAYS     0 (default): STID on the full training part, the stock split and schedule (the shared weights of the oracle).
#                  b > 0: the weights of EMBED_BASE (a checkpoint of the run with EMBED_DAYS=0) are frozen, the table node_emb
#                  gets new random values and is the only weight that the training changes.  The budget is the first 288 * b
#                  rows of the record: training windows inside the first four fifths, early-stop windows with their 12 target
#                  rows inside the last fifth.  The scaler is the scaler of the frozen weights (the full training part).
#   EMBED_REG      none (default) | var | varlow | clu: a regulariser of the embedding space of [cini2023taming] (its Section 5.1 and
#                  Appendix A), on the shared weights and on the fit.
#                  var: with EMBED_DAYS=0 the table is the mean of one Gaussian per sensor (mean from U(-0.01, 0.01), sigma 0.2);
#                       the training reads a sample and adds 0.05 * KL to N(0, I) after 5 epochs.  The fit has a new table from
#                       U(-1/sqrt(d), 1/sqrt(d)) and no regulariser.
#                  varlow: var with 0.01 * KL.
#                  shared: the fit of var, on a base of pilot/localfit_shared.py (one STID of other cities, 0.01 * KL); EMBED_DAYS > 0 only.
#                  clu: 10 centroids and one score per sensor and centroid; the loss adds weight * mean distance between a
#                       sensor and its centroid (Gumbel softmax, temperature 1 times 0.97 per epoch), weight 0.5 with
#                       EMBED_DAYS=0 after 5 epochs.  The fit keeps the centroids frozen, has a new table and new scores, weight 10.
#                  The state dict holds the table under the name table.
import math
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
REG = os.environ.get('EMBED_REG', 'none')
TAG = '' if REG == 'none' else f'_{REG}'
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



class STIDReg(STID):
    """STID with a regulariser of the embedding space of [cini2023taming]; node_emb is set from the weight `table` in each forward."""

    def __init__(self, base='', reg='var', clusters=10, **kw):
        super().__init__(**kw)
        n, d = self.node_emb.shape
        del self.node_emb
        self.beta = 0.05 if reg == 'var' else 0.01
        reg = 'var' if reg in ('varlow', 'shared') else reg
        self.reg, self.fit, bound = reg, bool(base), 1.0 / math.sqrt(d)
        self.table = torch.nn.Parameter(torch.empty(n, d).uniform_(-bound, bound))
        if reg == 'var' and not base:
            self.table.data.uniform_(-0.01, 0.01)
            self.log_var = torch.nn.Parameter(torch.full((n, d), math.log(0.2)))
        if reg == 'clu':
            self.centroids = torch.nn.Parameter(torch.empty(clusters, d).uniform_(-bound, bound))
            self.scores = torch.nn.Parameter(torch.empty(n, clusters).uniform_(0.0, 1.0))
        if base:
            state = torch.load(base, map_location='cpu')
            state = state['model_state_dict'] if 'model_state_dict' in state else state
            state = {k: v for k, v in state.items() if k not in ('table', 'log_var', 'scores')}
            missing, unexpected = self.load_state_dict(state, strict=False)
            assert sorted(missing) == sorted(k for k in ('table', 'scores') if hasattr(self, k)) and not unexpected, (missing, unexpected)
            for k, p in self.named_parameters():
                p.requires_grad = k in ('table', 'scores')

    def forward(self, history_data, future_data, batch_seen, epoch, train, **kwargs):
        epoch = epoch or 1
        emb, reg = self.table, None
        if self.training and self.reg == 'var' and not self.fit:
            emb = self.table + torch.exp(self.log_var / 2) * torch.randn_like(self.table)
            kl = (-0.5 * torch.sum(1 + self.log_var - self.table ** 2 - self.log_var.exp(), dim=-1)).mean()
            reg = (self.beta if epoch > 5 else 0.0) * kl
        if self.training and self.reg == 'clu':
            tau = max(0.97 ** (epoch - 1), 1e-4)
            g = -torch.log(-torch.log(torch.rand_like(self.scores)))
            assign = torch.softmax(self.scores / tau + g, -1)
            dist = torch.norm(self.table - assign @ self.centroids, p=2, dim=-1).mean()
            reg = (10.0 if self.fit else (0.5 if epoch > 5 else 0.0)) * dist
        self.__dict__['node_emb'] = emb                              # a plain attribute, not a second registered weight
        out = super().forward(history_data, future_data, batch_seen, epoch, train, **kwargs)
        return out if reg is None else {'prediction': out, 'reg': reg}


def mae_reg(prediction, target, null_val=np.nan, reg=None):
    loss = masked_mae(prediction, target, null_val)
    return loss if reg is None else loss + reg


CFG = EasyDict()
CFG.DESCRIPTION = f'STID at {DATA_NAME}, seed {SEED}, regulariser {REG}: ' + (f'the embedding table alone on the first {DAYS} days' if DAYS else 'the full training part')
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
CFG.MODEL.ARCH = STIDTable if REG == 'none' else STIDReg
CFG.MODEL.PARAM = {
    "num_nodes": NUM_NODES, "input_len": INPUT_LEN, "input_dim": 3, "embed_dim": 32, "output_len": OUTPUT_LEN,
    "num_layer": 3, "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True,
    "temp_dim_tid": 32, "temp_dim_diw": 32, "time_of_day_size": 288, "day_of_week_size": 7,
    "base": BASE if DAYS else '',
}
if REG != 'none':
    CFG.MODEL.PARAM['reg'] = REG
CFG.MODEL.FORWARD_FEATURES = [0, 1, 2]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'STID_embedfit', DATA_NAME, f'days{DAYS}{TAG}_s{SEED}' if DAYS else f'full{TAG}_s{SEED}')
CFG.TRAIN.LOSS = masked_mae if REG == 'none' else mae_reg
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
