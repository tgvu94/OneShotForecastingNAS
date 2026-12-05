# Graph WaveNet under the stock BasicTS pipeline with one part of the pipeline changed at a time (the second model of the
# replication of case study 2; the first model is STID, baselines/STID/ablation.py).  pilot/basicts_gwnet_ablation.sbatch
# copies this file to $NAS_ROOT/BasicTS/baselines/GWNet/ablation.py (BasicTS at commit 9a10e45).
# Selected by environment variables, so that one config file serves every run:
#   ABL_DATASET  PEMS04 | PEMS08 | METR-LA | PEMS-BAY      ABL_SEED  integer (default 0)
#   ABL_VARIANT  full      the stock config of baselines/GWNet/<DATASET>.py
#                input     input without the time-of-day channel (in_dim 1; the traffic value stays)
#                operator  no graph convolution: gcn_bool False, no supports, no adaptive adjacency matrix; the gated
#                          temporal convolutions and the 1x1 residual convolutions stay
#                loss      masked MSE training loss instead of masked MAE (the head is unchanged; metrics unchanged)
#                norm      min-max scaling instead of z-score scaling
#                schedule  constant learning rate (no MultiStepLR decay), same 100 epochs
# Everything else (split, 100 epochs, batch 16, Adam lr 0.002, weight decay 1e-4, clip 5, dropout 0.3, metrics, null value)
# is the stock config.
import os
import sys
import torch
from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + '/../../..'))

from basicts.metrics import masked_mae, masked_mape, masked_rmse, masked_mse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler, MinMaxScaler
from basicts.utils import get_regular_settings, load_adj

from .arch import GraphWaveNet

DATA_NAME = os.environ.get('ABL_DATASET', 'PEMS04')
VARIANT = os.environ.get('ABL_VARIANT', 'full')
SEED = int(os.environ.get('ABL_SEED', '0'))
assert VARIANT in ('full', 'input', 'operator', 'loss', 'norm', 'schedule'), VARIANT
NUM_NODES = {'PEMS03': 358, 'PEMS04': 307, 'PEMS07': 883, 'PEMS08': 170, 'METR-LA': 207, 'PEMS-BAY': 325}[DATA_NAME]
regular_settings = get_regular_settings(DATA_NAME)
INPUT_LEN = regular_settings['INPUT_LEN']
OUTPUT_LEN = regular_settings['OUTPUT_LEN']
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
NORM_EACH_CHANNEL = regular_settings['NORM_EACH_CHANNEL']
RESCALE = regular_settings['RESCALE']
NULL_VAL = regular_settings['NULL_VAL']
MODEL_ARCH = GraphWaveNet
GRAPH = VARIANT != 'operator'
if GRAPH:
    adj_mx, _ = load_adj("datasets/" + DATA_NAME + "/adj_mx.pkl", "doubletransition")
MODEL_PARAM = {
    "num_nodes": NUM_NODES,
    "supports": [torch.tensor(i) for i in adj_mx] if GRAPH else None,
    "dropout": 0.3,
    "gcn_bool": GRAPH,
    "addaptadj": GRAPH,
    "aptinit": None,
    "in_dim": 1 if VARIANT == 'input' else 2,
    "out_dim": 12,
    "residual_channels": 32,
    "dilation_channels": 32,
    "skip_channels": 256,
    "end_channels": 512,
    "kernel_size": 2,
    "blocks": 4,
    "layers": 2
}
NUM_EPOCHS = 100

CFG = EasyDict()
CFG.DESCRIPTION = f'Graph WaveNet ablation {VARIANT} on {DATA_NAME}, seed {SEED}'
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = TimeSeriesForecastingDataset
CFG.DATASET.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
    'input_len': INPUT_LEN,
    'output_len': OUTPUT_LEN,
})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = MinMaxScaler if VARIANT == 'norm' else ZScoreScaler
CFG.SCALER.PARAM = EasyDict({
    'dataset_name': DATA_NAME,
    'train_ratio': TRAIN_VAL_TEST_RATIO[0],
    'norm_each_channel': NORM_EACH_CHANNEL,
    'rescale': RESCALE,
})

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM
CFG.MODEL.FORWARD_FEATURES = [0] if VARIANT == 'input' else [0, 1]
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'GWNet_ablation', DATA_NAME, f'{VARIANT}_s{SEED}')
CFG.TRAIN.LOSS = masked_mse if VARIANT == 'loss' else masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {"lr": 0.002, "weight_decay": 0.0001}
if VARIANT != 'schedule':
    CFG.TRAIN.LR_SCHEDULER = EasyDict()
    CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
    CFG.TRAIN.LR_SCHEDULER.PARAM = {"milestones": [1, 50], "gamma": 0.5}
CFG.TRAIN.CLIP_GRAD_PARAM = {'max_norm': 5.0}
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 16
CFG.TRAIN.DATA.SHUFFLE = True

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 64

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
