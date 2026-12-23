# The stock configs of BasicTS (commit 9a10e45) for STID, STAEformer and Graph WaveNet at PEMS08, at a dataset named by the environment
# (Survey/experiments/streetcities-plan.md).  pilot/streetcities.sbatch copies this file to baselines/<MODEL>/street_cities.py: the folder names the model.
import os
import sys
import torch
from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + '/../../..'))

from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings, load_adj, load_dataset_desc

FOLDER = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
DATA_NAME = os.environ['STREET_DATASET']
SEED = int(os.environ.get('STREET_SEED', '0'))
RUN_NAME = os.environ.get('STREET_NAME', 'full')
NUM_EPOCHS = int(os.environ.get('STREET_EPOCHS', '100'))

desc = load_dataset_desc(DATA_NAME)
NUM_NODES = desc['shape'][1]
STEPS_PER_DAY = 1440 // desc['frequency (minutes)']
regular_settings = get_regular_settings(DATA_NAME)
INPUT_LEN = regular_settings['INPUT_LEN']
OUTPUT_LEN = regular_settings['OUTPUT_LEN']
TRAIN_VAL_TEST_RATIO = regular_settings['TRAIN_VAL_TEST_RATIO']
N_TEST = int(desc['shape'][0] * TRAIN_VAL_TEST_RATIO[2]) - INPUT_LEN - OUTPUT_LEN + 1
# The save function of this BasicTS commit writes a last partial batch at a wrong offset, so the test batch divides the count of test windows
# when a divisor from 16 to 64 exists; pilot/streetcities_bar.py reads the other case.
TEST_BATCH = max(d for d in range(1, 65) if N_TEST % d == 0)
if TEST_BATCH < 16:
    TEST_BATCH = 64

CLIP = {'max_norm': 5.0}
if FOLDER == 'STID':
    from .arch import STID as MODEL_ARCH
    MODEL_PARAM = {
        "num_nodes": NUM_NODES, "input_len": INPUT_LEN, "input_dim": 3, "embed_dim": 32, "output_len": OUTPUT_LEN, "num_layer": 3,
        "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True, "temp_dim_tid": 32, "temp_dim_diw": 32,
        "time_of_day_size": STEPS_PER_DAY, "day_of_week_size": 7,
    }
    FEATURES, BATCH, OPTIM, SCHEDULE = [0, 1, 2], 64, {"lr": 0.002, "weight_decay": 0.0001}, {"milestones": [1, 50, 80], "gamma": 0.5}
elif FOLDER == 'STAEformer':
    from .arch import STAEformer as MODEL_ARCH
    MODEL_PARAM = {
        "num_nodes": NUM_NODES, "in_steps": INPUT_LEN, "out_steps": OUTPUT_LEN, "steps_per_day": STEPS_PER_DAY, "input_dim": 3, "output_dim": 1,
        "input_embedding_dim": 24, "tod_embedding_dim": 24, "dow_embedding_dim": 24, "spatial_embedding_dim": 0, "adaptive_embedding_dim": 80,
        "feed_forward_dim": 256, "num_heads": 4, "num_layers": 3, "dropout": 0.1, "use_mixed_proj": True,
    }
    FEATURES, BATCH, OPTIM, SCHEDULE = [0, 1, 2], 16, {"lr": 0.001, "weight_decay": 0.0003}, {"milestones": [20, 25], "gamma": 0.1}
    CLIP = None                                                      # the stock config of STAEformer clips no gradient
elif FOLDER == 'GWNet':
    from .arch import GraphWaveNet as MODEL_ARCH
    adj_mx, _ = load_adj("datasets/" + DATA_NAME + "/adj_mx.pkl", "doubletransition")
    MODEL_PARAM = {
        "num_nodes": NUM_NODES, "supports": [torch.tensor(i) for i in adj_mx], "dropout": 0.3, "gcn_bool": True, "addaptadj": True, "aptinit": None,
        "in_dim": 2, "out_dim": 12, "residual_channels": 32, "dilation_channels": 32, "skip_channels": 256, "end_channels": 512,
        "kernel_size": 2, "blocks": 4, "layers": 2,
    }
    FEATURES, BATCH, OPTIM, SCHEDULE = [0, 1], 16, {"lr": 0.002, "weight_decay": 0.0001}, {"milestones": [1, 50], "gamma": 0.5}
else:
    raise ValueError(FOLDER)

CFG = EasyDict()
CFG.DESCRIPTION = f'{FOLDER}, stock config of PEMS08, on {DATA_NAME} ({RUN_NAME}), seed {SEED}'
CFG.GPU_NUM = 1
CFG.RUNNER = SimpleTimeSeriesForecastingRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = SEED

CFG.DATASET = EasyDict()
CFG.DATASET.NAME = DATA_NAME
CFG.DATASET.TYPE = TimeSeriesForecastingDataset
CFG.DATASET.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_val_test_ratio': TRAIN_VAL_TEST_RATIO,
                              'input_len': INPUT_LEN, 'output_len': OUTPUT_LEN})

CFG.SCALER = EasyDict()
CFG.SCALER.TYPE = ZScoreScaler
CFG.SCALER.PARAM = EasyDict({'dataset_name': DATA_NAME, 'train_ratio': TRAIN_VAL_TEST_RATIO[0],
                             'norm_each_channel': regular_settings['NORM_EACH_CHANNEL'], 'rescale': regular_settings['RESCALE']})

CFG.MODEL = EasyDict()
CFG.MODEL.NAME = MODEL_ARCH.__name__
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = MODEL_PARAM
CFG.MODEL.FORWARD_FEATURES = FEATURES
CFG.MODEL.TARGET_FEATURES = [0]

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({'MAE': masked_mae, 'MAPE': masked_mape, 'RMSE': masked_rmse})
CFG.METRICS.TARGET = 'MAE'
CFG.METRICS.NULL_VAL = regular_settings['NULL_VAL']

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join('checkpoints', 'streetcities', DATA_NAME, f'{FOLDER}_{RUN_NAME}_s{SEED}')
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = OPTIM
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = SCHEDULE
if CLIP:
    CFG.TRAIN.CLIP_GRAD_PARAM = CLIP
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = BATCH
CFG.TRAIN.DATA.SHUFFLE = True

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 64

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = TEST_BATCH

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
CFG.EVAL.SAVE_RESULTS = True
