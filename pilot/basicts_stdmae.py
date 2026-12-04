# STD-MAE under the BasicTS pipeline (Survey/experiments/inputlength-plan.md, Section 10): the downstream training of the stock
# config baselines/STDMAE/STDMAE_<DATASET>.py (BasicTS commit 9a10e45) with the pre-trained encoders that the authors release
# ($NAS_ROOT/STD-MAE/mask_save).  The job script pilot/stdmae.sbatch copies this file to baselines/STDMAE/long_history.py.
# Values from the environment:
#   STD_DATASET  PEMS08 | PEMS04 | PEMS03 | PEMS07      STD_SEED  integer (default 0)      STD_EPOCHS (default 300, the stock value)
#   STD_ARM      stdmae  the stock model of this BasicTS commit: Graph WaveNet plus the representations of the two frozen
#                        encoders.  It is the state of the authors' code at the time of the paper: the encoder that was
#                        pre-trained with attention over the sensors (S-MAE) runs with attention over the time patches,
#                        and the frozen encoders keep their dropout in the training passes.
#                spatial the state of the authors' repository at commit 29fba76: S-MAE runs with attention over the sensors
#                        (smae.spatial = True), and the encoders run in eval mode under no_grad.
#                nopre   the same predictor and schedule with no encoder: the representation is a zero tensor
#   STD_MASK_DIR folder of the pre-trained encoders (default $NAS_ROOT/STD-MAE/mask_save)
# Differences from the stock config: one GPU; overlap=True in the dataset, so the validation and the test part keep their
# targets with a long input (pilot.inputlength scores the test targets of the 12-step setting); a test pass at the last epoch only.
import os
import sys

import torch
from easydict import EasyDict
sys.path.append(os.path.abspath(__file__ + "/../../.."))

from basicts.metrics import masked_mae, masked_mape, masked_rmse
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner
from basicts.scaler import ZScoreScaler
from basicts.utils import get_regular_settings, load_adj, load_dataset_desc

from .arch import STDMAE

DATA_NAME = os.environ.get("STD_DATASET", "PEMS08")
SEED = int(os.environ.get("STD_SEED", "0"))
ARM = os.environ.get("STD_ARM", "stdmae")
NUM_EPOCHS = int(os.environ.get("STD_EPOCHS", "300"))
INPUT_LEN = 2016 if DATA_NAME == "PEMS08" else 864                     # the stock value of each config
MASK_DIR = os.environ.get("STD_MASK_DIR", os.path.join(os.environ.get("NAS_ROOT", ""), "STD-MAE", "mask_save"))

regular_settings = get_regular_settings(DATA_NAME)
NUM_NODES = load_dataset_desc(DATA_NAME)["shape"][1]
OUTPUT_LEN = regular_settings["OUTPUT_LEN"]
TRAIN_VAL_TEST_RATIO = regular_settings["TRAIN_VAL_TEST_RATIO"]
NULL_VAL = regular_settings["NULL_VAL"]


class STDMAENoPre(STDMAE):
    """The predictor of STD-MAE with no pre-trained representation: the two encoders do not run."""

    def forward(self, history_data, future_data, batch_seen, epoch, **kwargs):
        short = history_data[:, -self.short_term_len:, :, :]
        hidden = torch.zeros(short.shape[0], short.shape[2], 192, device=short.device)
        return self.backend(short, hidden_states=hidden).transpose(1, 2).unsqueeze(-1)


class STDMAESpatial(STDMAE):
    """The downstream model of the authors' repository at commit 29fba76."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.smae.spatial = True

    def train(self, mode=True):
        super().train(mode)
        self.tmae.eval(); self.smae.eval()
        return self

    def forward(self, history_data, future_data, batch_seen, epoch, **kwargs):
        short = history_data[:, -self.short_term_len:, :, :]
        with torch.no_grad():
            hidden = torch.cat((self.tmae(history_data[..., [0]]), self.smae(history_data[..., [0]])), -1)[:, :, -1, :]
        return self.backend(short, hidden_states=hidden).transpose(1, 2).unsqueeze(-1)


def model_param(data_name=DATA_NAME, num_nodes=NUM_NODES, input_len=INPUT_LEN, mask_dir=MASK_DIR, out_len=OUTPUT_LEN):
    adj_mx, _ = load_adj("datasets/" + data_name + "/adj_mx.pkl", "doubletransition")
    return {
        "dataset_name": data_name,
        "pre_trained_tmae_path": os.path.join(mask_dir, f"TMAE_{data_name}_{input_len}.pt"),
        "pre_trained_smae_path": os.path.join(mask_dir, f"SMAE_{data_name}_{input_len}.pt"),
        "mask_args": {"patch_size": 12, "in_channel": 1, "embed_dim": 96, "num_heads": 4, "mlp_ratio": 4, "dropout": 0.1,
                      "mask_ratio": 0.25, "encoder_depth": 4, "decoder_depth": 1, "mode": "forecasting"},
        "backend_args": {"num_nodes": num_nodes, "supports": [torch.tensor(i) for i in adj_mx], "dropout": 0.3,
                         "gcn_bool": True, "addaptadj": True, "aptinit": None, "in_dim": 2, "out_dim": 12,
                         "residual_channels": 32, "dilation_channels": 32, "skip_channels": 256, "end_channels": 512,
                         "kernel_size": 2, "blocks": 4, "layers": 2},
        "short_term_len": out_len,
    }


MODEL_ARCH = {"stdmae": STDMAE, "spatial": STDMAESpatial, "nopre": STDMAENoPre}[ARM]

CFG = EasyDict()
CFG.DESCRIPTION = f"STD-MAE downstream, arm {ARM}, on {DATA_NAME}, seed {SEED}"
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
CFG.MODEL.NAME = "STDMAE"
CFG.MODEL.ARCH = MODEL_ARCH
CFG.MODEL.PARAM = model_param()
CFG.MODEL.FORWARD_FEATURES = [0, 1]
CFG.MODEL.TARGET_FEATURES = [0]
CFG.MODEL.DDP_FIND_UNUSED_PARAMETERS = True

CFG.METRICS = EasyDict()
CFG.METRICS.FUNCS = EasyDict({"MAE": masked_mae, "MAPE": masked_mape, "RMSE": masked_rmse})
CFG.METRICS.TARGET = "MAE"
CFG.METRICS.NULL_VAL = NULL_VAL

CFG.TRAIN = EasyDict()
CFG.TRAIN.NUM_EPOCHS = NUM_EPOCHS
CFG.TRAIN.CKPT_SAVE_DIR = os.path.join("checkpoints", "STDMAE_longhistory", DATA_NAME, f"{ARM}_s{SEED}")
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {"lr": 0.002, "weight_decay": 1.0e-5, "eps": 1.0e-8}
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {"milestones": [1, 18, 36, 54, 72], "gamma": 0.5}
CFG.TRAIN.CLIP_GRAD_PARAM = {"max_norm": 3.0}
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 8
CFG.TRAIN.DATA.SHUFFLE = True
CFG.TRAIN.DATA.NUM_WORKERS = 2
CFG.TRAIN.DATA.PIN_MEMORY = True
CFG.TRAIN.CL = EasyDict()                                             # curriculum learning, the stock values
CFG.TRAIN.CL.WARM_EPOCHS = 0
CFG.TRAIN.CL.CL_EPOCHS = 6
CFG.TRAIN.CL.PREDICTION_LENGTH = 12

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.VAL.DATA = EasyDict()
CFG.VAL.DATA.BATCH_SIZE = 8
CFG.VAL.DATA.NUM_WORKERS = 2
CFG.VAL.DATA.PIN_MEMORY = True

CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = NUM_EPOCHS
CFG.TEST.DATA = EasyDict()
CFG.TEST.DATA.BATCH_SIZE = 8
CFG.TEST.DATA.NUM_WORKERS = 2
CFG.TEST.DATA.PIN_MEMORY = True

CFG.EVAL = EasyDict()
CFG.EVAL.HORIZONS = [3, 6, 12]
CFG.EVAL.USE_GPU = True
