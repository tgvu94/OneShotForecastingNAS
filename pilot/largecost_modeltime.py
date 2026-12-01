"""Time of the model alone for one config of the BasicTS tree of the FaST release, with no data loader.

Run from the tree: python <fork>/pilot/largecost_modeltime.py --config FaST/CA_96_672 --windows 20563 6854
The script builds the model and the optimizer of the stock config, makes one batch of random values on the GPU with the shape
of the config, and times training steps (forward, loss of the config, backward, optimizer step) and inference steps.  The
config key fp16 turns mixed precision on, as in the runner of the release.  The time of an epoch is the time of a step
multiplied by the batch count of the split.  It is a lower bound of the cost of an epoch: it has no batch build and no transfer.
Output: one line "modeltime <config> {...}".
"""
import argparse, importlib, json, math, os, sys, time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="config path relative to the tree, with no .py")
    ap.add_argument("--windows", type=int, nargs=2, default=[20563, 6854], help="training and validation window counts")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))     # pilot/baselines.py would hide the folder baselines/ of the tree
    sys.path[:] = [os.getcwd()] + [q for q in sys.path if os.path.abspath(q or os.getcwd()) != here]
    mod = importlib.import_module(a.config.replace("/", "."))
    cfg = mod.CFG
    dev = torch.device("cuda")
    model = cfg.MODEL.ARCH(**cfg.MODEL.PARAM).to(dev)
    opt = getattr(torch.optim, cfg.TRAIN.OPTIM.TYPE)(model.parameters(), **cfg.TRAIN.OPTIM.PARAM)
    fp16 = bool(cfg.get("fp16", False))
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    b, n = cfg.TRAIN.DATA.BATCH_SIZE, cfg.MODEL.PARAM["num_nodes"]
    lin, lout = cfg.MODEL.PARAM["input_len"], cfg.MODEL.PARAM["output_len"]
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.empty(b, lin, n, 3, device=dev)
    x[..., 0] = torch.randn(b, lin, n, device=dev, generator=g)
    x[..., 1:] = torch.rand(b, lin, n, 2, device=dev, generator=g) * 0.999      # time of day and day of week as fractions
    y = torch.randn(b, lout, n, 1, device=dev, generator=g)
    fut = torch.zeros(b, lout, n, 3, device=dev)

    def forward():
        with torch.autocast("cuda", enabled=fp16):
            return model(history_data=x, future_data=fut, batch_seen=1, epoch=1, train=model.training)

    def train_step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=fp16):
            loss = torch.nn.functional.smooth_l1_loss(forward(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()

    def timed(fn, steps):
        for _ in range(a.warmup): fn()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(steps): fn()
        torch.cuda.synchronize()
        return (time.time() - t) / steps

    torch.cuda.reset_peak_memory_stats()
    model.train(); ts = timed(train_step, a.steps)
    model.eval()
    with torch.no_grad(): vs = timed(forward, a.steps)
    nb = [math.ceil(w / b) for w in a.windows]
    epochs = cfg.TRAIN.NUM_EPOCHS
    out = {"batch": b, "in": lin, "out": lout, "sensors": n, "fp16": fp16, "weights": sum(p.numel() for p in model.parameters()),
           "train_step_s": round(ts, 4), "infer_step_s": round(vs, 4), "batches": nb,
           "train_epoch_s": round(ts * nb[0], 1), "val_pass_s": round(vs * nb[1], 1), "stock_epochs": epochs,
           "projection_gpu_hours": {"train": round(ts * nb[0] * epochs / 3600, 2), "val": round(vs * nb[1] * epochs / 3600, 2)},
           "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20), "gpu": torch.cuda.get_device_name(0)}
    print("modeltime", a.config, json.dumps(out))


if __name__ == "__main__":
    main()
