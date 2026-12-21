"""Train one genotype with the fixed schedule, resumable, one result directory per (arch, seed).

    <root>/train/<arch_id>/seed<s>/{metrics.json, log.csv, ckpt.pt}      (benchmark, adjacency: the root's setting)

The training loop is the repo's own ``SampledForecastingNetTrainer`` (same preprocessing, AMP, grad clip, loss
and evaluation as ``experiments/test_evaluated_model.py``), with the repo's eval optimiser / scheduler config
(``w_optimizer_eval``: Adam 1e-3, wd 0; ``lr_scheduler_eval``: CosineAnnealingWarmRestarts T_0=20, eta_min 1e-8;
``grad_clip`` 0.1; AMP on; TargetScaler 'standard').  Early stopping is on val MAE (the correlation target),
with a minimum number of epochs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from pilot.paths import Root  # cheap import (no torch): keeps the "already done" exit under 5 s

DEFAULT_BENCHMARK = "PEMS/pems04/pems04_12"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    Root.add_args(ap)
    ap.add_argument("--arch-id", required=True)
    ap.add_argument("--archs", "--archs-file", dest="archs", default=None, help="default: <root>/archs.jsonl")
    ap.add_argument("--epochs", "--max-epochs", dest="epochs", type=int, default=20, help="max epochs")
    ap.add_argument("--patience", type=int, default=5, help="early-stopping patience on val_mae")
    ap.add_argument("--min-epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--benchmark", default=None, help="default: the root's <dataset>_<horizon> benchmark")
    ap.add_argument("--adj", default=None, help="default: <root>/data/<dataset>_adj.npy")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-size-test", type=int, default=128, help="evaluation batch; the forecasts do not depend on it")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out-root", default=None, help="default: <root>/train")
    ap.add_argument("--prune-ckpt", action="store_true", help="delete ckpt.pt once status is done")
    ap.add_argument("--device", default="cuda", help="cuda (the benchmark) or cpu (smoke tests on a login node)")
    ap.add_argument("--smoke-batches", type=int, default=None,
                    help="debug only: every loader yields its first N batches; recorded in the schedule, never a benchmark label")
    ap.add_argument("--subset", default=None, help="proxy task (pilot.subset); default: <root>/subset.json when the root has one")
    ap.add_argument("--test-at-end", action="store_true",
                    help="evaluate the test part once, at the weights of the best validation epoch, and not after every epoch "
                         "(a proxy task ranks by the validation MAE); the test columns of log.csv are then empty")
    ap.add_argument("--dump-forecasts", action="store_true",
                    help="keep the weights of the best epoch and, at the end, write its forecasts on the val and test splits in the "
                         "raw unit, in the order of the split: <out>/forecast_{val,test}.npy [windows, horizon, sensors] (pilot.fmroute)")
    ap.add_argument("--sensor-errors", action="store_true",
                    help="keep the weights of the best epoch and, at the end, write its masked MAE per sensor on the val and test "
                         "splits in the raw unit: <out>/sensor_mae.npz (pilot.spatialgate_root)")
    ap.add_argument("--mask-zeros", action="store_true",
                    help="mask the targets that are 0 in the raw data (missing sensor readings) in the training loss and in val/test MAE and MSE")
    args = ap.parse_args(argv)
    root = Root.from_args(args)
    args.archs = str(args.archs or root.archs_jsonl)
    args.benchmark = args.benchmark or root.benchmark
    args.adj = str(args.adj or root.adj)
    args.out_root = str(args.out_root or root.train)
    args.subset = args.subset or (str(root.subset) if root.subset.exists() else None)
    return args


def write_json(path: Path, obj: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def fork_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def dump_forecasts(trainer, model, best_path, best, out_dir, cfg, dims, device, loaders, smoke_batches=None) -> dict:
    """Forecasts of the best epoch on the val and test splits: <out_dir>/forecast_<split>.npy, float32 [windows, horizon, sensors],
    raw unit of channel 0, window i of the file = entry i of the split (first target row in the returned record).  The loaders of
    the repo shuffle the val and test splits (``shuffle=~is_test`` is true for both), so the pass here uses an ordered loader on
    the same subset.  Two checks, both fatal: the targets of the pass equal the raw file at the rows of the split, and the masked
    MAE of the pass equals the logged value of the best epoch."""
    import itertools

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from pilot.fmroute import split_rows

    if not best_path.exists():
        raise FileNotFoundError(f"{best_path} missing: the run was started without --dump-forecasts; train it again in a new folder")
    model.load_state_dict(torch.load(best_path, map_location="cpu"))
    model.to(device)
    raw = np.load(Path(cfg.benchmark.dataset_root) / cfg.benchmark.type / cfg.benchmark.file_name, allow_pickle=True)["data"][:, :, 0]
    n_train = int(len(raw) * 0.6)
    mu, sd = raw[:n_train].mean(0).astype(np.float64), raw[:n_train].std(0).astype(np.float64)
    sd = np.where(sd == 0, 1.0, sd)
    horizon, out = int(dims["n_prediction_steps"]), {}
    for split, loader in loaders.items():
        base = getattr(loader, "loader", loader)          # a smoke run wraps the loader
        ordered = DataLoader(base.dataset, batch_size=base.batch_size, shuffle=False, num_workers=0, collate_fn=base.collate_fn)
        it = trainer.forecasts(itertools.islice(iter(ordered), smoke_batches) if smoke_batches else ordered)
        preds, tgts = zip(*[(p.numpy(), t.numpy()) for p, t in it])
        pred, tgt = np.concatenate(preds).astype(np.float64), np.concatenate(tgts).astype(np.float64)
        rows = split_rows(len(raw), int(dims["window_size"]), horizon, split)
        if not smoke_batches and len(rows) != len(pred):
            raise AssertionError(f"{split}: {len(pred)} windows in the pass, {len(rows)} in the split")
        rows = rows[:len(pred)]
        pick = np.unique(np.linspace(0, len(rows) - 1, 64).astype(int))
        want = np.stack([(raw[r:r + horizon] - mu) / sd for r in rows[pick]])
        gap = float(np.nanmax(np.abs(tgt[pick] - want)))
        if not gap < 1e-3:
            raise AssertionError(f"{split}: the targets of the pass differ from the raw file at the rows of the split (max gap {gap})")
        mask = trainer.mask_from(torch.from_numpy(tgt).float())
        m = np.ones_like(tgt, dtype=bool) if mask is None else mask.numpy()
        mae = float((np.abs(pred - tgt) * m).sum() / max(m.sum(), 1))
        logged = best[f"{split}_mae"]
        if not smoke_batches and not abs(mae - logged) < 1e-5 + 1e-4 * abs(logged):
            raise AssertionError(f"{split}: masked MAE of the pass {mae} differs from the logged value {logged} of the best epoch")
        np.save(out_dir / f"forecast_{split}.npy", (pred * sd + mu).astype(np.float32))
        out[split] = {"file": f"forecast_{split}.npy", "windows": int(len(pred)), "first_target_row": int(rows[0]),
                      "last_target_row": int(rows[-1]) + horizon - 1, "mae_normalised": mae, "mae_logged": logged,
                      "mae_raw": float((np.abs(pred - tgt) * sd * m).sum() / max(m.sum(), 1)), "target_gap": gap}
        print(f"forecast dump {split}: {len(pred)} windows, masked MAE {mae:.6f} (logged {logged:.6f}), raw unit {out[split]['mae_raw']:.4f}")
    best_path.unlink(missing_ok=True)
    return out


def dump_sensor_errors(trainer, model, best_path, best, out_dir, cfg, device, loaders, smoke=False, keep_best=False) -> dict:
    """Masked MAE per sensor of the best epoch on the val and test splits: <out_dir>/sensor_mae.npz with <split>_mae_raw [N]
    (raw unit of channel 0; NaN for a sensor with no valid target), <split>_n [N] (valid targets) and <split>_mae_raw_all (the
    masked MAE over all sensors in the raw unit).  One check, fatal: the masked MAE of the pass in the normalised unit equals
    the logged value of the best epoch."""
    import numpy as np
    import torch

    if not best_path.exists():
        raise FileNotFoundError(f"{best_path} missing: the run was started without --sensor-errors; train it again in a new folder")
    model.load_state_dict(torch.load(best_path, map_location="cpu"))
    model.to(device)
    raw = np.load(Path(cfg.benchmark.dataset_root) / cfg.benchmark.type / cfg.benchmark.file_name, allow_pickle=True)["data"][:, :, 0]
    sd = raw[:int(len(raw) * 0.6)].std(0).astype(np.float64)
    sd = np.where(sd == 0, 1.0, sd)
    arrays, out = {}, {}
    for split, loader in loaders.items():
        s = n = None
        for pred, tgt in trainer.forecasts(loader):
            d = (pred - tgt).double().abs()
            m = trainer.mask_from(tgt)
            m = torch.ones_like(d) if m is None else m.double()
            a, b = (d * m).sum((0, 1)), m.sum((0, 1))
            s, n = (a, b) if s is None else (s + a, n + b)
        s, n = s.numpy(), n.numpy()
        mae, logged = float(s.sum() / max(n.sum(), 1.0)), best[f"{split}_mae"]
        if not smoke and not abs(mae - logged) < 1e-5 + 1e-4 * abs(logged):
            raise AssertionError(f"{split}: masked MAE of the pass {mae} differs from the logged value {logged} of the best epoch")
        arrays[f"{split}_mae_raw"] = np.where(n > 0, s / np.maximum(n, 1.0) * sd, np.nan)
        arrays[f"{split}_n"] = n
        arrays[f"{split}_mae_raw_all"] = np.float64((s * sd).sum() / max(n.sum(), 1.0))
        out[split] = {"mae_normalised": mae, "mae_logged": logged, "mae_raw": float(arrays[f"{split}_mae_raw_all"]),
                      "sensors_without_target": int((n == 0).sum())}
        print(f"sensor errors {split}: masked MAE {mae:.6f} (logged {logged:.6f}), raw unit {out[split]['mae_raw']:.4f}")
    np.savez(out_dir / "sensor_mae.npz", **arrays)
    if not keep_best:
        best_path.unlink(missing_ok=True)
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_root) / args.arch_id / f"seed{args.seed}"
    metrics_path = out_dir / "metrics.json"
    # cheap "already done" exit before any heavy import (< 5 s)
    if metrics_path.exists():
        rec = json.load(open(metrics_path))
        if rec.get("status") == "done":
            print(f"already done: {metrics_path} (epochs_run={rec.get('epochs_run')}, "
                  f"val_mae={rec.get('val_mae')}, schedule max_epochs={rec.get('schedule', {}).get('max_epochs')})")
            return 0

    import numpy as np
    import torch
    import wandb
    from autoPyTorch.pipeline.components.setup.forecasting_target_scaling.utils import TargetScaler
    from omegaconf import OmegaConf
    from tsf_oneshot.training.samplednet_trainer import SampledForecastingNetTrainer
    from tsf_oneshot.training.utils import LR_SCHEDULER_TYPE, get_lr_scheduler, get_optimizer
    from tsf_oneshot.training.training_utils import rescale_output

    from pilot.build_net import build_discrete_net, count_params
    from pilot.data import get_cfg, get_dataset_and_loaders, seed_everything
    from pilot.genotype import find_arch, summarize

    torch.multiprocessing.set_sharing_strategy("file_system")
    wandb.init(mode="disabled")

    class PilotTrainer(SampledForecastingNetTrainer):
        """train_epoch of the repo, plus the mean training loss of the epoch.  With ``zero_code`` set (per-node value that a
        raw 0 takes after the dataset normalisation), the training loss and the val/test metrics skip those targets."""

        zero_code = None  # torch tensor [N] or None

        def mask_from(self, targets: torch.Tensor):
            if self.zero_code is None:
                return None
            return (targets - self.zero_code.to(targets.device, targets.dtype)).abs() > 1e-4

        def evaluate(self, test_loader, epoch, loader_type: str = "test"):
            """SampledForecastingNetTrainer.evaluate with masked and unmasked sums.  'MAE loss' / 'MSE loss' are masked when
            zero_code is set; the unmasked values and the masked share are returned beside them."""
            sums = {"mse": 0.0, "mae": 0.0, "n": 0.0, "mse_all": 0.0, "mae_all": 0.0, "n_all": 0.0}
            for pred_test, target_test in self.forecasts(test_loader):
                diff = (pred_test - target_test).double()
                sums["mse_all"] += float((diff ** 2).sum()); sums["mae_all"] += float(diff.abs().sum()); sums["n_all"] += diff.numel()
                m = self.mask_from(target_test)
                if m is None:
                    sums["mse"], sums["mae"], sums["n"] = sums["mse_all"], sums["mae_all"], sums["n_all"]
                else:
                    md = m.double()
                    sums["mse"] += float(((diff ** 2) * md).sum()); sums["mae"] += float((diff.abs() * md).sum()); sums["n"] += float(md.sum())
            return {"MSE loss": sums["mse"] / max(sums["n"], 1.0), "MAE loss": sums["mae"] / max(sums["n"], 1.0),
                    "MSE loss unmasked": sums["mse_all"] / max(sums["n_all"], 1.0), "MAE loss unmasked": sums["mae_all"] / max(sums["n_all"], 1.0),
                    "masked share": 1.0 - sums["n"] / max(sums["n_all"], 1.0)}

        def forecasts(self, test_loader):
            """Yields (prediction, target) per batch, both [B, H, N] on the CPU in the dataset-normalised unit."""
            self.model.eval()
            for (test_X, test_y) in test_loader:
                x_past_test, x_future_test, scale_value_test = self.preprocessing(test_X)
                target_test = test_y["future_targets"].float()
                x_past_test_, x_future_test_ = x_past_test.clone(), x_future_test.clone()
                pred_test = torch.zeros_like(target_test)
                for shift in range(self.sample_interval):
                    x_past_s = x_past_test_[:, self.data_indices + shift]
                    x_future_s = x_future_test_[:, self.target_indices + shift]
                    with torch.no_grad():
                        prediction_test = self.model(x_past_s, x_future_s)
                        prediction_test = self.model.get_inference_prediction(prediction_test)
                        if not self.forecast_only:
                            prediction_test = prediction_test[-1]
                        prediction_test = rescale_output(prediction_test, *scale_value_test, device=self.device).cpu()
                    pred_test[:, self.target_indices + shift] = prediction_test
                yield pred_test, target_test

        def train_epoch(self, epoch: int):
            self.model.train()
            losses = []
            for (train_X, train_y) in self.train_loader:
                torch.cuda.empty_cache()
                w_loss, _ = self.update_weights(train_X, train_y)
                losses.append(float(w_loss.detach()))
                torch.cuda.empty_cache()
            self.last_train_loss = float(np.mean(losses)) if losses else float("nan")
            t_eval = time.time()
            val_res = self.evaluate(self.val_loader, epoch, "val")
            test_res = self.evaluate(self.test_loader, epoch, "test") if getattr(self, "test_each_epoch", True) else None
            self.last_eval_seconds = time.time() - t_eval
            if self.lr_scheduler_w is not None and self.lr_scheduler_type == LR_SCHEDULER_TYPE.epoch:
                self.lr_scheduler_w.step()
            return val_res, test_res

    rec_arch = find_arch(args.arch_id, args.archs)
    g = rec_arch["genotype"]
    print(f"arch {args.arch_id}: {summarize(g)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cfg = get_cfg(args.benchmark)
    subset, adjacency = None, None
    if args.subset:
        from pilot.subset import induced_adjacency, load_subset
        subset = load_subset(args.subset)
        if g.get("graph") is not None:
            from pilot.adjacency import load_adj
            adjacency = induced_adjacency(load_adj(args.adj), subset)
        print(f"subset {subset['name']} ({subset['sha1'][:13]}): {subset['graph']['n_sensors']} of {subset['n_sensors_city']} sensors, "
              f"{subset['train_windows']} of {subset['train_windows_city']} training windows")
    seed_everything(args.seed)
    dataset, (train_loader, val_loader, test_loader), dims = get_dataset_and_loaders(
        cfg, batch_size=args.batch_size, batch_size_test=args.batch_size_test, num_workers=args.num_workers,
        freq=str(cfg.benchmark.freq) if g.get("clock") == "true" else None, subset=subset)
    if args.smoke_batches:
        import itertools

        class _FirstBatches:
            def __init__(self, loader, n):
                self.loader, self.n = loader, n

            def __iter__(self):
                return itertools.islice(iter(self.loader), self.n)

            def __len__(self):
                return min(self.n, len(self.loader))
        train_loader, val_loader, test_loader = (_FirstBatches(l, args.smoke_batches) for l in (train_loader, val_loader, test_loader))
        print(f"SMOKE: {args.smoke_batches} batches per loader on {device}; the result is not a label")
    seed_everything(args.seed)  # init seed, immediately before build
    model = build_discrete_net(g, dims, adjacency=adjacency, adj_path=args.adj)
    n_params = count_params(model)

    optim_groups = model.get_weight_optimizer_parameters(cfg.w_optimizer_eval.weight_decay)
    optimizer = get_optimizer(cfg_optimizer=cfg.w_optimizer_eval, optim_groups=optim_groups, wd_in_p_groups=True)
    scheduler = get_lr_scheduler(optimizer=optimizer, cfg_lr_scheduler=cfg.lr_scheduler_eval,
                                 steps_per_epoch=len(train_loader))
    zero_code, zero_share = None, None
    if args.mask_zeros:
        from pilot.data import zero_code_for
        zero_code, zero_share = zero_code_for(cfg, subset)
        print(f"mask-zeros: {zero_share:.4f} of the raw entries are 0; they are skipped in the loss and the metrics")
    trainer = PilotTrainer(
        model=model, w_optimizer=optimizer, lr_scheduler_w=scheduler,
        train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
        window_size=dims["window_size"], n_prediction_steps=dataset.n_prediction_steps,
        lagged_values=dataset.lagged_value, sample_interval=1,
        target_scaler=TargetScaler(cfg.train.targe_scaler), grad_clip=cfg.train.grad_clip,
        device=device, amp_enable=cfg.train.amp_enable)
    if zero_code is not None:
        trainer.zero_code = zero_code
        # the discrete nets (MixedConcatSampledNet and its graph subclass) compute the training loss through
        # get_training_loss(target, prediction) -> self.head.loss(target, prediction); the mask goes in there
        assert hasattr(model, "get_training_loss") and hasattr(model, "head"), type(model).__name__

        def _masked_training_loss(target, prediction):
            return model.head.loss(target, prediction, mask=trainer.mask_from(target))
        model.get_training_loss = _masked_training_loss
    if g.get("train_loss"):
        # another training loss than that of the head (pilot.regimehead); a backcast target keeps the loss of the head
        from pilot.regimehead import make_loss
        _named_loss, _head_loss = make_loss(g["train_loss"], Root.from_args(args).dataset), model.get_training_loss

        def _named_training_loss(target, prediction):
            if target.shape[1] != dataset.n_prediction_steps:
                return _head_loss(target, prediction)
            return _named_loss(target, prediction, trainer.mask_from(target))
        model.get_training_loss = _named_training_loss

    min_epochs = min(args.min_epochs, args.epochs)
    schedule = {
        "benchmark": args.benchmark, "adjacency": args.adj if g.get("graph") is not None else None,
        "max_epochs": args.epochs, "patience": args.patience, "min_epochs": min_epochs,
        "early_stopping_metric": "val_mae", "batch_size": args.batch_size, "batch_size_test": dims["batch_size_test"],
        "optimizer": OmegaConf.to_container(cfg.w_optimizer_eval, resolve=True),
        "lr_scheduler": OmegaConf.to_container(cfg.lr_scheduler_eval, resolve=True),
        "grad_clip": float(cfg.train.grad_clip), "amp": bool(cfg.train.amp_enable),
        "target_scaler": str(cfg.train.targe_scaler), "loss": f"head={g['head']}" + (f", train_loss={g['train_loss']}" if g.get("train_loss") else "") + (", zeros masked" if args.mask_zeros else ""),
        "mask_zeros": bool(args.mask_zeros), "zero_share_raw": zero_share, "smoke_batches": args.smoke_batches, "device": str(device),
        "metric": "MAE/MSE on dataset-normalised targets" + (", raw zeros masked" if args.mask_zeros else ""),
        "train_windows": dims["split_sizes"][0], "iters_per_epoch": len(train_loader),
        "subset": {"name": subset["name"], "sha1": subset["sha1"], "n_sensors": dims["num_targets"]} if subset is not None else None,
    }
    if args.test_at_end:  # the key exists only with the flag, so the record of an earlier run stays equal
        schedule["test_at_end"] = True

    # FLOPs of one forward pass on one training batch (torch.utils.flop_counter; cuDNN RNN kernels may be invisible)
    flops, flops_note = None, None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        X0, _ = next(iter(train_loader))
        x_past, x_future, _ = trainer.preprocessing(X0)  # returns (x_past, x_future, (loc, scale))
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x_past, x_future)
        flops = int(fc.get_total_flops())
        flops_note = f"one forward, batch {x_past.shape[0]}, FlopCounterMode"
        model.train()
    except Exception as e:  # noqa: BLE001
        flops_note = f"failed: {e!r}"

    # ---- resume
    trainer.test_each_epoch = not args.test_at_end
    ckpt_path, log_path, best_path = out_dir / "ckpt.pt", out_dir / "log.csv", out_dir / "best.pt"
    if (args.dump_forecasts or args.sensor_errors) and subset is not None:
        raise NotImplementedError("--dump-forecasts and --sensor-errors are for a whole city, not for a subset")
    history, best, no_improve, train_seconds, start_epoch = [], None, 0, 0.0, 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        trainer.scaler.load_state_dict(ck["amp_scaler"])
        torch.set_rng_state(ck["rng"]["torch"])
        if device.type == "cuda" and ck["rng"].get("cuda"):
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"])
        import random as _random
        _random.setstate(ck["rng"]["python"])
        history, best, no_improve = ck["history"], ck["best"], ck["no_improve"]
        train_seconds, start_epoch = ck["train_seconds"], ck["epoch"]
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")
    model.to(device)

    base = {"arch_id": args.arch_id, "space": g["space"], "seed": args.seed, "params": n_params,
            "flops": flops, "flops_note": flops_note, "schedule": schedule, "fork_commit": fork_commit(),
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    write_json(metrics_path, {**base, "status": "running", "epochs_run": len(history), "history": history,
                              "started_at": _dt.datetime.now().isoformat(timespec="seconds")})

    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        val_res, test_res = trainer.train_epoch(epoch)
        seconds = time.time() - t0
        train_seconds += seconds
        if test_res is None:  # --test-at-end
            test_res = {k: float("nan") for k in val_res}
        row = {"epoch": epoch, "train_loss": trainer.last_train_loss,
               "val_mse": float(val_res["MSE loss"]), "val_mae": float(val_res["MAE loss"]),
               "test_mse": float(test_res["MSE loss"]), "test_mae": float(test_res["MAE loss"]),
               **({"val_mae_unmasked": float(val_res["MAE loss unmasked"]), "test_mae_unmasked": float(test_res["MAE loss unmasked"]),
                   "masked_share_val": float(val_res["masked share"]), "masked_share_test": float(test_res["masked share"])}
                  if args.mask_zeros else {}),
               "lr": float(optimizer.param_groups[0]["lr"]), "seconds": round(seconds, 1),
               "eval_seconds": round(trainer.last_eval_seconds, 1),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else 0.0,
               "wall": _dt.datetime.now().isoformat(timespec="seconds")}
        history.append(row)
        new_file = not log_path.exists()
        fieldnames = list(row)
        if not new_file:  # keep the header of a file written by an older version (resume)
            with open(log_path, newline="") as f:
                fieldnames = next(csv.reader(f), fieldnames)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerow(row)
        if best is None or (math.isfinite(row["val_mae"]) and row["val_mae"] < best["val_mae"]):
            best, no_improve = dict(row), 0
            if args.dump_forecasts or args.sensor_errors or args.test_at_end:
                torch.save(model.state_dict(), best_path)
        else:
            no_improve += 1
        print(f"epoch {epoch}: train_loss={row['train_loss']:.4f} val_mae={row['val_mae']:.4f} "
              f"test_mae={row['test_mae']:.4f} ({seconds:.0f}s, {row['peak_mem_gb']} GB)")
        import random as _random
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "amp_scaler": trainer.scaler.state_dict(),
                    "epoch": epoch + 1, "history": history, "best": best, "no_improve": no_improve,
                    "train_seconds": train_seconds,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                            "numpy": np.random.get_state(), "python": _random.getstate()}}, ckpt_path)
        write_json(metrics_path, {**base, "status": "running", "epochs_run": len(history), "history": history})
        if not math.isfinite(row["val_mae"]):
            print("non-finite val_mae -> stop")
            break
        if epoch + 1 >= min_epochs and no_improve >= args.patience:
            stopped_early = True
            print(f"early stop: no val_mae improvement for {args.patience} epochs")
            break

    test_seconds = None
    if args.test_at_end and math.isfinite(best["val_mae"]):
        if not best_path.exists():
            raise FileNotFoundError(f"{best_path} missing: the run was started without --test-at-end; train it again in a new folder")
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
        t0 = time.time()
        test_res = trainer.evaluate(trainer.test_loader, best["epoch"], "test")
        test_seconds = round(time.time() - t0, 1)
        best.update({"test_mse": float(test_res["MSE loss"]), "test_mae": float(test_res["MAE loss"])})
        if args.mask_zeros:
            best.update({"test_mae_unmasked": float(test_res["MAE loss unmasked"]), "masked_share_test": float(test_res["masked share"])})
        if not (args.dump_forecasts or args.sensor_errors):
            best_path.unlink(missing_ok=True)
    final = {**base, "status": "done", "epochs_run": len(history), "stopped_early": stopped_early,
             "best_epoch": best["epoch"], "val_mae": best["val_mae"], "val_mse": best["val_mse"],
             "test_mae": best["test_mae"], "test_mse": best["test_mse"],
             "train_seconds": round(train_seconds, 1),
             "peak_mem_gb": max(r["peak_mem_gb"] for r in history), "history": history,
             "finished_at": _dt.datetime.now().isoformat(timespec="seconds")}
    if test_seconds is not None:
        final["test_seconds"] = test_seconds
    if not math.isfinite(best["val_mae"]):
        final["status"] = "failed"
        final["error"] = "non-finite val_mae"
    else:
        if args.sensor_errors:
            final["sensor_errors"] = dump_sensor_errors(trainer, model, best_path, best, out_dir, cfg, device,
                                                        {"val": val_loader, "test": test_loader}, smoke=bool(args.smoke_batches),
                                                        keep_best=args.dump_forecasts)
        if args.dump_forecasts:
            final["forecast_dump"] = dump_forecasts(trainer, model, best_path, best, out_dir, cfg, dims, device,
                                                    {"val": val_loader, "test": test_loader}, args.smoke_batches)
    write_json(metrics_path, final)
    if args.prune_ckpt and final["status"] == "done":
        ckpt_path.unlink(missing_ok=True)
    print(f"{final['status']}: best epoch {best['epoch']} val_mae={best['val_mae']:.4f} test_mae={best['test_mae']:.4f} "
          f"in {train_seconds:.0f}s -> {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
