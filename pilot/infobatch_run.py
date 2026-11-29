"""InfoBatch [qin2024infobatch] at LargeST SD with GWNET of LargeST, and the reading of its CIFAR-100 example
(Survey/experiments/infobatch-plan.md).

    python -m pilot.infobatch_run check                      # no GPU: the release on this stack, the sampler, one update
    python -m pilot.infobatch_run city --setup L --arm full --seed 0
    python -m pilot.infobatch_run city --setup F --arm infobatch --ratio 0.5 --seed 0
    python -m pilot.infobatch_run city --setup F --arm random_rescale --ratio 0.5 --seed 0     # needs the infobatch run
    python -m pilot.infobatch_run city --setup F --arm full --epochs 80 --seed 0               # the equal-budget control
    python -m pilot.infobatch_run cifar --log <file> --arm infobatch --run 0                   # read a log of the example

The two upstream trees are imported unchanged from $NAS_ROOT/InfoBatch (commit 8bbb012) and $NAS_ROOT/LargeST (commit
b7c6ff5); pilot/infobatch_setup.sh puts them there.

Setups at the city (both: Adam, 1e-3, weight decay 1e-4, constant rate, batch 64, dropout 0.3, clip 5, as experiments/gwnet/main.py):
  L   the trainer of LargeST, unchanged: at most 100 epochs, patience 30.  Only the arm `full`.
  F   100 epochs with no early stop, so that every arm has the same count of epochs.  The loop is ours: it reads the batches
      from a tensor on the device, and its loss is the masked MAE with a mean per window, then a mean over the batch (the
      trainer of LargeST takes one mean over the batch).  Every arm of F uses this loss, the arm `full` too.
Arms of F:
  full             all windows in every epoch
  infobatch        the class InfoBatch of the release, on a dataset whose items are the positions of the training windows.
                   Its sampler gives the kept positions of an epoch; its method update() stores the loss per window as the
                   score and returns the weighted mean.  Our loop tells it the positions of each batch (set_active_indices),
                   which the release does through a patch of the torch loader.
  random_rescale   in each epoch, the count of kept windows of the infobatch run with the same ratio and seed, drawn at
                   random from all windows; the loss is multiplied by (windows / kept), in the pruned epochs only
  random           the same draws with no weight
In every arm the model is the one with the lowest validation MAE; the test metrics are those of the LargeST trainer (the mean
over the 12 horizons of the masked metrics, on the full batches of 64).

Output: results/infobatch/sd_h12/train/<setup>_<arm>[_r<ratio>][_e<epochs>]/s<seed>/metrics.json, history.json, windows.npz.
A finished run is skipped.  history.json holds, per epoch: seconds of the training passes, of the sampler and the score
update, of the validation pass; the windows used; the share of the windows below the mean score; the mean raw flow of the
windows below and at or above the mean score; the validation MAE; the test MAE when the validation MAE improved (this
test pass is outside every timer).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "infobatch"
PUBLISHED = {"gwnet_sd": {"mae": 17.74, "rmse": 29.62, "mape": 11.88},                 # [liu2023largest], Table 2, average
             "cifar100_r50": {"full": 80.6, "infobatch": 80.6, "saved_percent": 41.3}}  # [qin2024infobatch], Tables 4 to 6
SEQ, HOR, BS, NODES = 12, 12, 64, 716


def nas_root() -> Path:
    return Path(os.environ.get("NAS_ROOT", REPO.parent))


def upstream(name):
    p = nas_root() / name
    if not p.is_dir():
        raise SystemExit(f"absent: {p} (pilot/infobatch_setup.sh)")
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    return p


def one_pass_batches():
    """Give the batch sampler of torch the loop that the release was written for.

    The sampler of the release resets itself in __iter__.  The batch sampler of a new torch calls
    itertools.islice once per batch, and islice calls iter(): each batch then starts a new epoch of the
    sampler, and an epoch of the loader never ends.  This loop calls iter() one time per epoch."""
    from torch.utils.data.sampler import BatchSampler

    def _iter(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch
    BatchSampler.__iter__ = _iter


def release(args):
    """Run the CIFAR example of the release, unchanged, with the batch loop above."""
    import runpy
    ex = upstream("InfoBatch") / "examples" / "cifar_example.py"
    sys.path.insert(0, str(ex.parent))
    one_pass_batches()
    sys.argv = [str(ex)] + [a for a in args.rest if a != "--"]
    runpy.run_path(str(ex), run_name="__main__")
    return 0


def commit_of(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def set_seed(seed):                                                  # experiments/gwnet/main.py of LargeST
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = False


class Log:
    def info(self, msg):
        print(msg, flush=True)


def load_city():
    d = Path(os.environ["NAS_DATA_ROOT"]) / "largest_sd"
    z = np.load(d / "2019" / "his.npz")
    idx = {k: np.load(d / "2019" / f"idx_{k}.npy") for k in ("train", "val", "test")}
    return z["data"], float(z["mean"]), float(z["std"]), idx, np.load(d / "sd_rn_adj.npy")


def build_model(adj, device):
    upstream("LargeST")
    from src.models.gwnet import GWNET
    from src.utils.graph_algo import normalize_adj_mx
    supports = [torch.tensor(np.asarray(a)).to(device) for a in normalize_adj_mx(adj, "doubletransition")]
    return GWNET(node_num=adj.shape[0], input_dim=3, output_dim=1, supports=supports, adp_adj=1, dropout=0.3,
                 residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512)


def per_window_mae(pred, label, null):
    """Masked MAE with a mean per window: [B].  A window with no valid target gives 0."""
    m = (label != null).float()
    e = (pred - label).abs() * m
    return e.flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1)


def null_of(label):                                                  # src/base/engine.py, lines 97 to 99
    low = label.min()
    return low if low < 1 else torch.zeros((), device=label.device)


class City:
    """The tensors of the city on the device, and the batches of the LargeST loader built from them."""

    def __init__(self, device):
        data, self.mean, self.std, self.idx, self.adj = load_city()
        self.data = torch.tensor(data[..., :3], device=device)
        self.device = device
        self.xo = torch.arange(-(SEQ - 1), 1, device=device)
        self.yo = torch.arange(1, HOR + 1, device=device)
        self.train = torch.tensor(self.idx["train"], device=device)

    def batch(self, frames):
        x = self.data[frames[:, None] + self.xo]                     # [B, 12, N, 3]
        y = self.data[frames[:, None] + self.yo][..., :1]            # [B, 12, N, 1]
        return x, y

    def inv(self, t):
        return t * self.std + self.mean

    def flow_of_windows(self):
        """Mean raw flow of the valid targets of each training window (the level that weakness 3 of the plan reads)."""
        raw = self.inv(self.data[..., 0])
        valid = (raw.abs() > 0.5).float()
        cs = torch.cat([torch.zeros(1, device=self.device, dtype=torch.float64), (raw * valid).sum(1).double().cumsum(0)])
        cn = torch.cat([torch.zeros(1, device=self.device, dtype=torch.float64), valid.sum(1).double().cumsum(0)])
        a, b = self.train + 1, self.train + HOR + 1
        return ((cs[b] - cs[a]) / (cn[b] - cn[a]).clamp(min=1)).float().cpu().numpy()

    @torch.no_grad()
    def evaluate(self, model, part):
        """The metrics of the LargeST trainer on the full batches of 64: validation (one mean), test (mean of the horizons)."""
        upstream("LargeST")
        from src.utils.metrics import compute_all_metrics, masked_mae, masked_mape, masked_rmse
        model.eval()
        frames = torch.tensor(self.idx[part], device=self.device)
        frames = frames[:len(frames) // BS * BS]
        if getattr(self, "eval_batches", None):                      # a bounded check only
            frames = frames[:self.eval_batches * BS]
        preds, labels = [], []
        for s in range(0, len(frames), BS):
            x, y = self.batch(frames[s:s + BS])
            preds.append(self.inv(model(x, y)).squeeze(-1)); labels.append(self.inv(y).squeeze(-1))
        preds, labels = torch.cat(preds), torch.cat(labels)
        null = null_of(labels)
        if part == "val":
            return {"mae": masked_mae(preds, labels, null).item(), "mape": masked_mape(preds, labels, null).item(),
                    "rmse": masked_rmse(preds, labels, null).item()}
        res = np.array([compute_all_metrics(preds[:, h], labels[:, h], null) for h in range(HOR)])   # mae, mape, rmse
        return {"mae": float(res[:, 0].mean()), "mape": float(res[:, 1].mean() * 100), "rmse": float(res[:, 2].mean()),
                "mae_by_horizon": res[:, 0].tolist(), "windows": int(len(frames))}


def run_dir(setup, arm, ratio, epochs, seed, full_epochs=100):
    name = f"{setup}_{arm}"
    if arm != "full":
        name += f"_r{ratio:g}"
    if epochs != full_epochs:
        name += f"_e{epochs}"
    return ROOT / "sd_h12" / "train" / name / f"s{seed}"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def city_stock(seed, out, device, max_epochs, patience):
    """Setup L: the trainer of LargeST, unchanged.  The log of the trainer gives the times and the epoch of the stop."""
    upstream("LargeST")
    from src.base.engine import BaseEngine
    from src.utils.dataloader import DataLoader, StandardScaler
    from src.utils.metrics import masked_mae
    data, mean, std, idx, adj = load_city()
    model = build_model(adj, device)
    log = Log()
    loaders = {f"{k}_loader": DataLoader(data[..., :3], idx[k], SEQ, HOR, BS, log) for k in ("train", "val", "test")}
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lines = []

    class Keep(Log):
        def info(self, msg):
            lines.append(str(msg)); print(msg, flush=True)

    eng = BaseEngine(device=device, model=model, dataloader=loaders, scaler=StandardScaler(mean=mean, std=std), sampler=None,
                     loss_fn=masked_mae, lrate=1e-3, optimizer=opt, scheduler=None, clip_grad_value=5, max_epochs=max_epochs,
                     patience=patience, log_dir=str(out) + "/", logger=Keep(), seed=seed)
    t0 = time.time()
    eng.train()
    wall = time.time() - t0
    import re
    ep = [re.search(r"Epoch: (\d+), Train Loss: ([\d.]+).*Valid Loss: ([\d.]+).*Train Time: ([\d.]+)s/epoch, Valid Time: ([\d.]+)s", l)
          for l in lines]
    ep = [[int(m.group(1))] + [float(m.group(k)) for k in range(2, 6)] for m in ep if m]
    hz = [re.search(r"Horizon (\d+), Test MAE: ([\d.]+), Test RMSE: ([\d.]+), Test MAPE: ([\d.]+)", l) for l in lines]
    hz = np.array([[float(m.group(k)) for k in (2, 3, 4)] for m in hz if m])
    hist = [{"epoch": e, "train_loss": tl, "val_mae": vl, "train_seconds": tt, "val_seconds": vt} for e, tl, vl, tt, vt in ep]
    best = int(np.argmin([h["val_mae"] for h in hist])) + 1
    test = {"mae": float(hz[:, 0].mean()), "rmse": float(hz[:, 1].mean()), "mape": float(hz[:, 2].mean() * 100),
            "mae_by_horizon": hz[:, 0].tolist()}
    return hist, test, {"epochs_run": len(hist), "best_epoch": best, "wall_seconds": wall,
                        "train_seconds": sum(h["train_seconds"] for h in hist), "val_seconds": sum(h["val_seconds"] for h in hist),
                        "sampler_seconds": 0.0, "weights": model.param_num()}


def city_fixed(arm, ratio, delta, epochs, seed, out, device, max_batches=None):
    """Setup F: a fixed count of epochs, our loop, the loss per window."""
    city = City(device)
    city.eval_batches = max_batches
    model = build_model(city.adj, device).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(city.train)
    flow = city.flow_of_windows()
    ib = sampler = match = None
    if arm == "infobatch":
        upstream("InfoBatch")
        from infobatch import InfoBatch
        ib = InfoBatch(torch.utils.data.TensorDataset(torch.arange(n)), epochs, ratio, delta)
        sampler = ib.sampler                                         # one object: it counts the epochs
    elif arm in ("random_rescale", "random"):
        src = run_dir("F", "infobatch", ratio, epochs, seed) / "history.json"
        if not src.exists():
            raise SystemExit(f"absent: {src} (the arm {arm} takes its count of windows per epoch from the infobatch run)")
        match = [h["windows"] for h in json.loads(src.read_text())]
    rng = np.random.default_rng(seed)
    last = np.full(n, np.nan, dtype=np.float32)                       # the last loss of each window, every arm
    hist, losses, best, best_test, state = [], [], np.inf, None, None
    for epoch in range(epochs):
        sync(device); t0 = time.time()
        weight = 1.0
        if arm == "infobatch":
            order = np.array(list(sampler), dtype=np.int64)      # one call of iter() = one reset of the sampler
        elif arm == "full":
            order = np.random.permutation(n)
        else:
            k = match[epoch]
            order = rng.permutation(n)[:k]
            weight = n / k if arm == "random_rescale" else 1.0
        scores = ib.scores.numpy().copy() if ib is not None else np.nan_to_num(last, nan=np.inf)
        thr = scores[np.isfinite(scores)].mean() if np.isfinite(scores).any() else np.inf
        low = scores < thr
        t_samp = time.time() - t0
        model.train()
        nb = len(order) // BS
        if max_batches:
            nb = min(nb, max_batches)
        pos_all = torch.tensor(order[:nb * BS], device=device)
        tr = 0.0
        sync(device); t1 = time.time()
        s_loop = 0.0
        for b in range(nb):
            pos = pos_all[b * BS:(b + 1) * BS]
            x, y = city.batch(city.train[pos])
            opt.zero_grad()
            pred, label = city.inv(model(x, y)), city.inv(y)
            lw = per_window_mae(pred, label, null_of(label))
            raw = lw.detach().float().cpu().numpy()                  # before update(): it multiplies lw by the weights in place
            if ib is not None:
                s0 = time.time()
                ib.set_active_indices(pos.cpu())
                loss = ib.update(lw)
                s_loop += time.time() - s0
            else:
                loss = lw.mean() * weight
            last[pos.cpu().numpy()] = raw
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            tr += float(raw.mean())
        sync(device); t_train = time.time() - t1 - s_loop
        t_samp += s_loop
        v0 = time.time()
        val = city.evaluate(model, "val")
        sync(device); t_val = time.time() - v0
        row = {"epoch": epoch + 1, "windows": int(len(order)), "batches": int(nb), "train_loss": tr / max(nb, 1),
               "val_mae": val["mae"], "train_seconds": t_train, "sampler_seconds": t_samp, "val_seconds": t_val,
               "below_mean_share": float(low.mean()), "flow_below": float(flow[low].mean()) if low.any() else None,
               "flow_at_or_above": float(flow[~low].mean()) if (~low).any() else None}
        if val["mae"] < best:
            best = val["mae"]
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_test = city.evaluate(model, "test")
            row["test_mae"] = best_test["mae"]
        hist.append(row)
        losses.append(last.astype(np.float16).copy())
        print(json.dumps(row), flush=True)
    model.load_state_dict(state)
    test = city.evaluate(model, "test")
    np.savez_compressed(out / "windows.npz", loss=np.stack(losses), flow=flow,
                        **({"score": ib.scores.numpy()} if ib is not None else {}))
    extra = {"epochs_run": epochs, "best_epoch": int(np.argmin([h["val_mae"] for h in hist])) + 1,
             "train_seconds": sum(h["train_seconds"] for h in hist), "val_seconds": sum(h["val_seconds"] for h in hist),
             "sampler_seconds": sum(h["sampler_seconds"] for h in hist), "weights": model.param_num(),
             "forward_share": sum(h["batches"] for h in hist) / (epochs * (n // BS)),
             "pruned_by_release": int(ib.get_pruned_count()) if ib is not None else 0}
    return hist, test, extra


def city(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.setup == "L" and args.arm != "full":
        raise SystemExit("setup L runs the arm full only")
    epochs = args.epochs or 100
    out = run_dir(args.setup, args.arm, args.ratio, epochs, args.seed)
    if (out / "metrics.json").exists() and not args.max_batches:
        print(f"done: {out}"); return 0
    if args.max_batches:
        out = Path(args.scratch or "/tmp") / out.relative_to(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if args.setup == "L":
        hist, test, extra = city_stock(args.seed, out, device, epochs, args.patience)
    else:
        hist, test, extra = city_fixed(args.arm, args.ratio, args.delta, epochs, args.seed, out, device, args.max_batches)
    for f in out.glob("final_model_s*.pt"):
        f.unlink()
    m = {"city": "sd", "setup": args.setup, "arm": args.arm, "ratio": args.ratio if args.arm != "full" else None,
         "delta": args.delta if args.arm != "full" else None, "seed": args.seed, "epochs": epochs,
         "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
         "commit": commit_of(REPO), "largest_commit": commit_of(nas_root() / "LargeST"),
         "infobatch_commit": commit_of(nas_root() / "InfoBatch"), "test": test, "val_mae": min(h["val_mae"] for h in hist),
         "wall_seconds": time.time() - t0, "published": PUBLISHED["gwnet_sd"],
         "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None, **extra}
    (out / "history.json").write_text(json.dumps(hist))
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(f"{args.setup} {args.arm}: test MAE {test['mae']:.4f} RMSE {test['rmse']:.4f} MAPE {test['mape']:.2f} val {m['val_mae']:.4f} "
          f"best epoch {m['best_epoch']} of {m['epochs_run']}; train {m['train_seconds']:.0f} s, sampler {m['sampler_seconds']:.1f} s, "
          f"val {m['val_seconds']:.0f} s; published MAE {PUBLISHED['gwnet_sd']['mae']}")
    return 0


def cifar(args):
    """Read a log of examples/cifar_example.py of the release.  The example has no seed, so a run has a number, not a seed."""
    import re
    text = Path(args.log).read_text()
    acc = [float(a) for a in re.findall(r"Test Acc: ([\d.]+)", text)]
    its = [int(a) for a in re.findall(r"Epoch: \d+, iterations (\d+)", text)]
    tt = re.search(r"Total training time:\s+([\d.]+)", text)
    saved = re.search(r"Total saved sample forwarding:\s+(\d+)", text)
    if not acc or tt is None:
        raise SystemExit(f"the log {args.log} holds no finished run")
    n = 50000 * len(acc)
    m = {"dataset": "cifar100", "arm": args.arm, "run": args.run, "epochs": len(acc), "accuracy_last": acc[-1],
         "accuracy_best": max(acc), "train_seconds": float(tt.group(1)), "iterations": sum(its),
         "removed_forward_share": int(saved.group(1)) / n if saved else 0.0, "commit": commit_of(REPO),
         "infobatch_commit": commit_of(nas_root() / "InfoBatch"), "published": PUBLISHED["cifar100_r50"]}
    out = ROOT / "cifar100" / args.arm / f"run{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    (out / "accuracy.json").write_text(json.dumps(acc))
    print(json.dumps(m))
    return 0


def check(args):
    """The checks without a GPU of Section 3.1 that concern the code."""
    out, dev = {}, torch.device("cpu")
    ibp = upstream("InfoBatch"); lgp = upstream("LargeST")
    out["infobatch_commit"], out["largest_commit"], out["torch"] = commit_of(ibp), commit_of(lgp), torch.__version__
    from infobatch import InfoBatch
    # 1. the release with the loader of torch, as its example uses it: does a batch give its indices?
    ds = torch.utils.data.TensorDataset(torch.arange(40).float())
    ib = InfoBatch(ds, 8, 0.5, 0.875)
    def passes(cap=40):                                              # two epochs of 5 batches; more than the cap = no end
        dl = torch.utils.data.DataLoader(ib, batch_size=8, sampler=ib.sampler)
        seen = batches = 0
        for _ in range(2):
            for (xb,) in dl:
                ib.update((xb / 40.0).clone())
                seen += len(xb); batches += 1
                if batches > cap:
                    return {"ends": False, "batches": batches}
        return {"ends": True, "items": seen, "batches": batches, "scores_changed": bool((ib.scores != 3).any())}
    try:
        out["loader_of_this_torch"] = passes()
        one_pass_batches()
        ib = InfoBatch(ds, 8, 0.5, 0.875)
        out["loader_one_pass"] = passes()
    except Exception as e:                                           # the patch of a private class can fail on a new torch
        out["loader_one_pass"] = {"ends": False, "error": repr(e)[:300]}
    # 2. the sampler as the runner calls it
    n, epochs, r, delta = 1000, 16, 0.5, 0.875
    ib = InfoBatch(torch.utils.data.TensorDataset(torch.arange(n)), epochs, r, delta)
    sampler = ib.sampler
    true = torch.linspace(0.1, 2.0, n)                               # a fixed loss per item: 0.1 .. 2.0, mean 1.05
    rows = []
    for ep in range(epochs):
        order = np.array(list(sampler), dtype=np.int64)      # one call of iter() = one reset of the sampler
        low_before = int((ib.scores < ib.scores.mean()).sum())
        w = ib.weights[order].numpy()
        for s in range(0, len(order), 50):
            pos = torch.tensor(order[s:s + 50])
            ib.set_active_indices(pos)
            ib.update(true[pos].clone())
        rows.append({"epoch": ep + 1, "kept": int(len(order)), "low": low_before, "weights": sorted(set(np.round(w, 4).tolist()))})
    low = int((true < true.mean()).sum())
    out["sampler"] = {"rows": rows, "first_epoch_all": rows[0]["kept"] == n,
                      "kept_when_pruned": rows[2]["kept"], "kept_expected": n - low + int((1 - r) * low),
                      "weights_when_pruned": rows[2]["weights"], "weight_expected": [1.0, round(1 / (1 - r), 4)],
                      "last_epoch_all": rows[-1]["kept"] == n and rows[-1]["weights"] == [1.0],
                      "first_full_epoch": next(k["epoch"] for k in rows[1:] if k["kept"] == n)}
    # 3. one update of GWNET on the CPU, with and without the sampler; the two evaluators on the same weights
    if not args.no_city:
        set_seed(0)
        city_ = City(dev)
        model = build_model(city_.adj, dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        pos = torch.arange(4)
        x, y = city_.batch(city_.train[pos])
        from src.utils.metrics import masked_mae
        vals = {}
        for name in ("plain", "infobatch"):
            opt.zero_grad()
            pred, label = city_.inv(model(x, y)), city_.inv(y)
            lw = per_window_mae(pred, label, null_of(label))
            if name == "infobatch":
                ib = InfoBatch(torch.utils.data.TensorDataset(torch.arange(len(city_.train))), 100, 0.5, 0.875)
                ib.set_active_indices(pos)
                loss = ib.update(lw)
            else:
                loss = lw.mean()
            vals[name] = {"loss": float(loss), "largest_loss": float(masked_mae(pred, label, null_of(label)))}
            loss.backward(); opt.step()
        out["one_update"] = vals
        out["weights"] = model.param_num()
        flow = city_.flow_of_windows()
        out["flow_of_windows"] = {"mean": float(flow.mean()), "min": float(flow.min()), "max": float(flow.max())}
    ok = out["loader_one_pass"].get("ends", False) and out["sampler"]["first_epoch_all"] and out["sampler"]["last_epoch_all"] \
        and out["sampler"]["kept_when_pruned"] == out["sampler"]["kept_expected"] \
        and out["sampler"]["weights_when_pruned"] == out["sampler"]["weight_expected"] \
        and out["sampler"]["first_full_epoch"] == int(epochs * delta) + 1
    out["ok"] = bool(ok)
    out["sampler"]["rows"] = [f"{k['epoch']}: kept {k['kept']} low {k['low']} weights {k['weights']}" for k in rows]
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--no-city", action="store_true")
    r = sub.add_parser("city")
    r.add_argument("--setup", choices=["L", "F"], required=True)
    r.add_argument("--arm", choices=["full", "infobatch", "random_rescale", "random"], default="full")
    r.add_argument("--ratio", type=float, default=0.5); r.add_argument("--delta", type=float, default=0.875)
    r.add_argument("--seed", type=int, default=0); r.add_argument("--epochs", type=int, default=None)
    r.add_argument("--patience", type=int, default=30); r.add_argument("--cpu", action="store_true")
    r.add_argument("--max-batches", type=int, default=None, help="a bounded check: the output goes to --scratch, not to the root")
    r.add_argument("--scratch", default=None)
    f = sub.add_parser("cifar")
    f.add_argument("--log", required=True); f.add_argument("--arm", choices=["full", "infobatch"], required=True)
    f.add_argument("--run", type=int, required=True)
    e = sub.add_parser("release"); e.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    return {"check": check, "city": city, "cifar": cifar, "release": release}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
