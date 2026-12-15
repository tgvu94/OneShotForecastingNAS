"""STID with the clock embedding at the 60-minute split of Survey/experiments/stkopt-plan.md (arrays from `pilot.stkopt_eval export`):
the hand design (step R4: the 12 hourly slots before the target) and arm B of Section 8 (the closeness, period and trend windows of
the knowledge space as the input; every configuration of the space with --grid).

  python -m pilot.stkopt_stid --npz results/stkopt/metrla_h1/data/split.npz --seed 0 --out f.json [--cfg '{"lc": 12, "ld": 0, "lw": 0}']
  python -m pilot.stkopt_stid --npz results/stkopt/metrla_h1/data/split.npz --grid DIR [--part 0 --parts 2] [--seed 0]

STID as in BasicTS (node, time-of-day and day-of-week embeddings of 32, three residual MLP layers), with 24 time-of-day slots.
Input of target slot t: the lc slots before t, then t - 24 k for k = ld..1, then t - 168 k for k = lw..1.  The first target of a
configuration is the first slot with that history (as the UCTB loader); the validation targets (the last n_val train slots, the
slots of the search of STMeta) and the test targets are the same for every configuration.  Z-score on the train slots; Adam lr 2e-3,
weight decay 1e-4, MAE loss, batch 64, at most 200 epochs, patience 20 on the validation MAE.  RMSE and MAE on the raw scale, on
every target (as UCTB) and on the targets above 0.
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn

DAY, WEEK = 24, 168
R4 = dict(lc=12, ld=0, lw=0)
SPACE = [dict(lc=lc, ld=ld, lw=lw) for lc in range(1, 13) for ld in range(0, 8) for lw in range(0, 5)]


class STID(nn.Module):
    def __init__(self, n, L, d=32, layers=3, dropout=0.15):
        super().__init__()
        self.node = nn.Parameter(torch.empty(n, d)); nn.init.xavier_uniform_(self.node)
        self.tod = nn.Parameter(torch.empty(24, d)); nn.init.xavier_uniform_(self.tod)
        self.dow = nn.Parameter(torch.empty(7, d)); nn.init.xavier_uniform_(self.dow)
        self.series = nn.Linear(L, d)
        h = 4 * d
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, h)) for _ in range(layers))
        self.out = nn.Linear(h, 1)

    def forward(self, x, tod, dow):          # x [B, L, N]; tod, dow [B] of the last slot before the target
        B, _, N = x.shape
        z = torch.cat([self.series(x.transpose(1, 2)), self.node[None].expand(B, N, -1),
                       self.tod[tod][:, None].expand(B, N, -1), self.dow[dow][:, None].expand(B, N, -1)], -1)
        for m in self.mlp:
            z = z + m(z)
        return self.out(z).squeeze(-1)       # [B, N]


def offsets(cfg):
    return np.array(list(range(cfg["lc"], 0, -1)) + [DAY * k for k in range(cfg["ld"], 0, -1)] + [WEEK * k for k in range(cfg["lw"], 0, -1)])


def label(cfg):
    return f"lc{cfg['lc']}_ld{cfg['ld']}_lw{cfg['lw']}"


class Split:
    def __init__(self, npz):
        z = np.load(npz)
        self.start = datetime.strptime(str(z["time_start"])[:10], "%Y-%m-%d")      # UCTB TimeRange[0]; the first slot starts at 00:00
        train, test = z["train"].astype(np.float32), z["test"].astype(np.float32)
        self.n_train, self.n_val, self.n_test = int(z["n_train_slots"]), int(z["n_val"]), int(z["n_test_targets"])
        k = len(test) - self.n_test          # the test array starts with the last k train slots
        assert np.array_equal(test[:k], train[len(train) - k:])
        self.mu, self.sd = train.mean(), train.std()
        self.series = (np.concatenate([train, test[k:]]) - self.mu) / self.sd
        self.nodes = train.shape[1]

    def windows(self, targets, off):
        slots = [self.start + timedelta(hours=int(t) - 1) for t in targets]
        return (self.series[targets[:, None] - off[None, :]], self.series[targets],
                np.array([s.hour for s in slots]), np.array([s.weekday() for s in slots]))


def train_one(sp, cfg, seed, epochs=200):
    torch.manual_seed(seed); np.random.seed(seed)
    off = offsets(cfg)
    Xtr, Ytr, Ttr, Dtr = sp.windows(np.arange(int(off.max()), sp.n_train), off)
    Xte, Yte, Tte, Dte = sp.windows(np.arange(sp.n_train, sp.n_train + sp.n_test), off)
    v = sp.n_val
    Xva, Yva, Tva, Dva = Xtr[-v:], Ytr[-v:], Ttr[-v:], Dtr[-v:]
    Xtr, Ytr, Ttr, Dtr = Xtr[:-v], Ytr[:-v], Ttr[:-v], Dtr[:-v]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda *xs: [torch.as_tensor(x).to(dev) for x in xs]
    model = STID(sp.nodes, len(off)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 50, 80], gamma=0.5)

    def predict(X, Tt, Dd):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                x, t, d = T(X[i:i + 256], Tt[i:i + 256], Dd[i:i + 256])
                out.append(model(x, t, d).cpu().numpy())
        return np.concatenate(out) * sp.sd + sp.mu

    t0, best, best_state, wait, ep = time.time(), np.inf, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(Xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            x, y, t, d = T(Xtr[idx], Ytr[idx], Ttr[idx], Dtr[idx])
            loss = (model(x, t, d) - y).abs().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        mae = np.abs(predict(Xva, Tva, Dva) - (Yva * sp.sd + sp.mu)).mean()
        if mae < best:
            best, wait = mae, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 20:
                break
    model.load_state_dict(best_state)
    res = dict(cfg=cfg, seed=seed, epochs_run=ep + 1, seconds=round(time.time() - t0, 1), nodes=sp.nodes, n_fit=len(Ytr), n_test=len(Yte))
    for name, X, Y, Tt, Dd in (("val", Xva, Yva, Tva, Dva), ("test", Xte, Yte, Tte, Dte)):
        p, y = predict(X, Tt, Dd), Y * sp.sd + sp.mu
        m = y > 0
        res.update({name + "_rmse": float(np.sqrt(np.mean((p - y) ** 2))), name + "_mae": float(np.mean(np.abs(p - y))),
                    name + "_rmse_masked": float(np.sqrt(np.mean((p[m] - y[m]) ** 2))), name + "_mae_masked": float(np.mean(np.abs(p[m] - y[m])))})
    return res


def write(res, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="json of one training")
    ap.add_argument("--cfg", default=json.dumps(R4), help="windows of one training: {lc, ld, lw}")
    ap.add_argument("--grid", help="folder: one training of every configuration of the space, <label>_seed<k>.json each")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()
    sp = Split(a.npz)
    if a.grid:
        for i, cfg in enumerate(SPACE):
            out = os.path.join(a.grid, f"{label(cfg)}_seed{a.seed}.json")
            if i % a.parts == a.part and not os.path.exists(out):
                write(train_one(sp, cfg, a.seed, a.epochs), out)
    else:
        write(train_one(sp, json.loads(a.cfg), a.seed, a.epochs), a.out)


if __name__ == "__main__":
    main()
