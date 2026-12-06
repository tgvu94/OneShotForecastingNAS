"""STID with the clock embedding as the hand design of Survey/experiments/stkopt-plan.md (step R4): the same 60-minute split and the
same test targets as STMeta (arrays from `pilot.stkopt_eval export`), 12 hourly slots in, one slot out.

  python -m pilot.stkopt_stid --npz results/stkopt/metrla_h1/data/split.npz --seed 0 --out f.json

STID as in BasicTS (node, time-of-day and day-of-week embeddings of 32, three residual MLP layers), with 24 time-of-day slots.
Z-score on the train slots; Adam lr 2e-3, weight decay 1e-4, MAE loss, batch 64, at most 200 epochs, patience 20 on the
validation MAE; validation = the last n_val train targets (the same slots as the search of STMeta).  RMSE and MAE on the raw scale,
on every target (as UCTB) and on the targets above 0.
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn

L = 12


class STID(nn.Module):
    def __init__(self, n, d=32, layers=3, dropout=0.15):
        super().__init__()
        self.node = nn.Parameter(torch.empty(n, d)); nn.init.xavier_uniform_(self.node)
        self.tod = nn.Parameter(torch.empty(24, d)); nn.init.xavier_uniform_(self.tod)
        self.dow = nn.Parameter(torch.empty(7, d)); nn.init.xavier_uniform_(self.dow)
        self.series = nn.Linear(L, d)
        h = 4 * d
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, h)) for _ in range(layers))
        self.out = nn.Linear(h, 1)

    def forward(self, x, tod, dow):          # x [B, L, N]; tod, dow [B] of the last input slot
        B, _, N = x.shape
        z = torch.cat([self.series(x.transpose(1, 2)), self.node[None].expand(B, N, -1),
                       self.tod[tod][:, None].expand(B, N, -1), self.dow[dow][:, None].expand(B, N, -1)], -1)
        for m in self.mlp:
            z = z + m(z)
        return self.out(z).squeeze(-1)       # [B, N]


def windows(series, first_slot, start):
    """Inputs of L slots and the next slot as target; clock of the last input slot (slot index first_slot + t)."""
    X = np.stack([series[t - L:t] for t in range(L, len(series))])
    Y = series[L:]
    slots = [start + timedelta(hours=first_slot + t - 1) for t in range(L, len(series))]
    tod = np.array([s.hour for s in slots])
    dow = np.array([s.weekday() for s in slots])
    return X, Y, tod, dow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    z = np.load(a.npz)
    start = datetime.strptime(str(z["time_start"])[:10], "%Y-%m-%d")      # UCTB TimeRange[0]; the first slot starts at 00:00
    train, test = z["train"].astype(np.float32), z["test"].astype(np.float32)
    n_train, n_val = int(z["n_train_slots"]), int(z["n_val"])
    mu, sd = train.mean(), train.std()
    Xtr, Ytr, Ttr, Dtr = windows((train - mu) / sd, 0, start)
    Xte, Yte, Tte, Dte = windows((test - mu) / sd, n_train - (len(test) - int(z["n_test_targets"])), start)
    assert len(Yte) == int(z["n_test_targets"]), (len(Yte), int(z["n_test_targets"]))
    Xva, Yva, Tva, Dva = Xtr[-n_val:], Ytr[-n_val:], Ttr[-n_val:], Dtr[-n_val:]
    Xtr, Ytr, Ttr, Dtr = Xtr[:-n_val], Ytr[:-n_val], Ttr[:-n_val], Dtr[:-n_val]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda *xs: [torch.as_tensor(x).to(dev) for x in xs]
    model = STID(train.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 50, 80], gamma=0.5)

    def predict(X, Tt, Dd):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                x, t, d = T(X[i:i + 256], Tt[i:i + 256], Dd[i:i + 256])
                out.append(model(x, t, d).cpu().numpy())
        return np.concatenate(out) * sd + mu

    t0, best, best_state, wait, ep = time.time(), np.inf, None, 0, 0
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(len(Xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            x, y, t, d = T(Xtr[idx], Ytr[idx], Ttr[idx], Dtr[idx])
            loss = (model(x, t, d) - y).abs().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        v = np.abs(predict(Xva, Tva, Dva) - (Yva * sd + mu)).mean()
        if v < best:
            best, wait = v, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 20:
                break
    model.load_state_dict(best_state)
    res = dict(seed=a.seed, epochs_run=ep + 1, seconds=round(time.time() - t0, 1), nodes=int(train.shape[1]), n_test=len(Yte))
    for name, X, Y, Tt, Dd in (("val", Xva, Yva, Tva, Dva), ("test", Xte, Yte, Tte, Dte)):
        p, y = predict(X, Tt, Dd), Y * sd + mu
        m = y > 0
        res.update({name + "_rmse": float(np.sqrt(np.mean((p - y) ** 2))), name + "_mae": float(np.mean(np.abs(p - y))),
                    name + "_rmse_masked": float(np.sqrt(np.mean((p[m] - y[m]) ** 2))), name + "_mae_masked": float(np.mean(np.abs(p[m] - y[m])))})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
