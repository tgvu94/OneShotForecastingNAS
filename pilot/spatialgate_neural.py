"""spatialgate, a neural gate over (window, sensor) cells, read as a composite (no forecast model is trained here).

    python -m pilot.spatialgate_neural --set sd    # reads <root>/train_dump/{stid,full}/seed{0,1,2}/forecast_{val,test}.npy

The gate gives one predicted gain per cell from inputs that are known at the forecast origin without a call of the spatial module:
the 12 inputs of the sensor (z-scores, with a flag per missing value), the mean of the 12 inputs of its senders, the 12 forecast
steps of the base model minus the last input, the absolute error of the base model 12 steps before, and an embedding of the slot
of the day, of the day of the week and of the sensor.
  cell      : an MLP on the inputs of the cell
  cell_pool : the same, with the mean over the sensors of the first-layer state joined to the state of the cell
The target is the gain of the cell per target step (error of the base model minus error of the full model), mean of the forecast
seeds, on the validation split.  The first 80 % of the validation windows fit, the next 24 are not used, the last windows choose
the form and the number of epochs (gain kept by the composite at a share of 0.25).  The chosen form is fit again on every
validation window, and gate seed s reads the test split with forecast seed s (pilot.spatialgate_time gives the composite).
A forecast seed is drawn per batch for the two inputs that come from the base model.
Output: <root>/tables/neural_cells.md and .csv (test split), neural_choice.md and .csv (the windows that choose, with the fits
on the last 2 and 4 weeks of the fit windows), neural_log.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pilot.datasets import npz_path
from pilot.spatialgate_time import BASE, HORIZON, SEEDS, SHARES, SLOTS, top_cells

FORMS = ("cell", "cell_pool")
EPOCHS, BATCH, HIDDEN, EMB, GAP, WEEK = 30, 32, 128, 16, 24, 7 * SLOTS


class Gate(nn.Module):
    def __init__(self, n: int, d_in: int, pool: bool):
        super().__init__()
        self.pool = pool
        self.slot, self.dow, self.node = nn.Embedding(SLOTS, EMB), nn.Embedding(7, EMB), nn.Embedding(n, EMB)
        self.first = nn.Sequential(nn.Linear(d_in + 3 * EMB, HIDDEN), nn.ReLU())
        self.rest = nn.Sequential(nn.Linear(HIDDEN * (2 if pool else 1), HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                                  nn.Linear(HIDDEN, 1))

    def forward(self, x, slot, dow):                              # x [B, N, d] -> predicted gain [B, N]
        B, N, _ = x.shape
        h = self.first(torch.cat([x, self.slot(slot)[:, None].expand(B, N, -1), self.dow(dow)[:, None].expand(B, N, -1),
                                  self.node.weight[None].expand(B, N, -1)], dim=-1))
        if self.pool:
            h = torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], dim=-1)
        return self.rest(h).squeeze(-1)


def load_split(root: Path, split: str, raw, mu, sd, z, miss, zn):
    """The cells of one split: error sums and inputs.  S[arch][seed] [W, N], C [W, N], rows [W], shared [W, N, 36], own [seed][W, N, 13]."""
    S, own = {"stid": [], "full": []}, []
    C = rows = None
    for arch in ("stid", "full"):
        for s in SEEDS:
            d = root / "train_dump" / arch / f"seed{s}"
            rec = json.load(open(d / "metrics.json"))["forecast_dump"][split]
            pred = np.load(d / f"forecast_{split}.npy", mmap_mode="r")
            rows = rec["first_target_row"] + np.arange(pred.shape[0])
            W, N = pred.shape[0], pred.shape[2]
            Ss, C = np.zeros((W, N)), np.zeros((W, N))
            fc = np.zeros((W, N, HORIZON), dtype=np.float32)
            for a in range(0, W, 512):
                r = rows[a:a + 512]
                p = np.asarray(pred[a:a + 512], dtype=np.float64)                         # [w, H, N]
                tgt = raw[r[:, None] + np.arange(HORIZON)[None]]
                m = tgt != 0
                Ss[a:a + 512], C[a:a + 512] = (np.abs(p - tgt) * m).sum(1), m.sum(1)
                if arch == "stid":
                    last = raw[r - 1]
                    ref = np.where(last == 0, mu[None], last)                              # a missing last input: the training mean
                    fc[a:a + 512] = ((p - ref[:, None]) / sd).transpose(0, 2, 1)
            assert abs(Ss.sum() / C.sum() - rec["mae_raw"]) < 1e-3 * rec["mae_raw"], (arch, s, split)
            S[arch].append(Ss)
            if arch == "stid":
                resid = np.zeros((W, N), dtype=np.float32)
                resid[HORIZON:] = ((Ss / np.maximum(C, 1)) / sd)[:-HORIZON]               # the window whose targets end at the origin
                own.append(np.concatenate([fc, resid[..., None]], axis=-1))
    idx = rows[:, None] - HORIZON + np.arange(HORIZON)[None]                               # the 12 input rows, oldest first
    shared = np.concatenate([z[idx].transpose(0, 2, 1), miss[idx].transpose(0, 2, 1), zn[idx].transpose(0, 2, 1)], axis=-1).astype(np.float32)
    return S, C, rows, shared, own


def kept(score, Sb, Sf, C):
    """(gain kept, MAE) of the composite per share, for one forecast seed."""
    valid = C > 0
    total = C.sum()
    base, full = Sb.sum() / total, Sf.sum() / total
    out = {}
    for share in SHARES:
        zc = top_cells(score, valid, share)
        mae = (Sf[zc].sum() + Sb[~zc].sum()) / total
        out[share] = ((base - mae) / (base - full), mae)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="spatialgate: a neural gate over cells")
    ap.add_argument("--set", required=True, choices=["sd", "gla"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = f"largest{args.set}"
    root = BASE / f"{ds}_h12"
    raw = np.load(npz_path(ds))["data"][:, :, 0].astype(np.float64)
    n_train = int(len(raw) * 0.6)
    mu, sd = raw[:n_train].mean(0), np.where(raw[:n_train].std(0) == 0, 1.0, raw[:n_train].std(0))
    miss = (raw == 0).astype(np.float32)
    z = np.where(raw == 0, 0.0, (raw - mu) / sd)
    senders = np.load(root / "data" / f"{ds}_senders.npy")
    num, den = np.zeros_like(z), np.zeros_like(z)
    for k in range(senders.shape[1]):
        ok = (raw[:, np.maximum(senders[:, k], 0)] != 0) & (senders[:, k] >= 0)[None]
        num += np.where(ok, z[:, np.maximum(senders[:, k], 0)], 0)
        den += ok
    zn = num / np.maximum(den, 1)                                                          # no valid sender: 0
    N = raw.shape[1]

    Sv, Cv, rows_v, shared_v, own_v = load_split(root, "val", raw, mu, sd, z, miss, zn)
    St, Ct, rows_t, shared_t, own_t = load_split(root, "test", raw, mu, sd, z, miss, zn)
    g_v = sum(Sv["stid"][i] - Sv["full"][i] for i in range(len(SEEDS))) / len(SEEDS) / np.maximum(Cv, 1)
    Wv = len(rows_v)
    n_fit = int(Wv * 0.8)
    fit_w, choose_w = np.arange(n_fit), np.arange(n_fit + GAP, Wv)
    d_in = shared_v.shape[-1] + own_v[0].shape[-1]
    print(f"{ds}: {Wv} validation windows ({n_fit} fit, {len(choose_w)} choose), {len(rows_t)} test windows, {N} sensors, {d_in} inputs, device {dev}", flush=True)

    def tens(shared, own, rows, g=None, C=None):
        t = {"shared": torch.as_tensor(shared, device=dev), "own": [torch.as_tensor(o, device=dev) for o in own],
             "slot": torch.as_tensor(rows % SLOTS, device=dev), "dow": torch.as_tensor(((rows // SLOTS) + 1) % 7, device=dev)}   # row 0 is a Tuesday
        if g is not None:
            t["g"], t["ok"] = torch.as_tensor(g, dtype=torch.float32, device=dev), torch.as_tensor(C > 0, device=dev)
        return t

    val, test = tens(shared_v, own_v, rows_v, g_v, Cv), tens(shared_t, own_t, rows_t)

    @torch.no_grad()
    def predict(gate, t, seed_i, windows):
        gate.eval()
        out = []
        for a in range(0, len(windows), 256):
            w = torch.as_tensor(windows[a:a + 256], device=dev)
            out.append(gate(torch.cat([t["shared"][w], t["own"][seed_i][w]], dim=-1), t["slot"][w], t["dow"][w]).float().cpu().numpy())
        return np.concatenate(out)

    def choice_value(gate):
        """Gain kept at each share on the windows that choose, mean of the forecast seeds."""
        vals = {sh: [] for sh in SHARES}
        for i in range(len(SEEDS)):
            k = kept(predict(gate, val, i, choose_w), Sv["stid"][i][choose_w], Sv["full"][i][choose_w], Cv[choose_w])
            for sh in SHARES:
                vals[sh].append(k[sh][0])
        return {sh: float(np.mean(v)) for sh, v in vals.items()}

    def fit(form, gate_seed, windows, epochs, watch):
        torch.manual_seed(gate_seed)
        gen = torch.Generator().manual_seed(gate_seed)
        gate = Gate(N, d_in, form == "cell_pool").to(dev)
        opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
        wt = torch.as_tensor(windows, device=dev)
        scale = val["g"][wt][val["ok"][wt]].std()
        loss_fn = nn.HuberLoss(delta=1.0)
        curve = []
        for ep in range(epochs):
            gate.train()
            order = torch.randperm(len(windows), generator=gen)
            for a in range(0, len(order), BATCH):
                w = wt[order[a:a + BATCH].to(dev)]
                i = int(torch.randint(len(SEEDS), (1,), generator=gen))
                pred = gate(torch.cat([val["shared"][w], val["own"][i][w]], dim=-1), val["slot"][w], val["dow"][w])
                ok = val["ok"][w]
                loss = loss_fn(pred[ok], val["g"][w][ok] / scale)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if watch:
                curve.append(choice_value(gate))
        return gate, curve

    # 1. the windows that choose: the form and the number of epochs
    t0 = time.time()
    rows_choice, curves = [], {}
    for form in FORMS:
        for s in SEEDS:
            _, curve = fit(form, s, fit_w, args.epochs, True)
            curves[form, s] = curve
            for ep, c in enumerate(curve):
                rows_choice.append({"fit": "all", "form": form, "gate_seed": s, "epoch": ep + 1, **{f"kept_{sh:.2f}": c[sh] for sh in SHARES}})
            print(f"choose {form} gate seed {s}: best kept at 0.25 {max(c[0.25] for c in curve):.3f} ({time.time() - t0:.0f} s)", flush=True)
    mean_curve = {form: np.mean([[c[0.25] for c in curves[form, s]] for s in SEEDS], axis=0) for form in FORMS}
    form = max(FORMS, key=lambda f: mean_curve[f].max())
    epochs = int(mean_curve[form].argmax()) + 1
    print(f"chosen: form {form}, {epochs} epochs, kept at 0.25 on the windows that choose {mean_curve[form].max():.3f}", flush=True)

    # 2. the reading with no line: the chosen form on the last 2 and 4 weeks of the fit windows
    for weeks in (2, 4):
        for s in SEEDS:
            _, curve = fit(form, s, fit_w[-weeks * WEEK:], args.epochs, True)
            for ep, c in enumerate(curve):
                rows_choice.append({"fit": f"last_{weeks}_weeks", "form": form, "gate_seed": s, "epoch": ep + 1, **{f"kept_{sh:.2f}": c[sh] for sh in SHARES}})
    dc = pd.DataFrame(rows_choice)
    (root / "tables").mkdir(exist_ok=True)
    dc.to_csv(root / "tables" / "neural_choice.csv", index=False, float_format="%.6g")
    cm = dc.groupby(["fit", "form", "epoch"], sort=False)[[f"kept_{sh:.2f}" for sh in SHARES]].mean().reset_index()
    best = cm.loc[cm.groupby(["fit", "form"], sort=False)["kept_0.25"].idxmax()]
    lines = ["| fit windows | form | best epoch | gain kept at 0.10 | at 0.25 | at 0.50 |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.fit} | {r.form} | {r.epoch} | {r._4:.3f} | {r._5:.3f} | {r._6:.3f} |" for r in best.itertuples()]
    (root / "tables" / "neural_choice.md").write_text(
        f"# {ds}: the neural gate on the windows that choose\n\nThe last {len(choose_w)} validation windows; the gate is fit on the first "
        f"{n_fit} validation windows (row all) or on their last 2 or 4 weeks; mean of 3 forecast seeds and 3 gate seeds, at the epoch with "
        f"the highest gain kept at 0.25 (each row is at its best epoch, so each row is optimistic).  Chosen: form {form}, {epochs} epochs.\n\n"
        + "\n".join(lines) + "\n")
    print(best.to_string(index=False), flush=True)

    # 3. the test split: the chosen form, fit again on every validation window
    slot_of = lambda r: (r % SLOTS) + SLOTS * ((((r // SLOTS) + 1) % 7) >= 5)                # noqa: E731
    cv = Cv > 0
    table = np.zeros((2 * SLOTS, N))
    for k in range(2 * SLOTS):
        pick = slot_of(rows_v) == k
        if pick.any():
            table[k] = (g_v[pick] * cv[pick]).sum(0) / np.maximum(cv[pick].sum(0), 1)
    slot_score = table[slot_of(rows_t)]
    rng = np.random.default_rng(0)
    rows_out, corrs = [], []
    all_t = np.arange(len(rows_t))
    for i, s in enumerate(SEEDS):
        gate, _ = fit(form, s, np.arange(Wv), epochs, False)
        pred = predict(gate, test, i, all_t)
        Sb, Sf = St["stid"][i], St["full"][i]
        valid, total = Ct > 0, Ct.sum()
        base, full = Sb.sum() / total, Sf.sum() / total
        g_t = (Sb - Sf) / np.maximum(Ct, 1)
        corr = float(np.corrcoef(pred[valid], g_t[valid])[0, 1])
        corrs.append(corr)
        rows_out.append({"score": "base", "share": 0.0, "seed": s, "mae": base, "gain_kept": 0.0})
        rows_out.append({"score": "full", "share": 1.0, "seed": s, "mae": full, "gain_kept": 1.0})
        scores = {"neural": pred, "neural_time": np.broadcast_to(((pred * valid).sum(1) / np.maximum(valid.sum(1), 1))[:, None], pred.shape),
                  "slot": slot_score, "rnd": rng.random(pred.shape)}
        for name, sc in scores.items():
            for share, (kp, mae) in kept(sc, Sb, Sf, Ct).items():
                rows_out.append({"score": name, "share": share, "seed": s, "mae": mae, "gain_kept": kp})
        zc = (pred > 0) & valid
        mae = (Sf[zc].sum() + Sb[~zc].sum()) / total
        rows_out.append({"score": "neural_positive", "share": -1.0, "seed": s, "mae": mae, "gain_kept": (base - mae) / (base - full),
                         "share_measured": float(zc.sum() / valid.sum())})
        print(f"test seed {s}: correlation of the predicted gain with the test gain {corr:.3f}; positive share {zc.sum() / valid.sum():.3f}, mae {mae:.4f}", flush=True)
    df = pd.DataFrame(rows_out)
    df.to_csv(root / "tables" / "neural_cells.csv", index=False, float_format="%.6g")
    g = df.groupby(["score", "share"], sort=False).agg(mae=("mae", "mean"), sd=("mae", "std"), gain_kept=("gain_kept", "mean"),
                                                       share_measured=("share_measured", "mean")).reset_index()
    g.loc[g.score == "neural_positive", "share"] = g.loc[g.score == "neural_positive", "share_measured"]
    full_mae, sigma = float(g.loc[g.score == "full", "mae"].iloc[0]), float(g.loc[g.score == "full", "sd"].iloc[0])
    g["above_full_in_sigma"] = (g["mae"] - full_mae) / sigma
    lines = ["| score | share of cells | test MAE | sd of 3 seeds | gain kept | above the full model, in sigma_seed |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.score} | {r.share:.2f} | {r.mae:.3f} | {r.sd:.3f} | {r.gain_kept:.3f} | {r.above_full_in_sigma:.1f} |" for r in g.itertuples()]
    (root / "tables" / "neural_cells.md").write_text(
        f"# {ds}: composite with a neural gate over (window, sensor) cells\n\nTest split; form {form}, {epochs} epochs, fit on every "
        f"validation window, gate seed s with forecast seed s; sigma_seed of the full model {sigma:.3f}.  neural_time: whole windows by "
        f"the mean predicted gain.  neural_positive: every cell with a positive predicted gain, its share is measured.  Correlation of "
        f"the predicted gain with the test gain of the cell: {', '.join(f'{c:.3f}' for c in corrs)}.\n\n" + "\n".join(lines) + "\n")
    json.dump({"form": form, "epochs": epochs, "choice_kept_025": {f: [float(v) for v in mean_curve[f]] for f in FORMS}, "test_corr": corrs,
               "fit_windows": n_fit, "choose_windows": int(len(choose_w)), "seconds": time.time() - t0, "device": str(dev)},
              open(root / "tables" / "neural_log.json", "w"), indent=1)
    print(g.drop(columns="share_measured").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
