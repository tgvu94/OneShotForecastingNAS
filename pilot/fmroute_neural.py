"""fmroute: a neural selector per sensor and target window between STID of the published protocol and zero-shot Chronos-2,
fit on the training part (Survey/experiments/fmroute-plan.md, Section 10.11).

    python -m pilot.fmroute_neural train --dataset metrla --form one --seed 0        (a GPU; pilot/fmroute_neural.sbatch)
    python -m pilot.fmroute_neural gate --datasets metrla pemsbay --out results/fmroute/compare/NEURAL_GATE.md
    python -m pilot.fmroute_neural test --datasets metrla pemsbay --out results/fmroute/compare/NEURAL_TEST.md

The forecast is w * chronos2 + (1 - w) * stid.  One network for all sensors gives w from the last 12 speeds of the sensor, the
two forecasts, their difference, the recent errors of both sides, the time features and an embedding of the sensor.
Forms: one (one weight for the 12 steps), step (one weight per step), each with or without a pooled state of all sensors.
Fit part: the training windows that have a stored forecast of Chronos-2 (results/fmteacher/<city>_in12_out12/teacher) and an
out-of-fold forecast of STID (results/fmroute/<city>_in12_out12/stid/forecast_train_oof.npy, pilot/basicts_forecast.py --folds).
train   writes results/fmroute/<city>_in12_out12/neural/<form>_s<seed>/: one checkpoint per epoch and log.json with the MAE of
        the first half of the validation windows per epoch and per shift of the output.  Selector seed k reads STID seed k.
gate    the form, the epoch and the shift with the lowest MAE of the first half (mean of the seeds); the second half is scored
        and read against the rows of SELECT_GATE.json (pilot.fmroute_select).  Nothing is chosen on the second half.
test    refuses to run unless the gate is met; the common test windows, against the rows of SELECT_TEST.json.
--days B (Section 11.9 of the plan): the selector reads the first B days of the record only.  train --days B: the fit part is
        the out-of-fold forecasts of the fold models inside the budget (forecast_budget_oof_days<B>.npy); the form, the epoch
        and the shift are chosen on the early-stop windows of the budget that have a forecast of Chronos-2, with STID of the
        budget; output in neural_days<B>/.
budget  --days B ...: the chosen selector of each budget on the common test windows, against T and the plain blends of
        BUDGET_TEST.json (pilot.fmroute_budget).  No gate: the budget has no second held-out part.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from pilot.calibration import NAME, SEEDS
from pilot.fmroute import HORIZON, REGIMES, load_raw
from pilot.fmroute_select import part

FORMS = {"one": (1, False), "one_pool": (1, True), "step": (HORIZON, False), "step_pool": (HORIZON, True)}
SHIFTS = [float(x) for x in np.round(np.arange(-1.0, 1.01, 0.25), 2)]
EPOCHS, HIDDEN, EMBED, BATCH = 40, 128, 32, 32
SPANS = (12, 288)                                   # rows of known labels that a recent error reads
LINE = ("mean of the two forecasts", "one weight per city", "weights from recent errors")
N_IN = 5 * HORIZON + 2 * len(SPANS) + len(SPANS) + 2 + 7
DAYS = 0                                            # 0: the published split; B: a budget of the first B days (set by main)


def ndir(ds: str) -> Path:
    return root(ds) / ("neural" if not DAYS else f"neural_days{DAYS}")


def root(ds: str) -> Path:
    return Path("results/fmroute") / f"{ds}_in12_out12"


def scale(ds: str):
    raw = load_raw(ds)[:, :, 0].astype(np.float64)
    x = raw[: int(288 * DAYS * 0.8) if DAYS else int(len(raw) * 0.7)]
    x = x[x != 0]
    return float(x.mean()), float(x.std())


def train_part(ds: str, basicts: Path) -> dict:
    raw = load_raw(ds)[:, :, 0].astype(np.float32)
    oof = np.load(root(ds) / "stid" / ("forecast_train_oof.npy" if not DAYS else f"forecast_budget_oof_days{DAYS}.npy"), mmap_mode="r")
    teacher = Path("results/fmteacher") / f"{ds}_in12_out12" / "teacher"
    index, soft = np.load(teacher / "index_train.npy"), np.load(teacher / "soft_train.npy", mmap_mode="r")
    assert len(index) == len(oof), (len(index), len(oof))
    win = np.flatnonzero((index >= 0) & np.isfinite(oof[:, 0, 0]))
    rows = HORIZON + win
    desc = json.load(open(basicts / "datasets" / NAME[ds] / "desc.json"))
    dat = np.memmap(basicts / "datasets" / NAME[ds] / "data.dat", dtype="float32", mode="r", shape=tuple(desc["shape"]))
    y = raw[rows[:, None] + np.arange(HORIZON)[None]]
    return {"rows": rows, "y": y, "v": y != 0, "S": np.asarray(oof[win]), "C": np.asarray(soft[index[win]]),
            "hist": raw[rows[:, None] + np.arange(-HORIZON, 0)[None]],
            "tod": np.asarray(dat[rows, 0, 1], dtype=np.float64), "dow": np.asarray(dat[rows, 0, 2], dtype=np.float64)}


def stop_part(ds: str, seed: int, basicts: Path) -> dict:
    """The early-stop windows of the budget that have a forecast of Chronos-2, with STID of the budget of the seed."""
    raw = load_raw(ds)[:, :, 0].astype(np.float32)
    rows_b, fit_rows = 288 * DAYS, int(288 * DAYS * 0.8)
    allw = np.arange(fit_rows - HORIZON, rows_b - 2 * HORIZON + 1)              # window i has its first target row at 12 + i
    S = np.load(root(ds) / "stid" / f"forecast_stop_days{DAYS}_seed{seed}.npy")
    assert len(S) == len(allw), (len(S), len(allw))
    teacher = Path("results/fmteacher") / f"{ds}_in12_out12" / "teacher"
    index, soft = np.load(teacher / "index_train.npy"), np.load(teacher / "soft_train.npy", mmap_mode="r")
    has = index[allw] >= 0
    win = allw[has]
    rows = HORIZON + win
    desc = json.load(open(basicts / "datasets" / NAME[ds] / "desc.json"))
    dat = np.memmap(basicts / "datasets" / NAME[ds] / "data.dat", dtype="float32", mode="r", shape=tuple(desc["shape"]))
    y = raw[rows[:, None] + np.arange(HORIZON)[None]]
    return {"rows": rows, "y": y, "v": y != 0, "S": S[has], "C": np.asarray(soft[index[win]]),
            "hist": raw[rows[:, None] + np.arange(-HORIZON, 0)[None]],
            "tod": np.asarray(dat[rows, 0, 1], dtype=np.float64), "dow": np.asarray(dat[rows, 0, 2], dtype=np.float64)}


def window_errors(d: dict):
    cnt = d["v"].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(d["v"], np.abs(d["S"] - d["y"]), 0).sum(1) / cnt, np.where(d["v"], np.abs(d["C"] - d["y"]), 0).sum(1) / cnt)


def recent_rows(rows: np.ndarray, e: np.ndarray, span: int) -> np.ndarray:
    """[W, N]: the mean of e over the windows whose first target row is in the `span` rows that end 12 rows before the first
    target row of the window (their labels are known when the forecast is made); NaN if none."""
    z = np.vstack([np.zeros((1, e.shape[1])), np.cumsum(np.nan_to_num(e), 0)])
    c = np.vstack([np.zeros((1, e.shape[1])), np.cumsum(np.isfinite(e), 0)])
    hi, lo = np.searchsorted(rows, rows - HORIZON, "right"), np.searchsorted(rows, rows - HORIZON - span + 1, "left")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (z[hi] - z[lo]) / (c[hi] - c[lo])


def inputs(d: dict, mean: float, std: float) -> np.ndarray:
    """[W, N, N_IN] float32; every value exists when the forecast of the window is made."""
    W, _, N = d["y"].shape
    h = d["hist"].astype(np.float32)
    hv = h != 0
    C, S = d["C"].astype(np.float32), d["S"].astype(np.float32)
    seq = [np.where(hv, (h - mean) / std, 0), hv.astype(np.float32), (C - mean) / std, (S - mean) / std, (C - S) / std]
    eS, eC = window_errors(d)
    rec = [recent_rows(d["rows"], e, k) / std for k in SPANS for e in (eS, eC)]
    flags = [~np.isfinite(rec[2 * i]) for i in range(len(SPANS))]
    ang = 2 * np.pi * d["tod"]
    day = np.eye(7, dtype=np.float32)[np.rint(d["dow"] * 7).astype(int) % 7]
    per_window = np.concatenate([np.sin(ang)[:, None], np.cos(ang)[:, None], day], 1).astype(np.float32)       # [W, 9]
    X = np.concatenate([np.moveaxis(a, 1, 2) for a in seq] + [np.nan_to_num(a)[..., None] for a in rec] + [f[..., None] for f in flags]
                       + [np.broadcast_to(per_window[:, None, :], (W, N, 9))], -1).astype(np.float32)
    assert X.shape[-1] == N_IN, X.shape
    return X


def build(n_sensors: int, form: str):
    import torch
    from torch import nn
    out, pool = FORMS[form]

    class Selector(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_sensors, EMBED)
            self.first = nn.Sequential(nn.Linear(N_IN + EMBED, HIDDEN), nn.ReLU())
            self.rest = nn.Sequential(nn.Linear(HIDDEN * (2 if pool else 1), HIDDEN), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, out))

        def forward(self, x):                                                   # [B, N, N_IN] -> logits [B, N, out]
            h = self.first(torch.cat([x, self.emb.weight[None].expand(x.shape[0], -1, -1)], -1))
            if pool:
                h = torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1)
            return self.rest(h)
    return Selector()


def logits_of(model, X: np.ndarray, device) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(X), 256):
            out.append(model(torch.from_numpy(X[a:a + 256]).to(device)).float().cpu().numpy())
    return np.concatenate(out)                                                  # [W, N, out]


def mae_logits(lg: np.ndarray, shift: float, d: dict, sl=slice(None), mask=None) -> float:
    w = np.moveaxis(1.0 / (1.0 + np.exp(-(lg[sl].astype(np.float64) + shift))), 2, 1)        # [W, out, N]
    err = np.abs(w * d["C"][sl] + (1 - w) * d["S"][sl] - d["y"][sl])
    m = d["v"][sl] if mask is None else d["v"][sl] & mask[sl][:, None, :]
    return float(err[m].mean())


def halves(W: int):
    return slice(0, W // 2 - HORIZON), slice(W // 2, W)


def cmd_train(args, basicts: Path) -> int:
    import torch
    ds, form, seed = args.dataset, args.form, args.seed
    out = ndir(ds) / f"{form}_s{seed}"
    if (out / "log.json").exists():
        print(f"skip {ds} {form} seed {seed}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = scale(ds)
    tr = train_part(ds, basicts)
    va = stop_part(ds, seed, basicts) if DAYS else part(ds, "val", seed, basicts)
    first = slice(None) if DAYS else halves(len(va["rows"]))[0]
    Xv = inputs(va, mean, std)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)           # noqa: E731
    X = t(inputs(tr, mean, std))
    C, S, y, v = (t(np.moveaxis(tr[k], 1, 2).astype(np.float32)) for k in ("C", "S", "y", "v"))
    v = v.bool()
    model = build(tr["y"].shape[2], form).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    log = {"dataset": ds, "days": DAYS, "choice_windows": int(len(va["rows"])), "form": form, "seed": seed, "fit_windows": int(len(tr["rows"])), "sensors": int(tr["y"].shape[2]),
           "weights": int(sum(p.numel() for p in model.parameters())), "mean": mean, "std": std, "device": str(device), "epochs": []}
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm, tot, cnt = torch.randperm(len(X), device=device), 0.0, 0
        for a in range(0, len(X), BATCH):
            i = perm[a:a + BATCH]
            w = torch.sigmoid(model(X[i]))
            loss = (w * C[i] + (1 - w) * S[i] - y[i]).abs()[v[i]].mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(i); cnt += len(i)
        lg = logits_of(model, Xv, device)
        log["epochs"].append({"epoch": ep, "fit_loss": tot / cnt, "first_half": {str(s): mae_logits(lg, s, va, first) for s in SHIFTS}})
        torch.save(model.state_dict(), out / f"epoch{ep:02d}.pt")
    log["seconds"] = time.time() - t0
    (out / "log.json").write_text(json.dumps(log, indent=1))
    best = min(log["epochs"], key=lambda e: min(e["first_half"].values()))
    print(f"run {ds} days {DAYS} {form} seed {seed} seconds {log['seconds']:.0f} fit_windows {log['fit_windows']} best first-half MAE "
          f"{min(best['first_half'].values()):.4f} at epoch {best['epoch']}")
    return 0


def choose(ds: str) -> dict:
    """Per form: the epoch and the shift with the lowest first-half MAE, mean of the seeds.  Then the form with the lowest one."""
    forms = {}
    for form in FORMS:
        logs = [json.loads((ndir(ds) / f"{form}_s{s}" / "log.json").read_text()) for s in SEEDS]
        grid = {(e, s): float(np.mean([lg["epochs"][e - 1]["first_half"][str(s)] for lg in logs])) for e in range(1, EPOCHS + 1) for s in SHIFTS}
        e, s = min(grid, key=grid.get)
        forms[form] = {"epoch": e, "shift": s, "first_half": grid[(e, s)], "seconds": [lg["seconds"] for lg in logs],
                       "fit_windows": logs[0]["fit_windows"], "weights": logs[0]["weights"]}
    return {"forms": forms, "chosen": min(forms, key=lambda f: forms[f]["first_half"])}


def stored_logits(ds: str, form: str, seed: int, epoch: int, d: dict) -> np.ndarray:
    import torch
    mean, std = scale(ds)
    model = build(d["y"].shape[2], form)
    model.load_state_dict(torch.load(ndir(ds) / f"{form}_s{seed}" / f"epoch{epoch:02d}.pt", map_location="cpu"))
    return logits_of(model, inputs(d, mean, std), torch.device("cpu"))


def cell(vals) -> str:
    a = np.array(vals, dtype=np.float64)
    return f"{a.mean():.4f}" + (f" ± {a.std(ddof=1):.4f}" if len(a) > 1 else "")


def cmd_gate(args, basicts: Path) -> int:
    ref = {c["dataset"]: c for c in json.loads(Path(args.select_gate).read_text())["cities"]}
    L = ["# fmroute: the neural selector on the validation split of the published protocol", "",
         "Masked MAE in mph, mean of the 12 steps, every valid target.  The selector is fit on the training part (out-of-fold forecasts of",
         "STID).  Its form, epoch and shift are chosen on the first half of the validation windows; the table scores the second half, where",
         "nothing is fit or chosen.  The other rows are those of SELECT_GATE.md (fit on the first half; the settings of the selector with",
         "trees are chosen on the second half, so that row is optimistic).  A value is the mean ± the standard deviation (ddof = 1) over 3 seeds.", ""]
    cities = []
    for ds in args.datasets:
        ch = choose(ds)
        rows = {f: [] for f in FORMS}
        for s in SEEDS:
            d = part(ds, "val", s, basicts)
            _, second = halves(len(d["rows"]))
            for f, c in ch["forms"].items():
                rows[f].append(mae_logits(stored_logits(ds, f, s, c["epoch"], d), c["shift"], d, second))
        sel = float(np.mean(rows[ch["chosen"]]))
        gate = {b: bool(sel < np.mean(ref[ds]["rows"][b])) for b in LINE}
        cities.append({"dataset": ds, "choice": ch, "second_half": rows, "gate": gate, "gate met": all(gate.values())})
        base = float(np.mean(ref[ds]["rows"]["mean of the two forecasts"]))
        L += [f"## {ds}", "", "| Row | MAE, second half | Against the mean of the two forecasts |", "|---|---|---|"]
        L += [f"| {k} | {cell(ref[ds]['rows'][k])} | {100 * (np.mean(ref[ds]['rows'][k]) / base - 1):+.2f} % |"
              for k in ("stid", "chronos2") + LINE + ("one weight per sensor", "selector, trees", "oracle per target (upper bound)")]
        L += [f"| neural selector, {f} (epoch {c['epoch']}, shift {c['shift']:+.2f}; first half {c['first_half']:.4f}) | {cell(rows[f])} | "
              f"{100 * (np.mean(rows[f]) / base - 1):+.2f} % |" for f, c in ch["forms"].items()]
        L += ["", f"Chosen form: {ch['chosen']}.  Fit windows: {ch['forms'][ch['chosen']]['fit_windows']}.  Below each row that the gate reads: {gate}.  "
              f"**Gate {'met' if all(gate.values()) else 'not met'} at this city.**",
              "Seconds of one training of the selector, per form (3 seeds): " + "; ".join(f"{f} {np.mean(c['seconds']):.0f}" for f, c in ch["forms"].items()) + ".", ""]
    met = all(c["gate met"] for c in cities)
    L += [f"**The gate is {'met at every city' if met else 'not met'}.**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"gate met": met, "cities": cities}, indent=1))
    print("\n".join(L))
    return 0


def cmd_test(args, basicts: Path) -> int:
    gate = json.loads(Path(args.gate).read_text())
    assert gate["gate met"], "the gate on the validation split is not met: the test split is not read"
    ref = {c["dataset"]: c for c in json.loads(Path(args.select_test).read_text())["cities"]}
    L = ["# fmroute: the neural selector on the common test windows", "",
         "Masked MAE in mph, mean of the 12 steps.  The form, the epoch and the shift are those of the gate.  The other rows are those of",
         "SELECT_TEST.md.  A value is the mean ± the standard deviation (ddof = 1) over 3 seeds; sigma_seed is that of the row stid.", ""]
    res = []
    for g in gate["cities"]:
        ds, f = g["dataset"], g["choice"]["chosen"]
        c = g["choice"]["forms"][f]
        rows = []
        for s in SEEDS:
            d = part(ds, "test", s, basicts)
            lg = stored_logits(ds, f, s, c["epoch"], d)
            rows.append([mae_logits(lg, c["shift"], d)] + [mae_logits(lg, c["shift"], d, mask=d["lab"] == i) for i in range(len(REGIMES))])
        a = np.array(rows)
        r = {k: np.array(v) for k, v in ref[ds]["rows"].items()}
        sig = ref[ds]["sigma_seed"]
        names = LINE + ("selector",)
        gains = {b: float(r[b][:, 0].mean() - a[:, 0].mean()) for b in names}
        ok = {b: bool(gains[b] > 2 * sig) for b in names}
        room = float(r["mean of the two forecasts"][:, 0].mean() - r["oracle per target (upper bound)"][:, 0].mean())
        res.append({"dataset": ds, "form": f, "rows": rows, "gain": gains, "line": ok, "sigma_seed": sig})
        L += [f"## {ds}", "", f"Form: {f}, epoch {c['epoch']}, shift {c['shift']:+.2f}.  sigma_seed: {sig:.4f}.", "",
              "| Row | every valid target | " + " | ".join(REGIMES) + " |", "|---|---|" + "---|" * len(REGIMES)]
        L += [f"| {'selector, trees' if k == 'selector' else k} | " + " | ".join(cell(v[:, j]) for j in range(v.shape[1])) + " |" for k, v in r.items() if "oracle" not in k]
        L += ["| neural selector | " + " | ".join(cell(a[:, j]) for j in range(a.shape[1])) + " |",
              "", "| Row that the line reads | Row minus neural selector | In sigma_seed | In % | Below by more than 2 sigma_seed |", "|---|---|---|---|---|"]
        L += [f"| {'selector, trees' if b == 'selector' else b} | {gains[b]:+.4f} | {gains[b] / sig:+.1f} | {100 * gains[b] / r[b][:, 0].mean():+.2f} | {ok[b]} |" for b in names]
        L += ["", f"Share of the room between the mean of the two forecasts and the oracle per target: {100 * gains['mean of the two forecasts'] / room:.1f} %.", ""]
    if any(not x["line"]["selector"] for x in res):
        verdict = "stop"
    else:
        verdict = "pass" if all(all(x["line"].values()) for x in res) else "between the lines"
    L += [f"**Line: {verdict}.**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"line": verdict, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def cmd_budget(args, basicts: Path) -> int:
    global DAYS
    plain = {c["dataset"]: c for c in json.loads(Path(args.budget_test).read_text())["cities"]}
    L = ["# fmroute: the neural selector on a budget of days, on the common test windows", "",
         "Masked MAE in mph, mean of the 12 steps, every valid target.  STID, its fold models and the selector read the first b days of",
         "the record and nothing else of the city; the form, the epoch and the shift are chosen on the early-stop windows of the budget.",
         "T is STID on the full training part.  P is the best plain blend of the budget (BUDGET_TEST.md).  A value is the mean ± the",
         "standard deviation (ddof = 1) over 3 seeds; sigma_seed is that of T.", ""]
    res, ok = [], {b: [] for b in args.days}
    for ds in args.datasets:
        T, sig = plain[ds]["T"], plain[ds]["sigma_seed"]
        L += [f"## {ds}", "", f"T: {T:.4f}.  sigma_seed: {sig:.4f}.", "",
              "| Days of data | stid | mean of the two forecasts | one weight per city | neural selector | form, epoch, shift | fit windows | choice windows | "
              "selector against T | P minus selector, in sigma_seed | reaches T | below P by more than 2 sigma_seed |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in args.days:
            DAYS = b
            ch = choose(ds)
            f = ch["chosen"]
            c = ch["forms"][f]
            r = plain[ds]["budgets"][str(b)]["rows"]
            vals, per_form = [], {g: [] for g in FORMS}
            for s in SEEDS:
                d = dict(part(ds, "test", s, basicts))
                S = np.load(root(ds) / "stid" / f"forecast_test_days{b}_seed{s}.npy")
                d["S"] = S[len(S) - len(d["y"]):].astype(np.float64)
                for g, cg in ch["forms"].items():
                    per_form[g].append(mae_logits(stored_logits(ds, g, s, cg["epoch"], d), cg["shift"], d))
                vals.append(per_form[f][-1])
            P = min(float(np.mean(r[k])) for k in ("mean of the two forecasts", "one weight per city") if len(r[k]))
            m = float(np.mean(vals))
            reach, below = bool(m <= T), bool(P - m > 2 * sig)
            ok[b].append(reach and below)
            log = json.loads((ndir(ds) / f"{f}_s0" / "log.json").read_text())
            res.append({"dataset": ds, "days": b, "choice": ch, "selector": vals, "every form": per_form, "P": P, "reaches T": reach, "below P": below})
            L.append(f"| {b} | {cell(r['stid'])} | {cell(r['mean of the two forecasts'])} | {cell(r['one weight per city'])} | {cell(vals)} | "
                     f"{f}, {c['epoch']}, {c['shift']:+.2f} | {c['fit_windows']} | {log['choice_windows']} | {100 * (m / T - 1):+.2f} % | {(P - m) / sig:+.1f} | {reach} | {below} |")
        L += ["", "Every form with its own epoch and shift (the form is chosen on the budget; this table is not a choice):", "",
              "| Days of data | " + " | ".join(FORMS) + " |", "|---|" + "---|" * len(FORMS)]
        L += [f"| {x['days']} | " + " | ".join(cell(x["every form"][g]) for g in FORMS) + " |" for x in res if x["dataset"] == ds]
        L.append("")
    days = sorted(args.days)
    verdict = "pass" if all(ok[days[0]]) else "weak pass" if len(days) > 1 and all(ok[days[1]]) else "stop"
    L += [f"**Line: {verdict}.**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"line": verdict, "rows": res}, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("train", "gate", "test", "budget"))
    ap.add_argument("--days", nargs="+", type=int, default=[0], help="train: one budget of days (0: the published split); budget: the budgets of the table")
    ap.add_argument("--budget-test", default="results/fmroute/compare/BUDGET_TEST.json")
    ap.add_argument("--dataset", choices=sorted(NAME))
    ap.add_argument("--datasets", nargs="+", choices=sorted(NAME))
    ap.add_argument("--form", choices=sorted(FORMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    ap.add_argument("--select-gate", default="results/fmroute/compare/SELECT_GATE.json")
    ap.add_argument("--select-test", default="results/fmroute/compare/SELECT_TEST.json")
    ap.add_argument("--gate", default="results/fmroute/compare/NEURAL_GATE.json")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS")
    global DAYS
    DAYS = args.days[0] if args.cmd == "train" else 0
    return {"train": cmd_train, "gate": cmd_gate, "test": cmd_test, "budget": cmd_budget}[args.cmd](args, basicts)


if __name__ == "__main__":
    raise SystemExit(main())
