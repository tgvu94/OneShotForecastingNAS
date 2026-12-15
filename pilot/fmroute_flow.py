"""fmroute at the flow cities PEMS04 and PEMS08: the blend of STID on a budget of days and zero-shot Chronos-2, the neural
selector on the budget, and the reference FlexST, on one test part (Survey/experiments/fmroute-plan.md, Section 11.15).

    python pilot/fmroute_flow.py rows  --dataset pems08 --out results/fmroute/pems08_in12_out12/chronos_budget
    cd $NAS_ROOT/BasicTS && python <repo>/pilot/fmroute_flow.py stid --dataset pems08 --days 1 3 7 14 21 28 --fold-days 14 21 28 --out <repo>/results/fmroute
    python pilot/fmroute_flow.py train --dataset pems08 --days 14 --form one --seed 0          (a GPU)
    python pilot/fmroute_flow.py table --datasets pems04 pems08 --out results/fmroute/compare/FLOW_BUDGET.md

The split is that of the published protocol of BasicTS at these cities (0.6 / 0.2 / 0.2).  The test part is the last 20 % of
the record; window i of a part has its first target row at (first row of the part) + 12 + i.  The common test windows are the
last windows of the test part, those that have a stored forecast of Chronos-2 (pilot.fmroute chronos, context of one week).
A budget of b days is the first 288 * b rows: the first four fifths are the fit rows, and the early-stop windows have their 12
target rows in the last fifth.  Nothing else of the city is read before the test part.
rows   the first target rows of the budget windows that get a forecast of Chronos-2: every third window from row 288 to the end
       of the largest budget (pilot.fmroute chronos --rows-file reads the file; the context is the rows before the window).
stid   forecasts of the stored BasicTS runs (no GPU): STID of checkpoints/STID_budget (pilot/basicts_stid_budget.py) on the test
       part and on the early-stop windows; the out-of-fold forecasts of its 5 fold models; STID on the full training part
       (checkpoints/STID_embedfit/<NAME>/full_s<seed>, pilot/basicts_stid_embedfit.py with EMBED_DAYS=0).
train  the neural selector of pilot.fmroute_neural (same inputs, forms, schedule) on one budget: fit on the out-of-fold
       forecasts, log of the MAE on the early-stop windows per epoch and shift.  Selector seed k reads STID seed k.
flexst the MAE of the stored forecasts of pilot/flexst_budget.py on the common test windows, on the cluster that holds them
       (--windows gives the number of common windows per city); the table reads the small files, not the forecasts.
table  every row on the common test windows; the form, the epoch and the shift of the selector are chosen on the early-stop
       windows of the budget; the lines of the plan.  FlexST rows: the stored forecasts of pilot/flexst_budget.py, if present.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

H = 12
NAME = {"pems04": "PEMS04", "pems08": "PEMS08"}
C_TEST = {"pems04": "results/localfit/pems04_h12/frozen/chronos2_joint/forecast_test.npy",
          "pems08": "results/fmroute/pems08_h12/frozen/chronos2_joint/forecast_test.npy"}
SEEDS = (0, 1, 2)
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
MIN_FIT = 20
FULL_DAYS = {"pems04": 35.4, "pems08": 37.2}


def root(ds: str) -> Path:
    return Path("results/fmroute") / f"{ds}_in12_out12"


def record(ds: str, basicts: Path):
    shape = tuple(json.load(open(basicts / "datasets" / NAME[ds] / "desc.json"))["shape"])
    return np.memmap(basicts / "datasets" / NAME[ds] / "data.dat", dtype="float32", mode="r", shape=shape)


def budget_rows(days: int):
    return 288 * days, int(288 * days * 0.8)


# ---------------------------------------------------------------------------------------------------------------- rows
def cmd_rows(args) -> int:
    last = 288 * args.max_days - H                                       # the last first target row inside the largest budget
    rows = np.arange(288, last + 1, args.stride)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rows_budget.npy", rows)
    info = {"dataset": args.dataset, "stride": args.stride, "max_days": args.max_days, "windows": int(len(rows)), "first_target_rows": [int(rows[0]), int(rows[-1])]}
    (out / "rows.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


# ---------------------------------------------------------------------------------------------------------------- stid
def cmd_stid(args) -> int:
    import torch
    sys.path = [os.getcwd()] + [p for p in sys.path if os.path.realpath(p or ".") != os.path.dirname(os.path.realpath(__file__))]
    from baselines.STID.arch import STID
    torch.set_num_threads(4)
    ds, name = args.dataset, NAME[args.dataset]
    data = record(ds, Path("."))
    n, N = data.shape[0], data.shape[1]
    test_start, W = n - int(n * 0.2), int(n * 0.2) - 2 * H + 1
    d = Path(args.out) / f"{ds}_in12_out12" / "stid"
    d.mkdir(parents=True, exist_ok=True)

    def load(folder):
        state = torch.load(os.path.join(folder, "STID_best_val_MAE.pt"), map_location="cpu")
        model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                     if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        model.eval()
        logs = sorted(glob.glob(os.path.join(folder, "training_log*.log")))
        vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
        return model, {"run": folder, "epochs": len(vals), "val_mae_best_of_the_log": min(vals)}

    def forecast(model, win, mean, std):
        """Windows whose first history row is win[i]; returns the forecast and the masked MAE."""
        lo, hi = int(win[0]), int(win[-1]) + 2 * H
        seg = torch.from_numpy(np.array(data[lo:hi, :, :3]))
        y = seg[..., 0].numpy()[(win - lo)[:, None] + H + np.arange(H)[None]].copy()
        seg[..., 0] = (seg[..., 0] - mean) / std
        pred = np.empty((len(win), H, N), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, len(win), 256):
                idx = torch.from_numpy(win[a:a + 256] - lo)
                hist = seg[idx[:, None] + torch.arange(H)[None]]
                fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                fut[..., 0] = 0.0                                            # the runner hands no label to the model
                p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                pred[a:a + len(idx)] = (p[..., 0] * std + mean).numpy()
        return pred, float(np.abs(pred.astype(np.float64) - y)[y != 0].mean())

    test_win = test_start + np.arange(W)
    for s in args.seeds:                                                     # STID on the full training part
        folders = sorted(glob.glob(f"checkpoints/STID_embedfit/{name}/full_s{s}/*/"))
        if not folders:
            print(f"absent: {name} full seed {s}")
            continue
        tr = np.asarray(data[:int(n * 0.6), :, 0])
        model, info = load(folders[-1])
        pred, m = forecast(model, test_win, float(tr.mean()), float(tr.std()))
        np.save(d / f"forecast_test_full_seed{s}.npy", pred)
        info.update({"dataset": ds, "seed": s, "test_windows": int(W), "test_mae": m})
        json.dump(info, open(d / f"forecast_test_full_seed{s}.json", "w"), indent=2)
        print(json.dumps(info))
    for b in args.days:
        rows, fit = budget_rows(b)
        tr = np.asarray(data[:fit, :, 0])
        mean, std = float(tr.mean()), float(tr.std())
        stop_win = np.arange(fit - H, rows - 2 * H + 1)                      # the 12 target rows are inside the last fifth
        for s in args.seeds:
            folders = sorted(glob.glob(f"checkpoints/STID_budget/{name}/days{b}_s{s}/*/"))
            if not folders:
                print(f"absent: {name} days {b} seed {s}")
                continue
            model, info = load(folders[-1])
            pred, m = forecast(model, test_win, mean, std)
            np.save(d / f"forecast_test_days{b}_seed{s}.npy", pred)
            stop, ms = forecast(model, stop_win, mean, std)
            np.save(d / f"forecast_stop_days{b}_seed{s}.npy", stop)
            info.update({"dataset": ds, "days": b, "seed": s, "rows": rows, "fit_rows": fit, "test_windows": int(W), "test_mae": m,
                         "stop_windows": int(len(stop_win)), "stop_mae": ms})
            json.dump(info, open(d / f"forecast_days{b}_seed{s}.json", "w"), indent=2)
            print(json.dumps(info))
        if b in args.fold_days:
            k = args.folds
            edges = np.linspace(0, fit, k + 1).astype(int)
            oof = np.full((fit, H, N), np.nan, dtype=np.float32)             # window i: first history row i
            info = {"dataset": ds, "days": b, "folds": k, "blocks": []}
            for j in range(k):
                folders = sorted(glob.glob(f"checkpoints/STID_budget/{name}/days{b}_fold{j}of{k}_s0/*/"))
                model, fi = load(folders[-1])
                win = np.arange(int(edges[j]), int(edges[j + 1]) - 2 * H + 1)  # every row of the window is inside the block
                oof[win], m = forecast(model, win, mean, std)
                info["blocks"].append({"block": j, "rows": [int(edges[j]), int(edges[j + 1])], "windows": int(len(win)), "mae_on_the_held_out_block": m, **fi})
            np.save(d / f"forecast_oof_days{b}.npy", oof)
            info["windows_with_a_forecast"] = int(np.isfinite(oof[:, 0, 0]).sum())
            json.dump(info, open(d / f"forecast_oof_days{b}.json", "w"), indent=2)
            print(json.dumps(info))
    return 0


# ------------------------------------------------------------------------------------------------- parts of the selector
def chronos_budget(ds: str):
    """index[first target row] -> position in the stored forecast of the budget windows, or -1."""
    c = root(ds) / "chronos_budget"
    rows, soft = np.load(c / "rows_budget.npy"), np.load(c / "forecast_budget.npy", mmap_mode="r")
    assert len(rows) == len(soft), (len(rows), len(soft))
    index = np.full(int(rows[-1]) + 1, -1, dtype=np.int64)
    index[rows] = np.arange(len(rows))
    return index, soft


def window_part(data, first_target_rows, S, C) -> dict:
    r = np.asarray(first_target_rows)
    raw = np.asarray(data[int(r[0]) - H:int(r[-1]) + H, :, 0])
    o = r - (int(r[0]) - H)
    y = raw[o[:, None] + np.arange(H)[None]]
    return {"rows": r, "y": y.astype(np.float64), "v": y != 0, "S": np.asarray(S, dtype=np.float64), "C": np.asarray(C, dtype=np.float64),
            "hist": raw[o[:, None] + np.arange(-H, 0)[None]],
            "tod": np.asarray(data[r, 0, 1], dtype=np.float64), "dow": np.asarray(data[r, 0, 2], dtype=np.float64)}


def fit_part(ds: str, days: int, data) -> dict:
    index, soft = chronos_budget(ds)
    oof = np.load(root(ds) / "stid" / f"forecast_oof_days{days}.npy", mmap_mode="r")
    win = np.flatnonzero(np.isfinite(oof[:, 0, 0]))                           # first history rows
    win = win[index[win + H] >= 0]
    return window_part(data, win + H, oof[win], soft[index[win + H]])


def stop_part(ds: str, days: int, seed: int, data) -> dict:
    index, soft = chronos_budget(ds)
    rows, fit = budget_rows(days)
    allw = np.arange(fit - H, rows - 2 * H + 1)
    S = np.load(root(ds) / "stid" / f"forecast_stop_days{days}_seed{seed}.npy")
    assert len(S) == len(allw), (len(S), len(allw))
    has = index[allw + H] >= 0
    return window_part(data, allw[has] + H, S[has], soft[index[allw[has] + H]])


def test_part(ds: str, data, S=None) -> dict:
    """The common test windows: the last windows of the test part, those of the stored forecast of Chronos-2."""
    C = np.load(C_TEST[ds], mmap_mode="r")
    n = data.shape[0]
    r = n - H - len(C) + 1 + np.arange(len(C))
    assert int(r[0]) >= n - int(n * 0.2) + H
    return window_part(data, r, np.zeros(C.shape, dtype=np.float32) if S is None else S[len(S) - len(C):], C)


def scale(days: int, data):
    x = np.asarray(data[:budget_rows(days)[1], :, 0], dtype=np.float64)
    x = x[x != 0]
    return float(x.mean()), float(x.std())


def ndir(ds: str, days: int) -> Path:
    return root(ds) / f"neural_days{days}"


def cmd_train(args, basicts: Path) -> int:
    ds, b, form, seed = args.dataset, args.days[0], args.form, args.seed
    out = ndir(ds, b) / f"{form}_s{seed}"
    if (out / "log.json").exists():
        print(f"skip {ds} days {b} {form} seed {seed}")
        return 0
    data = record(ds, basicts)
    return fit_selector(ds, b, form, seed, fit_part(ds, b, data), stop_part(ds, b, seed, data), *scale(b, data), out)


def fit_selector(ds: str, b: int, form: str, seed: int, tr: dict, va: dict, mean: float, std: float, out: Path) -> int:
    import torch
    from pilot.fmroute_neural import BATCH, EPOCHS, SHIFTS, build, inputs, logits_of, mae_logits
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert int(tr["rows"][-1]) + H <= budget_rows(b)[1] and int(va["rows"][-1]) + H <= budget_rows(b)[0], "a window leaves the budget"
    Xv = inputs(va, mean, std)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)           # noqa: E731
    X = t(inputs(tr, mean, std))
    C, S, y, v = (t(np.moveaxis(tr[k], 1, 2).astype(np.float32)) for k in ("C", "S", "y", "v"))
    v = v.bool()
    model = build(tr["y"].shape[2], form).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    log = {"dataset": ds, "days": b, "form": form, "seed": seed, "fit_windows": int(len(tr["rows"])), "choice_windows": int(len(va["rows"])),
           "sensors": int(tr["y"].shape[2]), "mean": mean, "std": std, "device": str(device), "epochs": []}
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
        log["epochs"].append({"epoch": ep, "fit_loss": tot / cnt, "choice": {str(s): mae_logits(lg, s, va) for s in SHIFTS}})
        torch.save(model.state_dict(), out / f"epoch{ep:02d}.pt")
    log["seconds"] = time.time() - t0
    (out / "log.json").write_text(json.dumps(log, indent=1))
    best = min(log["epochs"], key=lambda e: min(e["choice"].values()))
    print(f"run {ds} days {b} {form} seed {seed} seconds {log['seconds']:.0f} fit_windows {log['fit_windows']} choice_windows {log['choice_windows']} "
          f"best choice MAE {min(best['choice'].values()):.4f} at epoch {best['epoch']}")
    return 0


# -------------------------------------------------------------------------------------------------------------- flexst
def cmd_flexst(args) -> int:
    """The masked MAE of each stored forecast of pilot/flexst_budget.py on the last --windows windows of the test part (the common
    test windows), from the record of the FlexST tree.  Writes common_<tag>.json beside each forecast; the table reads them."""
    up = Path(os.environ["NAS_ROOT"]) / "FlexST"
    for ds in args.datasets:
        shape = tuple(json.load(open(up / "data" / "adj_mx" / f"{ds}.json"))["shape"])
        data = np.memmap(up / "data" / "data" / f"{ds}.dat", dtype="float32", mode="r", shape=shape)
        n, Wc = shape[0], args.windows[args.datasets.index(ds)]
        r = n - H - Wc + 1 + np.arange(Wc)
        y = np.asarray(data[int(r[0]):, :, 0])[(r - int(r[0]))[:, None] + np.arange(H)[None]].astype(np.float64)
        v = y != 0
        for f in sorted(glob.glob(str(Path(args.flexst) / ds / "forecast_test_*.npy"))):
            p = np.load(f, mmap_mode="r")
            assert p.shape[0] == int(n * 0.2) - 2 * H + 1, p.shape
            mae = float(np.abs(np.asarray(p[-Wc:], dtype=np.float64) - y)[v].mean())
            tag = os.path.basename(f)[len("forecast_test_"):-4]
            json.dump({"dataset": ds, "tag": tag, "windows": int(Wc), "valid_share": float(v.mean()), "mae": mae},
                      open(Path(args.flexst) / ds / f"common_{tag}.json", "w"), indent=2)
            print(ds, tag, f"{mae:.4f}")
    return 0


def flexst_mae(fx: Path, tag: str, base: dict):
    """The MAE of a FlexST run on the common test windows: from common_<tag>.json, or from the forecast itself; None if absent."""
    Wc = len(base["rows"])
    if (fx / f"common_{tag}.json").exists():
        j = json.load(open(fx / f"common_{tag}.json"))
        assert j["windows"] == Wc and abs(j["valid_share"] - float(base["v"].mean())) < 1e-9, "the common windows differ"
        return j["mae"]
    if (fx / f"forecast_test_{tag}.npy").exists():
        d = dict(base); d["S"] = np.load(fx / f"forecast_test_{tag}.npy")[-Wc:].astype(np.float64)
        return blend(0.0, d)
    return None


# --------------------------------------------------------------------------------------------------------------- table
def blend(w, d: dict) -> float:
    return float(np.abs(w * d["C"] + (1 - w) * d["S"] - d["y"])[d["v"]].mean())


def city_weight(ds: str, days: int, seed: int, data):
    rows, fit = budget_rows(days)
    allw = np.arange(fit - H, rows - 2 * H + 1)
    n_has = int((chronos_budget(ds)[0][np.minimum(allw + H, len(chronos_budget(ds)[0]) - 1)] >= 0).sum())
    if n_has < MIN_FIT:                                                       # at 1 day no early-stop window has a forecast of Chronos-2
        return None, n_has
    d = stop_part(ds, days, seed, data)
    return float(GRID[int(np.argmin([blend(w, d) for w in GRID]))]), int(len(d["rows"]))


def choose(ds: str, days: int) -> dict:
    from pilot.fmroute_neural import EPOCHS, FORMS, SHIFTS
    forms = {}
    for form in FORMS:
        logs = [json.loads((ndir(ds, days) / f"{form}_s{s}" / "log.json").read_text()) for s in SEEDS]
        grid = {(e, s): float(np.mean([lg["epochs"][e - 1]["choice"][str(s)] for lg in logs])) for e in range(1, EPOCHS + 1) for s in SHIFTS}
        e, s = min(grid, key=grid.get)
        forms[form] = {"epoch": e, "shift": s, "choice": grid[(e, s)], "seconds": [lg["seconds"] for lg in logs],
                       "fit_windows": logs[0]["fit_windows"], "choice_windows": logs[0]["choice_windows"]}
    return {"forms": forms, "chosen": min(forms, key=lambda f: forms[f]["choice"])}


def selector(ds: str, days: int, form: str, seed: int, epoch: int, shift: float, d: dict, data) -> float:
    import torch
    from pilot.fmroute_neural import build, inputs, logits_of, mae_logits
    mean, std = scale(days, data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(d["y"].shape[2], form).to(device)
    model.load_state_dict(torch.load(ndir(ds, days) / f"{form}_s{seed}" / f"epoch{epoch:02d}.pt", map_location=device))
    return mae_logits(logits_of(model, inputs(d, mean, std), device), shift, d)


def cell(vals) -> str:
    a = np.array(vals, dtype=np.float64)
    return "absent" if not len(a) else f"{a.mean():.4f}" + (f" ± {a.std(ddof=1):.4f}" if len(a) > 1 else "")


def cmd_table(args, basicts: Path) -> int:
    L = ["# fmroute at the flow cities: STID on a budget of days, Chronos-2, the neural selector and FlexST on the common test windows", "",
         "Masked MAE of the flow, mean of the 12 steps, every valid target (a raw 0 is not valid).  The test part is the last 20 % of the",
         "record.  A model of a budget reads the first b days of the record and nothing else of the city.  T is STID on the full",
         "training part.  P is the best plain blend of the budget (the mean of the two forecasts, or one weight per city).  F is FlexST",
         "(pre-trained on 10 other datasets, one run) with its released fit on the budget.  A value is the mean ± the standard",
         "deviation (ddof = 1) over 3 seeds; sigma_seed is that of T.", ""]
    res, flags = [], {}
    for ds in args.datasets:
        data = record(ds, basicts)
        sd = root(ds) / "stid"
        base = test_part(ds, data)
        Wc = len(base["rows"])
        T = []
        for s in SEEDS:
            d = dict(base); d["S"] = np.load(sd / f"forecast_test_full_seed{s}.npy")[-Wc:].astype(np.float64)
            T.append(blend(0.0, d))
        t, sig = float(np.mean(T)), float(np.std(T, ddof=1))
        Cm = blend(1.0, base)
        fx = Path(args.flexst) / ds
        nofit = flexst_mae(fx, "nofit", base)
        L += [f"## {ds}", "", f"Common test windows: {Wc}.  Valid share of the targets: {base['v'].mean():.4f}.  Full training part: {FULL_DAYS[ds]} days.", "",
              "| Row with no budget | MAE | Against T |", "|---|---|---|",
              f"| T, stid on the full training part | {cell(T)} | +0.00 % |", f"| C, chronos2, zero-shot | {Cm:.4f} | {100 * (Cm / t - 1):+.2f} % |"]
        if nofit is not None:
            L.append(f"| flexst with no fit | {nofit:.4f} | {100 * (nofit / t - 1):+.2f} % |")
        L += ["", "| Days of data | stid | mean of the two forecasts | one weight per city (weights; fit windows) | neural selector (form, epoch, shift; fit, choice windows) | "
              "flexst with a fit | oracle per target (upper bound) | best of our rows against T | P minus selector, in sigma_seed | flexst minus best of our rows, in sigma_seed |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        city = {"dataset": ds, "T": T, "sigma_seed": sig, "C": Cm, "flexst_nofit": nofit, "budgets": {}}
        for b in args.days:
            r = {"stid": [], "mean": [], "weight": [], "oracle": [], "selector": [], "flexst": []}
            ws, fitw = [], 0
            has_sel = (ndir(ds, b) / "one_s0" / "log.json").exists()
            ch = choose(ds, b) if has_sel else None
            for s in SEEDS:
                f = sd / f"forecast_test_days{b}_seed{s}.npy"
                if not f.exists():
                    continue
                d = dict(base); d["S"] = np.load(f)[-Wc:].astype(np.float64)
                r["stid"].append(blend(0.0, d)); r["mean"].append(blend(0.5, d))
                r["oracle"].append(float(np.minimum(np.abs(d["S"] - d["y"]), np.abs(d["C"] - d["y"]))[d["v"]].mean()))
                if (root(ds) / "chronos_budget" / "forecast_budget.npy").exists():
                    w, fitw = city_weight(ds, b, s, data)
                    if w is not None:
                        r["weight"].append(blend(w, d)); ws.append(w)
                if ch:
                    c = ch["forms"][ch["chosen"]]
                    r["selector"].append(selector(ds, b, ch["chosen"], s, c["epoch"], c["shift"], d, data))
                g = flexst_mae(fx, f"days{b}_seed{s}", base)
                if g is not None:
                    r["flexst"].append(g)
            if not r["stid"]:
                continue
            P = min(float(np.mean(r[k])) for k in ("mean", "weight") if len(r[k]))
            ours = min([P, float(np.mean(r["stid"]))] + ([float(np.mean(r["selector"]))] if r["selector"] else []))
            sel = float(np.mean(r["selector"])) if r["selector"] else None
            F = float(np.mean(r["flexst"])) if r["flexst"] else None
            city["budgets"][str(b)] = {"rows": r, "weights": ws, "fit windows of the weight": fitw, "choice": ch, "P": P, "best of our rows": ours,
                                       "plain blend reaches T": bool(P <= t), "selector reaches T": None if sel is None else bool(sel <= t),
                                       "selector below P by more than 2 sigma_seed": None if sel is None else bool(P - sel > 2 * sig),
                                       "selector below flexst": None if sel is None or F is None else bool(sel < F), "flexst": F,
                                       "flexst below our rows by more than 2 sigma_seed": None if F is None else bool(ours - F > 2 * sig)}
            cs = "absent" if not ch else (f"{cell(r['selector'])} ({ch['chosen']}, {ch['forms'][ch['chosen']]['epoch']}, {ch['forms'][ch['chosen']]['shift']:+.2f}; "
                                          f"{ch['forms'][ch['chosen']]['fit_windows']}, {ch['forms'][ch['chosen']]['choice_windows']})")
            L.append(f"| {b} | {cell(r['stid'])} | {cell(r['mean'])} | {cell(r['weight'])} ({ws}; {fitw}) | {cs} | {cell(r['flexst'])} | {cell(r['oracle'])} | "
                     f"{100 * (ours / t - 1):+.2f} % | {'absent' if sel is None else f'{(P - sel) / sig:+.1f}'} | {'absent' if F is None else f'{(F - ours) / sig:+.1f}'} |")
        res.append(city)
        B = city["budgets"]
        Fs = sorted((int(k), v["flexst"]) for k, v in B.items() if v["flexst"] is not None)

        def below_f(k, v):   # the selector against FlexST at the same budget, or at the next larger budget that has a FlexST row
            nxt = [f for kk, f in Fs if kk >= int(k)]
            return bool(nxt) and float(np.mean(v["rows"]["selector"])) < nxt[0]
        ok = lambda k, v: bool(v["selector reaches T"] and v["selector below P by more than 2 sigma_seed"] and below_f(k, v))   # noqa: E731
        flags[ds] = {"plain_14": any(v["plain blend reaches T"] for k, v in B.items() if int(k) <= 14),
                     "flexst rows": len(Fs),
                     "pass_21": any(ok(k, v) for k, v in B.items() if int(k) <= 21) if Fs else None,
                     "pass_28": any(ok(k, v) for k, v in B.items() if int(k) <= 28) if Fs else None,
                     "flexst_every": all(v["flexst below our rows by more than 2 sigma_seed"] for v in B.values() if v["flexst"] is not None) if Fs else None}
        L += ["", f"Lines at this city: {json.dumps(flags[ds])}", ""]
    f = list(flags.values())
    lines = {"reference, no case in error": all(x["flexst_every"] for x in f) if all(x["flexst_every"] is not None for x in f) else None,
             "no room for a method": all(x["plain_14"] for x in f),
             "selector": None if any(x["pass_21"] is None for x in f) else "pass" if all(x["pass_21"] for x in f) else "weak pass" if all(x["pass_28"] for x in f) or any(x["pass_21"] for x in f) else "stop"}
    L += [f"**Lines: {json.dumps(lines)}**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"lines": lines, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("rows", "stid", "train", "table", "flexst"))
    ap.add_argument("--windows", nargs="+", type=int, help="flexst: the number of common test windows per city of --datasets")
    ap.add_argument("--dataset", choices=sorted(NAME))
    ap.add_argument("--datasets", nargs="+", choices=sorted(NAME), default=sorted(NAME))
    ap.add_argument("--days", nargs="+", type=int, default=[1, 3, 7, 14, 21, 28])
    ap.add_argument("--fold-days", nargs="+", type=int, default=[14, 21, 28])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--max-days", type=int, default=28)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--form")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    ap.add_argument("--flexst", default="results/fmroute/flexst_in12_out12/budget")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "rows":
        return cmd_rows(args)
    if args.cmd == "stid":
        return cmd_stid(args)
    if args.cmd == "flexst":
        return cmd_flexst(args)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS")
    return {"train": cmd_train, "table": cmd_table}[args.cmd](args, basicts)


if __name__ == "__main__":
    raise SystemExit(main())
