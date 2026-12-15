"""fmroute with STID of 288 input steps: the forecasts of the stored runs, the table against the better input length, and the
neural selector that reads STID with the input length of each budget.

    cd <repo> && python -m pilot.fmroute_long forecast --dataset pems08          (the BasicTS venv)
    python -m pilot.fmroute_long table --datasets pems04 pems08 metrla pemsbay --out results/fmroute/compare/LONG_INPUT.md
    python -m pilot.fmroute_long length --dataset pems08 --days 28               (the input length that the table chose)
    python -m pilot.fmroute_long folds --dataset pems08 --days 28                (the BasicTS venv; held-out forecasts of the fold models)
    python -m pilot.fmroute_long select --dataset pems08 --days 28               (a GPU; trains the selector and scores it)
    python -m pilot.fmroute_long lines --out results/fmroute/compare/LONG_INPUT_SELECTOR.md

Plan: Survey/experiments/fmroute-plan.md, Section 12.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

H, LONG = 12, 288
LENGTHS, SEEDS = (12, LONG), (0, 1, 2)
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
FOLDS = 5
TABLE = Path("results/fmroute/compare/LONG_INPUT.json")
MARGIN = 0.02                                    # line B of the plan
CITY = {
    "pems04": {"name": "PEMS04", "train": 0.6, "val": 0.2, "days": (7, 14, 21, 28), "old": (21, 28),
               "chronos": "results/localfit/pems04_h12/frozen/chronos2_joint/forecast_test.npy", "T12": 18.3609, "C": 18.5449, "T288_all": (18.073, 0.018)},
    "pems08": {"name": "PEMS08", "train": 0.6, "val": 0.2, "days": (7, 14, 21, 28), "old": (14, 21, 28),
               "chronos": "results/fmroute/pems08_h12/frozen/chronos2_joint/forecast_test.npy", "T12": 14.1446, "C": 14.5944, "T288_all": (13.572, 0.016)},
    "metrla": {"name": "METR-LA", "train": 0.7, "val": 0.1, "days": (7, 14, 30, 45), "old": (30, 45),
               "chronos": "results/fmresid/metrla_h12/chronos/forecast_test.npy", "T12": 3.1254, "C": 3.2189},
    "pemsbay": {"name": "PEMS-BAY", "train": 0.7, "val": 0.1, "days": (7, 14, 30, 45), "old": (30, 45),
                "chronos": "results/fmresid/pemsbay_h12/chronos/forecast_test.npy", "T12": 1.5654, "C": 1.5698},
    "pems03": {"name": "PEMS03", "train": 0.6, "val": 0.2, "days": (7, 14, 21, 28)},
    "pems07": {"name": "PEMS07", "train": 0.6, "val": 0.2, "days": (7, 14, 21, 28)},
}
SCORED = ("pems04", "pems08", "metrla", "pemsbay")


def root(ds: str) -> Path:
    return Path("results/fmroute") / f"{ds}_in{LONG}_out12"


def record(ds: str, basicts: Path):
    d = basicts / "datasets" / CITY[ds]["name"]
    return np.memmap(d / "data.dat", dtype="float32", mode="r", shape=tuple(json.load(open(d / "desc.json"))["shape"]))


def budget_rows(days: int):
    return 288 * days, int(288 * days * 0.8)


def stop_targets(days: int) -> np.ndarray:
    """First target row of each early-stop window: the 12 target rows are inside the last fifth of the budget."""
    rows, fit = budget_rows(days)
    return np.arange(fit, rows - H + 1)


def part_targets(ds: str, n: int, part: str) -> np.ndarray:
    """First target rows of the windows of the 12-step setting, so that the targets do not depend on the input length."""
    test = int(n * 0.2)
    if part == "test":
        return np.arange(n - test + H, n - H + 1)
    val = int(n * CITY[ds]["val"])
    return np.arange(n - test - val + H, n - test - H + 1)


def log_targets(ds: str, n: int, folder: str) -> np.ndarray:
    """First target rows of the validation windows of the training log: the dataset with overlap=True starts 11 targets earlier and ends 12 later."""
    t = part_targets(ds, n, "val")
    return np.arange(t[0] - H + 1, t[-1] + H + 1) if "STID_inputlen" in folder else t


def common_count(n: int) -> int:
    return n - int(n * 0.8) - 96 - H + 1                                # the test windows of pilot.fmroute.split_rows


def run_folder(ds: str, length: int, days: int, seed: int, fold: str = "") -> str:
    """The BasicTS checkpoint folder of a run; days = 0 is the full training part."""
    name, flow = CITY[ds]["name"], ds.startswith("pems0")
    if fold:
        sub = f"STID_budget/{name}/" + (f"in{length}_" if length != 12 else "") + f"days{days}{fold}_s{seed}"
    elif days == 0:
        sub = f"STID_embedfit/{name}/full_s{seed}" if length == 12 and flow else f"STID_inputlen/{name}/in{length}_s{seed}"
    elif length == 12:
        sub = f"STID_budget/{name}/days{days}_s{seed}" if flow else f"STID_resid/{name}/stock_days{days}_s{seed}"
    else:
        sub = f"STID_budget/{name}/in{length}_days{days}_s{seed}"
    return sub


def load_run(ds: str, length: int, days: int, seed: int, basicts: Path, sensors: int, device, fold: str = ""):
    import torch
    if str(basicts) not in sys.path:
        sys.path.insert(0, str(basicts))
    from baselines.STID.arch import STID
    folders = sorted(glob.glob(str(basicts / "checkpoints" / run_folder(ds, length, days, seed, fold) / "*" / "")))
    if not folders or not os.path.exists(os.path.join(folders[-1], "STID_best_val_MAE.pt")):
        return None, None
    model = STID(num_nodes=sensors, input_len=length, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                 if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
    state = torch.load(os.path.join(folders[-1], "STID_best_val_MAE.pt"), map_location="cpu")
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    logs = sorted(glob.glob(os.path.join(folders[-1], "training_log*.log")))
    vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
    return model.eval().to(device), {"run": folders[-1], "epochs": len(vals), "best_epoch": int(np.argmin(vals)) + 1, "val_mae_best_of_the_log": min(vals)}


def forecast(model, data, targets: np.ndarray, length: int, mean: float, std: float, device) -> np.ndarray:
    import torch
    lo, hi = int(targets[0]) - length, int(targets[-1]) + H
    seg = torch.from_numpy(np.array(data[lo:hi, :, :3])).to(device)
    seg[..., 0] = (seg[..., 0] - mean) / std
    out = np.empty((len(targets), H, data.shape[1]), dtype=np.float32)
    back, ahead = torch.arange(-length, 0, device=device), torch.arange(H, device=device)
    with torch.no_grad():
        for a in range(0, len(targets), 64):
            t = torch.from_numpy(targets[a:a + 64] - lo).to(device)
            fut = seg[t[:, None] + ahead].clone()
            fut[..., 0] = 0.0
            p = model(history_data=seg[t[:, None] + back], future_data=fut, batch_seen=None, epoch=None, train=False)
            out[a:a + len(t)] = (p[..., 0] * std + mean).cpu().numpy()
    return out


def targets_of(data, targets: np.ndarray) -> np.ndarray:
    lo = int(targets[0])
    return np.asarray(data[lo:int(targets[-1]) + H, :, 0])[(targets - lo)[:, None] + np.arange(H)].astype(np.float64)


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.abs(pred.astype(np.float64) - y)[y != 0].mean())


def cmd_forecast(args, basicts: Path) -> int:
    import torch
    ds = args.dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = record(ds, basicts)
    n, sensors = data.shape[0], data.shape[1]
    out = root(ds) / "stid"
    out.mkdir(parents=True, exist_ok=True)
    test, common = part_targets(ds, n, "test"), common_count(n)
    y_test = targets_of(data, test)
    missing = 0
    for days in [0] + list(args.days or CITY[ds]["days"]):
        fit = int(n * CITY[ds]["train"]) if days == 0 else budget_rows(days)[1]
        x = np.asarray(data[:fit, :, 0])
        mean, std = float(x.mean()), float(x.std())
        check = part_targets(ds, n, "val") if days == 0 else stop_targets(days)
        y_check = targets_of(data, check)
        for length in args.lengths:
            for seed in args.seeds:
                tag = f"in{length}_" + (f"days{days}" if days else "full") + f"_seed{seed}"
                if (out / f"{tag}.json").exists():
                    continue
                model, info = load_run(ds, length, days, seed, basicts, sensors, device)
                if model is None:
                    print(f"absent: {ds} {tag}")
                    missing += 1
                    continue
                p, c = forecast(model, data, test, length, mean, std, device), forecast(model, data, check, length, mean, std, device)
                logged = mae(c, y_check)
                if not days:
                    t = log_targets(ds, n, info["run"])
                    logged = mae(forecast(model, data, t, length, mean, std, device), targets_of(data, t))
                np.save(out / f"test_{tag}.npy", p[-common:])
                if days:
                    np.save(out / f"stop_{tag}.npy", c)
                info.update(dataset=ds, input_len=length, days=days, seed=seed, test_windows=len(test), test_mae=mae(p, y_test), common_windows=common,
                            common_mae=mae(p[-common:], y_test[-common:]), check_windows=len(check), check_mae=mae(c, y_check), log_windows_mae=logged)
                (out / f"{tag}.json").write_text(json.dumps(info, indent=2))
                print(json.dumps({k: info[k] for k in ("dataset", "input_len", "days", "seed", "best_epoch", "val_mae_best_of_the_log", "log_windows_mae", "check_mae", "common_mae")}))
    return 1 if missing and not args.partial else 0


def chronos_budget(ds: str, n: int):
    """(position of a first target row in the stored forecast of Chronos-2, or -1; that forecast) for the windows of the training part."""
    pos = np.full(n, -1, dtype=np.int64)
    if ds.startswith("pems0"):
        d = Path("results/fmroute") / f"{ds}_in12_out12" / "chronos_budget"
        rows = np.load(d / "rows_budget.npy")
        pos[rows] = np.arange(len(rows))
        return pos, np.load(d / "forecast_budget.npy", mmap_mode="r")
    d = Path("results/fmteacher") / f"{ds}_in12_out12" / "teacher"
    index = np.load(d / "index_train.npy")
    pos[H:H + len(index)] = index                                      # window i has its first target row at 12 + i
    return pos, np.load(d / "soft_train.npy", mmap_mode="r")


def blend_mae(w: float, C: np.ndarray, S: np.ndarray, y: np.ndarray) -> float:
    return float(np.abs(w * C + (1 - w) * S - y)[y != 0].mean())


def cell(v) -> str:
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"


def old_selector(ds: str) -> dict:
    """days -> MAE per seed of the stored selector, which reads STID with 12 input steps."""
    c = Path("results/fmroute/compare")
    if ds.startswith("pems0"):
        b = next(x for x in json.load(open(c / "FLOW_BUDGET.json"))["cities"] if x["dataset"] == ds)["budgets"]
        return {int(k): v["rows"]["selector"] for k, v in b.items() if v["rows"]["selector"]}
    return {r["days"]: r["selector"] for r in json.load(open(c / "BUDGET_NEURAL_TEST.json"))["rows"] if r["dataset"] == ds}


def cmd_table(args, basicts: Path) -> int:
    L = ["# fmroute: STID with 288 input steps as the bar and as the trained side of the blend", "",
         "Masked MAE, mean of the 12 steps, on the common test windows, mean ± the standard deviation (ddof = 1) over 3 seeds.  T12 and T288:",
         "STID with 12 or 288 input steps on the full training part.  T*: the one with the lower mean validation MAE.  A budget reads the",
         "first b days of the record.  L(b): the input length with the lower mean early-stop MAE at that budget.  P*(b): the better plain",
         "blend of Chronos-2 (zero-shot) and STID with L(b) steps.", ""]
    res = []
    for ds in args.datasets:
        c, data, sd = CITY[ds], record(ds, basicts), root(ds) / "stid"
        n = data.shape[0]
        common = common_count(n)
        y = targets_of(data, part_targets(ds, n, "test")[-common:])
        C = np.load(c["chronos"], mmap_mode="r")
        C = np.asarray(C[len(C) - common:], dtype=np.float64)
        pos, soft = chronos_budget(ds, n)
        info = lambda length, b: [json.loads((sd / (f"in{length}_" + (f"days{b}" if b else "full") + f"_seed{s}.json")).read_text()) for s in SEEDS]   # noqa: E731
        full = {length: info(length, 0) for length in LENGTHS}
        T = {length: [r["common_mae"] for r in full[length]] for length in LENGTHS}
        val = {length: [r["check_mae"] for r in full[length]] for length in LENGTHS}
        star = min(LENGTHS, key=lambda length: np.mean(val[length]))
        t, sig, cm = float(np.mean(T[star])), float(np.std(T[star], ddof=1)), mae(C, y)
        gaps = [abs(r["log_windows_mae"] - r["val_mae_best_of_the_log"]) for length in LENGTHS for r in full[length]]
        L += [f"## {ds}", "", f"Common test windows: {common}.  L* = {star} steps.  T* = {t:.4f}, sigma* = {sig:.4f}.", "",
              "| Row with no budget | Validation MAE | Test MAE | Against T* |", "|---|---|---|---|"]
        L += [f"| T{length} | {cell(val[length])} | {cell(T[length])} | {100 * (np.mean(T[length]) / t - 1):+.2f} % |" for length in LENGTHS]
        L += [f"| Chronos-2, zero-shot | | {cm:.4f} | {100 * (cm / t - 1):+.2f} % |", "",
              "| Days | Early-stop MAE, 12 / 288 | L(b) | STID, 12 | STID, 288 | Mean blend, 12 | Mean blend, 288 | Weight blend, 12 | Weight blend, 288 (weights of Chronos-2) "
              "| Oracle per target, L(b) | P*(b) | P*(b) against T* | At or below T* |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        budgets = {}
        for b in c["days"]:
            rows, has = stop_targets(b), None
            has = pos[rows] >= 0
            ys, Cs = targets_of(data, rows[has]), np.asarray(soft[pos[rows[has]]], dtype=np.float64)
            r = {}
            for length in LENGTHS:
                inf = info(length, b)
                gaps += [abs(i["log_windows_mae"] - i["val_mae_best_of_the_log"]) for i in inf]
                q = {"stop": [i["check_mae"] for i in inf], "stid": [], "mean": [], "weight": [], "oracle": [], "weights": []}
                for s in SEEDS:
                    S = np.load(sd / f"test_in{length}_days{b}_seed{s}.npy").astype(np.float64)
                    Ss = np.load(sd / f"stop_in{length}_days{b}_seed{s}.npy")[has].astype(np.float64)
                    w = float(GRID[int(np.argmin([blend_mae(g, Cs, Ss, ys) for g in GRID]))])
                    q["stid"].append(blend_mae(0.0, C, S, y)); q["mean"].append(blend_mae(0.5, C, S, y)); q["weight"].append(blend_mae(w, C, S, y))
                    q["oracle"].append(float(np.minimum(np.abs(S - y), np.abs(C - y))[y != 0].mean())); q["weights"].append(w)
                r[length] = q
            lb = min(LENGTHS, key=lambda length: np.mean(r[length]["stop"]))
            P = min(float(np.mean(r[lb][k])) for k in ("mean", "weight"))
            budgets[b] = {"rows": {str(k): v for k, v in r.items()}, "L": lb, "P": P, "fit windows of the weight": int(has.sum()), "reaches": bool(P <= t)}
            a, z = r[12], r[LONG]
            L.append(f"| {b} | {np.mean(a['stop']):.4f} / {np.mean(z['stop']):.4f} | {lb} | {cell(a['stid'])} | {cell(z['stid'])} | {cell(a['mean'])} | {cell(z['mean'])} | "
                     f"{cell(a['weight'])} | {cell(z['weight'])} ({', '.join(f'{w:.2f}' for w in z['weights'])}) | {np.mean(r[lb]['oracle']):.4f} | {P:.4f} | {100 * (P / t - 1):+.2f} % | {P <= t} |")
        old = {b: v for b, v in old_selector(ds).items() if b in c["old"]}
        L += ["", "| Stored selector with STID of 12 steps, days | MAE | Against T12 | Against T* | At or below T* |", "|---|---|---|---|---|"]
        L += [f"| {b} | {cell(v)} | {100 * (np.mean(v) / np.mean(T[12]) - 1):+.2f} % | {100 * (np.mean(v) / t - 1):+.2f} % | {np.mean(v) <= t} |" for b, v in sorted(old.items())]
        last = c["days"][-1]
        line_b = bool(budgets[last]["P"] <= (1 + MARGIN) * t)
        k1 = (abs(np.mean(T[12]) - c["T12"]) < (6e-4 if ds.startswith("pems0") else 2 * max(np.std(T[12], ddof=1), {"metrla": 0.0049, "pemsbay": 0.0011}.get(ds, 0)))) and abs(cm - c["C"]) < 6e-4
        checks = {"K1": bool(k1), "K2": bool(max(gaps) < 1e-3), "largest gap of K2": max(gaps)}
        if "T288_all" in c:
            m, s = c["T288_all"]
            now = [i["test_mae"] for i in full[LONG]]
            checks.update(K3=bool(abs(np.mean(now) - m) <= 2 * max(s, float(np.std(now, ddof=1)))), T288_on_all_test_windows=cell(now))
        reach = [b for b in c["days"] if budgets[b]["reaches"]]
        L += ["", f"Smallest budget at which P*(b) reaches T*: {min(reach) if reach else 'none'}.  Line B at {last} days: {100 * (budgets[last]['P'] / t - 1):+.2f} %, {'continue' if line_b else 'no'}.",
              f"Checks: {checks}", ""]
        res.append({"dataset": ds, "L_star": star, "T": T, "val": val, "T_star": t, "sigma_star": sig, "chronos2": cm, "budgets": budgets, "old selector": old, "line B": line_b, "checks": checks})
    count = sum(r["line B"] for r in res)
    verdict = "continue" if count >= 2 else "stop"
    L += [f"**Line B: {verdict} ({count} of {len(res)} cities at most {100 * MARGIN:.0f} % above T* at the largest budget).**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"line B": verdict, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def stage1(ds: str) -> dict:
    return next(c for c in json.loads(TABLE.read_text())["cities"] if c["dataset"] == ds)


def chosen_length(ds: str, days: int) -> int:
    return int(stage1(ds)["budgets"][str(days)]["L"])


def cmd_length(args, basicts: Path) -> int:
    print(chosen_length(args.dataset, args.days[0]))
    return 0


def cmd_folds(args, basicts: Path) -> int:
    import torch
    ds, data = args.dataset, record(args.dataset, basicts)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for days in args.days:
        length, fit = chosen_length(ds, days), budget_rows(days)[1]
        x = np.asarray(data[:fit, :, 0])
        mean, std = float(x.mean()), float(x.std())
        edges = np.linspace(0, fit, FOLDS + 1).astype(int)
        for seed in args.seeds:
            f = root(ds) / "stid" / f"oof_in{length}_days{days}_seed{seed}"
            if f.with_suffix(".json").exists():
                continue
            rows, preds, blocks = [], [], []
            for k in range(FOLDS):
                model, info = load_run(ds, length, days, seed, basicts, data.shape[1], device, fold=f"_fold{k}of{FOLDS}target")
                if model is None:
                    print(f"absent: {ds} in{length} days {days} fold {k} seed {seed}")
                    return 1
                t = np.arange(max(int(edges[k]), length), int(edges[k + 1]) - H + 1)
                p = forecast(model, data, t, length, mean, std, device)
                rows.append(t); preds.append(p)
                blocks.append({"block": k, "windows": len(t), "mae": mae(p, targets_of(data, t)), **info})
            np.save(f"{f}_rows.npy", np.concatenate(rows)); np.save(f"{f}.npy", np.concatenate(preds))
            f.with_suffix(".json").write_text(json.dumps({"dataset": ds, "input_len": length, "days": days, "seed": seed, "blocks": blocks}, indent=2))
            print(f"{ds} in{length} days {days} seed {seed} held-out MAE per block", [round(b["mae"], 4) for b in blocks])
    return 0


def cmd_select(args, basicts: Path) -> int:
    import torch
    from pilot.fmroute_flow import fit_selector, scale, window_part
    from pilot.fmroute_neural import EPOCHS, FORMS, SHIFTS, build, inputs, logits_of, mae_logits
    ds, data = args.dataset, record(args.dataset, basicts)
    n, sd = data.shape[0], root(ds) / "stid"
    common = common_count(n)
    pos, soft = chronos_budget(ds, n)
    C = np.load(CITY[ds]["chronos"], mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for days in args.days:
        length = chosen_length(ds, days)
        mean, std = scale(days, data)
        rows = stop_targets(days)
        has = pos[rows] >= 0
        logs = {}
        for seed in SEEDS:
            f = sd / f"oof_in{length}_days{days}_seed{seed}"
            r = np.load(f"{f}_rows.npy")
            keep = pos[r] >= 0
            tr = window_part(data, r[keep], np.load(f"{f}.npy", mmap_mode="r")[keep], soft[pos[r[keep]]])
            va = window_part(data, rows[has], np.load(sd / f"stop_in{length}_days{days}_seed{seed}.npy")[has], soft[pos[rows[has]]])
            for form in FORMS:
                out = root(ds) / f"neural_days{days}" / f"{form}_s{seed}"
                if not (out / "log.json").exists():
                    fit_selector(ds, days, form, seed, tr, va, mean, std, out)
                logs[form, seed] = json.loads((out / "log.json").read_text())
        forms = {}
        for form in FORMS:
            grid = {(e, s): float(np.mean([logs[form, k]["epochs"][e - 1]["choice"][str(s)] for k in SEEDS])) for e in range(1, EPOCHS + 1) for s in SHIFTS}
            e, s = min(grid, key=grid.get)
            forms[form] = {"epoch": e, "shift": s, "choice": grid[e, s], "test": []}
        for seed in SEEDS:
            d = window_part(data, part_targets(ds, n, "test")[-common:], np.load(sd / f"test_in{length}_days{days}_seed{seed}.npy"), C[len(C) - common:])
            X = inputs(d, mean, std)
            for form, c in forms.items():
                model = build(data.shape[1], form).to(device)
                model.load_state_dict(torch.load(root(ds) / f"neural_days{days}" / f"{form}_s{seed}" / f"epoch{c['epoch']:02d}.pt", map_location=device))
                c["test"].append(mae_logits(logits_of(model, X, device), c["shift"], d))
        best = min(forms, key=lambda f: forms[f]["choice"])
        info = {"dataset": ds, "days": days, "input_len": length, "chosen": best, "forms": forms, "fit_windows": logs[best, 0]["fit_windows"],
                "choice_windows": logs[best, 0]["choice_windows"], "seconds": float(np.mean([v["seconds"] for v in logs.values()]))}
        (root(ds) / f"selector_days{days}.json").write_text(json.dumps(info, indent=2))
        print(json.dumps({k: info[k] for k in ("dataset", "days", "input_len", "chosen", "fit_windows", "choice_windows")}), forms[best]["test"])
    return 0


def cmd_lines(args, basicts: Path) -> int:
    L = ["# fmroute: the neural selector with STID of the input length that the early-stop windows choose", "",
         "Masked MAE, mean of the 12 steps, on the common test windows, mean ± the standard deviation (ddof = 1) over 3 seeds; selector seed k",
         "reads fold seed k and STID seed k.  T*, sigma*, L(b) and P*(b) come from LONG_INPUT.json.  The form, the epoch and the shift are",
         "chosen on the early-stop windows of the budget.", "",
         "| City | Days | L(b) | T* | P*(b) | Selector | Against T* | P*(b) minus selector, in sigma* | Below P*(b) by more than 2 sigma* | Reach | Stored selector, STID of 12 steps | Form, epoch, shift | Fit, choice windows |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    res, reached = [], {}
    for ds in args.datasets:
        c = stage1(ds)
        t, sig = c["T_star"], c["sigma_star"]
        for f in sorted(root(ds).glob("selector_days*.json")):
            r = json.loads(f.read_text())
            P, old = c["budgets"][str(r["days"])]["P"], c["old selector"].get(str(r["days"]))
            q = r["forms"][r["chosen"]]
            m = float(np.mean(q["test"]))
            below = bool(P - m > 2 * sig)
            reach = bool(m <= t and below)
            if reach:
                reached.setdefault(ds, r["days"])
            res.append({**r, "T_star": t, "sigma_star": sig, "P": P, "selector": q["test"], "reach": reach})
            L.append(f"| {ds} | {r['days']} | {r['input_len']} | {t:.4f} | {P:.4f} | {cell(q['test'])} | {100 * (m / t - 1):+.2f} % | {(P - m) / sig:+.1f} | {below} | {reach} | "
                     f"{cell(old) if old else ''} | {r['chosen']}, {q['epoch']}, {q['shift']:+.2f} | {r['fit_windows']}, {r['choice_windows']} |")
    verdict = "pass" if len(reached) >= 3 else "between the lines" if len(reached) == 2 else "stop"
    L += ["", f"Smallest budget with a reach, per city: {reached}.", "", f"**Line of stage 2: {verdict} ({len(reached)} of {len(args.datasets)} cities).**", ""]
    out = Path(args.out)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"line": verdict, "reached": reached, "rows": res}, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("forecast")
    p.add_argument("--dataset", required=True, choices=sorted(CITY)); p.add_argument("--days", nargs="+", type=int, default=None)
    p.add_argument("--lengths", nargs="+", type=int, default=list(LENGTHS)); p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--partial", action="store_true", help="an absent run is not an error")
    p = sub.add_parser("table")
    p.add_argument("--datasets", nargs="+", default=list(SCORED), choices=SCORED); p.add_argument("--out", required=True)
    for name in ("length", "folds", "select"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, choices=sorted(CITY)); p.add_argument("--days", nargs="+", type=int, required=True)
        if name == "folds":
            p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p = sub.add_parser("lines")
    p.add_argument("--datasets", nargs="+", default=list(SCORED), choices=SCORED); p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS").resolve()
    return {"forecast": cmd_forecast, "table": cmd_table, "length": cmd_length, "folds": cmd_folds, "select": cmd_select, "lines": cmd_lines}[args.cmd](args, basicts)


if __name__ == "__main__":
    raise SystemExit(main())
