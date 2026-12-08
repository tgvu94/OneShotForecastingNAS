"""fmresid: STID trained on the first k days of a city to correct the forecast of zero-shot Chronos-2
(Survey/experiments/fmresid-plan.md).

    python -m pilot.fmresid rows --dataset metrla --days 45 --out results/fmresid/metrla_h12/chronos
    (the job runs python -m pilot.fmroute chronos --rows-file on rows_budget.npy and rows_test.npy)
    python -m pilot.fmresid forecast --dataset metrla --root results/fmresid/metrla_h12 --arms resid add stock --days 7 14 30 45
    python -m pilot.fmresid table --roots results/fmresid/metrla_h12 results/fmresid/pemsbay_h12 \
        --budget results/fmroute/compare/BUDGET_TEST.json --neural results/fmroute/compare/BUDGET_NEURAL_TEST.json \
        --stored results/calibration --out results/fmresid/compare/LINES.md

rows      the first target rows that need a forecast of Chronos-2: every window of the first DAYS days (the training and the
          early-stop windows of every budget up to DAYS), rows_budget.npy; every window of the published test part, rows_test.npy
forecast  (GPU or CPU; the BasicTS venv) the best checkpoint of each run of pilot/basicts_stid_resid.py on the published test
          part and on the early-stop windows of its budget.  Writes ROOT/forecasts/<arm>_days<k>_seed<s>.json: the masked MAE on
          the common test windows of pilot.fmroute (the last windows of the published test part), on the published test part and on
          the early-stop windows, with the best val/MAE of the training log as a check of the input path.  With --keep, also the
          forecast of the common test windows as .npy (float32).
table     (Nibi, numpy only) the lines of the plan from the .json files of the roots, the budget table of fmroute (T, sigma_seed,
          STID on k days, the plain blends), the neural selector of fmroute, and the stored joint forecast of Chronos-2 (check R0a)
A masked MAE counts every target that is finite and not 0, in the raw unit (mph), mean of the 12 steps.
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

from pilot.fmroute import HORIZON, WINDOW, load_raw, split_rows, window_view

H = 12
BASICTS = {"metrla": "METR-LA", "pemsbay": "PEMS-BAY"}
ARMS = ("resid", "add", "stock")
DAYS = (7, 14, 30, 45)
MAIN = "resid"
LINE_DAYS = 30


def masked_mae(f: np.ndarray, y: np.ndarray) -> float:
    v = np.isfinite(y) & (y != 0)
    return float(np.abs(f.astype(np.float64) - y)[v].mean())


def test_rows(n: int) -> np.ndarray:
    """First target row of every window of the published test part (BasicTS split 0.7 / 0.1 / 0.2, 12 in and 12 out)."""
    test_len = int(n * 0.2)
    return (n - test_len) + H + np.arange(test_len - 2 * H + 1)


def cmd_rows(args) -> int:
    n = len(load_raw(args.dataset))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = H + np.arange(288 * args.days - 2 * H + 1)                 # window i of the budget: first target row 12 + i
    test = test_rows(n)
    np.save(out / "rows_budget.npy", budget)
    np.save(out / "rows_test.npy", test)
    info = {"dataset": args.dataset, "rows": int(n), "days": args.days, "budget_windows": int(len(budget)),
            "budget_first_target_rows": [int(budget[0]), int(budget[-1])], "test_windows": int(len(test)),
            "test_first_target_rows": [int(test[0]), int(test[-1])]}
    (out / "rows.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


def cmd_forecast(args) -> int:
    import torch
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS").resolve()
    sys.path.insert(0, str(basicts))
    from baselines.STID.arch import STID                                 # noqa: E402

    name = BASICTS[args.dataset]
    root = Path(args.root).resolve()
    shape = tuple(json.load(open(basicts / "datasets" / name / "desc.json"))["shape"])
    data = np.memmap(basicts / "datasets" / name / "data.dat", dtype="float32", mode="r", shape=shape)
    n, N = shape[0], shape[1]
    ch = root / "chronos"
    fc = {p: np.load(ch / f"forecast_{p}.npy", mmap_mode="r") for p in ("budget", "test")}
    pos = {p: {int(r): j for j, r in enumerate(np.load(ch / f"rows_{p}.npy"))} for p in ("budget", "test")}
    common = len(split_rows(n, WINDOW, HORIZON, "test"))
    out = root / "forecasts"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for days in args.days:
        rows, fit_rows = 288 * days, int(288 * days * 0.8)
        tr = np.asarray(data[:fit_rows, :, 0])
        mean, std = float(tr.mean()), float(tr.std())
        for arm in args.arms:
            for seed in args.seeds:
                f_json = out / f"{arm}_days{days}_seed{seed}.json"
                if f_json.exists() and not args.again:
                    continue
                folders = sorted(glob.glob(str(basicts / "checkpoints" / "STID_resid" / name / f"{arm}_days{days}_s{seed}" / "*" / "")))
                if not folders or not glob.glob(os.path.join(folders[-1], "STID_best_val_MAE.pt")):
                    print(f"no checkpoint: {arm} days {days} seed {seed}")
                    continue
                folder = folders[-1]
                model = STID(num_nodes=N, input_len=H, input_dim=4 if arm == "resid" else 3, embed_dim=32, output_len=H, num_layer=3,
                             if_node=True, node_dim=32, if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32,
                             time_of_day_size=288, day_of_week_size=7)
                state = torch.load(os.path.join(folder, "STID_best_val_MAE.pt"), map_location="cpu")
                model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                model.eval().to(dev)
                logs = sorted(glob.glob(os.path.join(folder, "training_log*.log")))
                vals = [float(x) for x in re.findall(r"val/MAE: ([0-9.]+)", open(logs[-1]).read())]
                info = {"dataset": args.dataset, "arm": arm, "days": days, "seed": seed, "run": folder, "rows": rows,
                        "fit_rows": fit_rows, "scaler": [mean, std], "epochs": len(vals), "best_epoch": int(np.argmin(vals)) + 1,
                        "val_mae_best_of_the_log": min(vals)}
                stop0 = fit_rows - H                                                 # first early-stop window
                for part, start, w, src in (("stop", stop0, rows - 2 * H + 1 - stop0, "budget"),
                                            ("test", n - int(n * 0.2), int(n * 0.2) - 2 * H + 1, "test")):
                    seg = np.array(data[start:start + w + 2 * H - 1, :, :3])
                    y = seg[..., 0][np.arange(w)[:, None] + H + np.arange(H)[None]].astype(np.float64)
                    seg[..., 0] = (seg[..., 0] - mean) / std
                    first = start + H + np.arange(w)
                    idx = np.array([pos[src][int(r)] for r in first])
                    pred = np.empty((w, H, N), dtype=np.float32)
                    with torch.no_grad():
                        for a in range(0, w, 256):
                            b = min(a + 256, w)
                            hist = seg[np.arange(a, b)[:, None] + np.arange(H)[None]]                     # [B, 12, N, 3]
                            c = np.nan_to_num((np.asarray(fc[src][idx[a:b]], dtype=np.float32) - mean) / std)  # [B, 12, N]
                            x = torch.from_numpy(np.concatenate([hist, c[..., None]], axis=-1)).to(dev)
                            fut = torch.zeros_like(x)
                            p = model(history_data=x, future_data=fut, batch_seen=None, epoch=None, train=False)[..., 0]
                            if arm != "stock":
                                p = p + x[..., 3]
                            pred[a:b] = (p.cpu().numpy() * std + mean)
                    info[f"{part}_windows"] = int(w)
                    info[f"{part}_mae"] = masked_mae(pred, y)
                    if part == "test":
                        info["common_windows"] = int(common)
                        info["common_mae"] = masked_mae(pred[w - common:], y[w - common:])
                        if args.keep:
                            np.save(out / f"{arm}_days{days}_seed{seed}.npy", pred[w - common:])
                f_json.write_text(json.dumps(info, indent=2))
                print(json.dumps({k: info[k] for k in ("arm", "days", "seed", "best_epoch", "val_mae_best_of_the_log", "stop_mae", "common_mae")}))
    return 0


def mean_sd(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else float("nan"))


def cmd_table(args) -> int:
    bud = {c["dataset"]: c for c in json.load(open(args.budget))["cities"]}
    neural = {}                                                          # (dataset, days) -> the selector MAE per seed
    if args.neural and Path(args.neural).exists():
        for r in json.load(open(args.neural)).get("rows", []):
            neural[(r["dataset"], int(r["days"]))] = r["selector"]
    res, L = {}, ["# fmresid: STID on the first k days on top of zero-shot Chronos-2, against STID on the full training part", "",
                  "Masked MAE in mph, mean of the 12 steps, every valid target, on the common test windows of pilot.fmroute.  A value is the",
                  "mean ± the standard deviation (ddof = 1) over the seeds.  T, sigma_seed, STID on k days and the plain blends:",
                  "results/fmroute/compare/BUDGET_TEST.json (Nibi).  The forecasts: Trillium (the root of each city).", ""]
    for r in args.roots:
        root = Path(r)
        ds = root.name.split("_")[0]
        b = bud[ds]
        T, sig = float(b["T"]), float(b["sigma_seed"])
        runs = {}
        for f in sorted((root / "forecasts").glob("*.json")):
            j = json.loads(f.read_text())
            runs.setdefault((j["arm"], j["days"]), []).append(j)
        # R0a: the Chronos-2 pass of the root against the stored joint forecast on the common test windows
        raw = load_raw(ds)
        y = window_view(raw[:, :, 0], split_rows(len(raw), WINDOW, HORIZON, "test")).astype(np.float64)
        C = np.load(root / "chronos" / "forecast_test.npy", mmap_mode="r")
        C = np.asarray(C[len(C) - len(y):], dtype=np.float32)
        r0a = {"root": masked_mae(C, y)}
        stored = Path(args.stored) / ds / "frozen" / "chronos2_joint_test.npy"
        if stored.exists():
            S = np.load(stored)
            r0a.update(stored=masked_mae(S, y), max_abs_diff=float(np.abs(S.astype(np.float64) - C).max()))
        city = {"T": T, "sigma_seed": sig, "R0a": r0a, "rows": {}}
        L += [f"## {ds}", "", f"T = {T:.4f}, sigma_seed = {sig:.4f}.  Chronos-2 of this root = {r0a['root']:.4f}; stored joint forecast = "
              f"{r0a.get('stored', float('nan')):.4f}; max |diff| = {r0a.get('max_abs_diff', float('nan')):.2e}.", "",
              "| Days | " + " | ".join(ARMS) + " | STID on k days (Nibi) | best plain blend (Nibi) | neural selector (Nibi) | "
              f"{MAIN} against T | best plain blend minus {MAIN} | 2 sigma for the line |", "|---|" + "---|" * (len(ARMS) + 6)]
        for d in sorted({k[1] for k in runs}):
            row = {a: [j["common_mae"] for j in runs.get((a, d), [])] for a in ARMS}
            bb = b["budgets"].get(str(d))
            stid = mean_sd(bb["rows"]["stid"]) if bb else (float("nan"),) * 2
            blends = [np.mean(bb["rows"][k]) for k in ("mean of the two forecasts", "one weight per city") if bb and len(bb["rows"][k])]
            best = float(min(blends)) if blends else float("nan")
            nsel = float(np.mean(neural[(ds, d)])) if (ds, d) in neural else float("nan")
            m, s = mean_sd(row[MAIN]) if row[MAIN] else (float("nan"), float("nan"))
            two = 2 * max(sig, s if np.isfinite(s) else 0.0)
            city["rows"][str(d)] = {"arms": {a: mean_sd(v) if v else None for a, v in row.items()}, "seeds": {a: len(v) for a, v in row.items()},
                                    "stid_nibi": stid, "best_plain_blend": best, "neural_selector": nsel, "two_sigma": two}
            cell = lambda v: f"{mean_sd(v)[0]:.4f} ± {mean_sd(v)[1]:.4f}" if len(v) > 1 else (f"{v[0]:.4f}" if v else "-")   # noqa: E731
            L.append(f"| {d} | " + " | ".join(cell(row[a]) for a in ARMS) + f" | {stid[0]:.4f} ± {stid[1]:.4f} | {best:.4f} | {nsel:.4f} | "
                     f"{100 * (m / T - 1):+.2f} % | {best - m:+.4f} | {two:.4f} |")
        # the lines
        lr = city["rows"].get(str(LINE_DAYS))
        st = lr["arms"]["stock"] if lr else None
        r0b_tol = 2 * max(lr["stid_nibi"][1], st[1]) if lr and st else float("nan")
        city["R0b"] = {"stock": st[0] if st else None, "stid_nibi": lr["stid_nibi"][0] if lr else None, "tolerance": r0b_tol,
                       "pass": bool(st and abs(st[0] - lr["stid_nibi"][0]) <= r0b_tol)}
        ma = lr["arms"][MAIN] if lr else None
        city["Ma"] = {"gain": (lr["best_plain_blend"] - ma[0]) if ma else None, "two_sigma": lr["two_sigma"] if lr else None,
                      "pass": bool(ma and lr["best_plain_blend"] - ma[0] > lr["two_sigma"])}
        reach = [int(d) for d, v in sorted(city["rows"].items(), key=lambda kv: int(kv[0])) if v["arms"][MAIN] and v["arms"][MAIN][0] <= T]
        city["Mb"] = {"k_star": min(reach) if reach else None, "pass": bool(reach and min(reach) <= LINE_DAYS)}
        L += ["", f"R0b ({LINE_DAYS} days): stock on Trillium {city['R0b']['stock']} against STID on k days of Nibi {city['R0b']['stid_nibi']}; "
              f"tolerance {r0b_tol:.4f}; pass: {city['R0b']['pass']}.",
              f"M-a ({LINE_DAYS} days): best plain blend minus {MAIN} = {city['Ma']['gain']}; 2 sigma = {city['Ma']['two_sigma']}; pass: {city['Ma']['pass']}.",
              f"M-b: smallest budget with {MAIN} at or below T: {city['Mb']['k_star']} days; pass ({LINE_DAYS} days or less): {city['Mb']['pass']}.", ""]
        res[ds] = city
    lines = {}
    for key in ("R0b", "Ma", "Mb"):
        lines[key] = all(res[c][key]["pass"] for c in res)
    lines["R0a"] = all(abs(res[c]["R0a"]["root"] - res[c]["R0a"].get("stored", np.inf)) < 1e-3 for c in res)
    L += ["## Lines", ""] + [f"- {k}: {'pass' if v else 'fail'} ({sum(1 for c in res if (res[c][k]['pass'] if k != 'R0a' else abs(res[c]['R0a']['root'] - res[c]['R0a'].get('stored', np.inf)) < 1e-3))} of {len(res)} cities)"
                             for k, v in lines.items()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"lines": lines, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows"); p.add_argument("--dataset", required=True, choices=sorted(BASICTS))
    p.add_argument("--days", type=int, default=max(DAYS)); p.add_argument("--out", required=True)
    p = sub.add_parser("forecast"); p.add_argument("--dataset", required=True, choices=sorted(BASICTS)); p.add_argument("--root", required=True)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS); p.add_argument("--days", nargs="+", type=int, default=list(DAYS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); p.add_argument("--basicts", default=None)
    p.add_argument("--keep", action="store_true"); p.add_argument("--again", action="store_true")
    p = sub.add_parser("table"); p.add_argument("--roots", nargs="+", required=True); p.add_argument("--budget", required=True)
    p.add_argument("--neural", default=None); p.add_argument("--stored", default="results/calibration"); p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"rows": cmd_rows, "forecast": cmd_forecast, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
