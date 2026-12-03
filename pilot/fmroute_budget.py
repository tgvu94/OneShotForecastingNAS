"""fmroute: the error of a blend of STID and zero-shot Chronos-2 against the days of data that STID reads
(Survey/experiments/fmroute-plan.md, Section 11).

    python -m pilot.fmroute_budget --datasets metrla pemsbay --out results/fmroute/compare/BUDGET_TEST.md

No GPU.  Reads, per city, budget of b days and seed s:
  results/fmroute/<city>_in12_out12/stid/forecast_test_days<b>_seed<s>.npy     STID trained on the first b days (pilot/basicts_forecast.py --budget-days)
  results/fmroute/<city>_in12_out12/stid/forecast_stop_days<b>_seed<s>.npy     the same model on the early-stop windows of the budget, with its .json
  results/fmteacher/<city>_in12_out12/teacher/soft_train.npy, index_train.npy  Chronos-2 on every third training window
and the parts of pilot.fmroute_select (STID on the full training part, Chronos-2 on the common test windows).
Rows per budget, on the common test windows: STID; the mean of the two forecasts; one weight per city (grid of step 0.05, fit
on the early-stop windows of the budget that have a forecast of Chronos-2; absent if fewer than 20); the oracle per target.
T is the MAE of STID on the full training part, mean of the seeds.  b* is the smallest budget at which the mean of the seeds
of a plain blend (mean, or one weight per city) is at or below T.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pilot.calibration import NAME, SEEDS
from pilot.fmroute import HORIZON
from pilot.fmroute_select import GRID, mae, part

MIN_FIT = 20
BLENDS = ("mean of the two forecasts", "one weight per city")


def city_weight(ds: str, days: int, seed: int, basicts: Path):
    """The weight of Chronos-2 with the lowest masked MAE on the early-stop windows of the budget; None if too few windows."""
    d = Path("results/fmroute") / f"{ds}_in12_out12" / "stid"
    info = json.load(open(d / f"forecast_stop_days{days}_seed{seed}.json"))
    win = np.arange(info["fit_rows"] - HORIZON, info["rows"] - 2 * HORIZON + 1)       # window i has its first target row at 12 + i
    S = np.load(d / f"forecast_stop_days{days}_seed{seed}.npy")
    teacher = Path("results/fmteacher") / f"{ds}_in12_out12" / "teacher"
    index, soft = np.load(teacher / "index_train.npy"), np.load(teacher / "soft_train.npy", mmap_mode="r")
    has = index[win] >= 0
    if has.sum() < MIN_FIT:
        return None, int(has.sum())
    desc = json.load(open(basicts / "datasets" / NAME[ds] / "desc.json"))
    dat = np.memmap(basicts / "datasets" / NAME[ds] / "data.dat", dtype="float32", mode="r", shape=tuple(desc["shape"]))
    rows = HORIZON + win[has]
    y = np.stack([np.asarray(dat[r:r + HORIZON, :, 0]) for r in rows]).astype(np.float64)
    S, C, v = S[has].astype(np.float64), np.asarray(soft[index[win[has]]]).astype(np.float64), y != 0
    errs = [float(np.abs(w * C + (1 - w) * S - y)[v].mean()) for w in GRID]
    return float(GRID[int(np.argmin(errs))]), int(has.sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(NAME))
    ap.add_argument("--days", nargs="+", type=int, default=[1, 3, 7, 14, 30])
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS")
    cell = lambda x: "absent" if not len(x) else f"{np.mean(x):.4f} ± {np.std(x, ddof=1):.4f}"
    L = ["# fmroute: the blend of STID and Chronos-2 against the days of data of STID, on the common test windows", "",
         "Masked MAE in mph, mean of the 12 steps, every valid target.  STID of a budget reads the first b days of the record and",
         "nothing else of the city; Chronos-2 is zero-shot.  A value is the mean ± the standard deviation (ddof = 1) over 3 seeds.", ""]
    res, bstar = [], {}
    for ds in args.datasets:
        full = [part(ds, "test", s, basicts) for s in SEEDS]
        T = [mae(0.0, d) for d in full]
        ref = {"stid, full training part (T)": T, "chronos2": [mae(1.0, d) for d in full],
               "mean of the two forecasts, full training part": [mae(0.5, d) for d in full]}
        t, sig = float(np.mean(T)), float(np.std(T, ddof=1))
        table, reach = {}, {}
        for b in args.days:
            r = {"stid": [], "mean of the two forecasts": [], "one weight per city": [], "oracle per target (upper bound)": []}
            ws, fit = [], 0
            for i, s in enumerate(SEEDS):
                d = dict(full[i])
                S = np.load(Path("results/fmroute") / f"{ds}_in12_out12" / "stid" / f"forecast_test_days{b}_seed{s}.npy")
                d["S"] = S[len(S) - len(d["y"]):].astype(np.float64)              # the common test windows are the last ones of the published test part
                assert d["S"].shape == d["y"].shape
                r["stid"].append(mae(0.0, d)); r["mean of the two forecasts"].append(mae(0.5, d))
                w, fit = city_weight(ds, b, s, basicts)
                if w is not None:
                    r["one weight per city"].append(mae(w, d)); ws.append(w)
                r["oracle per target (upper bound)"].append(float(np.minimum(np.abs(d["S"] - d["y"]), np.abs(d["C"] - d["y"]))[d["v"]].mean()))
            table[b] = {"rows": r, "weights": ws, "fit windows": fit}
            reach[b] = any(len(r[k]) and np.mean(r[k]) <= t for k in BLENDS)
        bs = [b for b in args.days if reach[b]]
        bstar[ds] = min(bs) if bs else None
        res.append({"dataset": ds, "T": t, "sigma_seed": sig, "reference": ref, "budgets": {str(b): v for b, v in table.items()}, "b_star": bstar[ds]})
        L += [f"## {ds}", "", f"Common test windows: {len(full[0]['rows'])}.  T: {t:.4f}.  sigma_seed: {sig:.4f}.", "", "| Row | MAE | Against T |", "|---|---|---|"]
        L += [f"| {k} | {cell(v)} | {100 * (np.mean(v) / t - 1):+.2f} % |" for k, v in ref.items()]
        L += ["", "| Days of data | stid | mean of the two forecasts | one weight per city | weight of Chronos-2, per seed | fit windows | oracle per target (upper bound) | best plain blend against T | reaches T |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b in args.days:
            r = table[b]["rows"]
            best = min(np.mean(r[k]) for k in BLENDS if len(r[k]))
            L.append(f"| {b} | {cell(r['stid'])} | {cell(r['mean of the two forecasts'])} | {cell(r['one weight per city'])} | {table[b]['weights']} | "
                     f"{table[b]['fit windows']} | {cell(r['oracle per target (upper bound)'])} | {100 * (best / t - 1):+.2f} % | {reach[b]} |")
        L += ["", f"b*: {bstar[ds]} days." if bstar[ds] else "b*: none at these budgets.", ""]
    v = list(bstar.values())
    verdict = ("stop, no cost case" if all(x is None for x in v) else "stop, no room for a method" if all(x == min(args.days) for x in v) else "continue")
    L += [f"**Line: {verdict}.**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"line": verdict, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
