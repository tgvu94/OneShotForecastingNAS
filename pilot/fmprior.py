"""fmprior: zero-shot Chronos-2 with a profile of the first k days of a city (Survey/experiments/fmprior-plan.md).

The profile of a sensor is the median of its valid readings per slot of the day over the first k days of the record (per slot
and day type, weekday or weekend, when k >= 7), smoothed over 5 slots.  It is the only data of the city that a form reads
beyond the context of one week that zero-shot Chronos-2 reads at every window.  No form trains a weight.

Forms (the windows, the context and the score are those of pilot.fmroute: h = 12, one week of context, the common test windows):
  plain  every sensor of the city in one item (the joint setting of fmroute), no covariate; the check of the stored forecast
  clock  plain, with the time of day (sin, cos) and a weekend flag as known past and future covariates; reads 0 days
  res    plain on the target minus the profile; the profile is added back to the forecast
  cov    one item per sensor, with its profile as a known past and future covariate (no cross-learning)

    python -m pilot.fmprior forecast --dataset metrla --split val --form res --days 7 --out <root>/forms [--limit-windows 200]
    python -m pilot.fmprior score    --dataset metrla --root <root>
    python -m pilot.fmprior table    --roots results/fmprior/metrla_h12 results/fmprior/pemsbay_h12 \
                                     --budget results/fmroute/compare/BUDGET_TEST.json --out results/fmprior/compare/LINES.md

``forecast`` runs in the chronos venv (numpy, torch, chronos, pilot.datasets, pilot.fmroute).  ``score`` and ``table`` need numpy.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

from pilot.fmroute import CITY, HORIZON, WINDOW, load_raw, split_rows, window_view

FORMS = ("plain", "clock", "res", "cov")
DAYS = (1, 3, 7, 14, 30, 60)
SMOOTH = 5                       # slots of the centred moving average of the profile
DAYTYPE_MIN_DAYS = 7             # below this budget the profile has one day type
BASICTS = {"metrla": "METR-LA", "pemsbay": "PEMS-BAY", "pems04": "PEMS04", "pems08": "PEMS08"}


def clock(dataset: str, n_rows: int):
    """(slot of the day [rows] int, day of the week [rows] int 0..6) from the time channels of the BasicTS file of the city."""
    root = Path(os.environ["NAS_ROOT"]) / "BasicTS" / "datasets" / BASICTS[dataset]
    desc = json.load(open(root / "desc.json"))
    dat = np.memmap(root / "data.dat", dtype="float32", mode="r", shape=tuple(desc["shape"]))
    assert desc["shape"][0] == n_rows, f"{dataset}: the BasicTS file has {desc['shape'][0]} rows, the city file {n_rows}"
    per_day = 24 * 60 // CITY[dataset]["step_min"]
    tod, dow = np.asarray(dat[:, 0, 1], dtype=np.float64), np.asarray(dat[:, 0, 2], dtype=np.float64)
    slot = np.rint(tod * per_day).astype(int) % per_day
    dow = (np.rint(dow * 7) if dow.max() <= 1.0 else np.rint(dow)).astype(int) % 7
    # PEMS-BAY has rows where the clock jumps (gaps in the record), so the slot comes from the channel, not from the row index
    return slot, dow


def profile(series: np.ndarray, days: int, slot: np.ndarray, dow: np.ndarray, per_day: int) -> np.ndarray:
    """[2, per_day, sensors]: index 0 weekday, 1 weekend (equal when days < DAYTYPE_MIN_DAYS).  From the rows of the first
    ``days`` days only; a missing value (NaN) is skipped.  Empty cells take the profile of one day type, then the mean of the
    sensor, then the mean of the city."""
    warnings.simplefilter("ignore", RuntimeWarning)          # an all-NaN cell is filled below
    n = days * per_day
    x, s, w = series[:n], slot[:n], (dow[:n] >= 5).astype(int)
    N = x.shape[1]

    def med(sel):
        out = np.full((per_day, N), np.nan)
        for k in range(per_day):
            rows = x[sel & (s == k)]
            if len(rows):
                out[k] = np.nanmedian(rows, axis=0)
        return out

    one = med(np.ones(n, bool))
    if days >= DAYTYPE_MIN_DAYS:
        p = np.stack([med(w == 0), med(w == 1)])
        p = np.where(np.isfinite(p), p, one[None])
    else:
        p = np.stack([one, one])
    sensor_mean = np.nanmean(x, axis=0)
    sensor_mean = np.where(np.isfinite(sensor_mean), sensor_mean, np.nanmean(x))
    p = np.where(np.isfinite(p), p, sensor_mean[None, None])
    if SMOOTH > 1:                                     # circular over the day
        h = SMOOTH // 2
        pad = np.concatenate([p[:, -h:], p, p[:, :h]], axis=1)
        p = np.stack([pad[:, i:i + per_day] for i in range(SMOOTH)]).mean(0)
    return p.astype(np.float32)


def at_rows(p: np.ndarray, rows: np.ndarray, slot: np.ndarray, dow: np.ndarray) -> np.ndarray:
    """The profile at the given rows: [len(rows), sensors]."""
    return p[(dow[rows] >= 5).astype(int), slot[rows]]


def cmd_forecast(args) -> int:
    import torch
    from chronos import Chronos2Pipeline

    ds = args.dataset
    raw = load_raw(ds)
    series = raw[:, :, 0].astype(np.float32)
    series[~np.isfinite(series) | (series == 0)] = np.nan
    n_rows, N = series.shape
    per_day = 24 * 60 // CITY[ds]["step_min"]
    slot, dow = clock(ds, n_rows)
    rows = np.load(args.rows_file) if args.rows_file else split_rows(n_rows, WINDOW, HORIZON, args.split)
    if args.limit_windows:
        rows = rows[np.unique(np.linspace(0, len(rows) - 1, args.limit_windows).astype(int))]
    ctx = 7 * per_day
    form, days = args.form, (args.days if args.form in ("res", "cov") else 0)
    if form in ("res", "cov"):
        assert days * per_day <= rows.min() - ctx, "the profile rows overlap the context of a window"
        p = profile(series, days, slot, dow, per_day)
    name = form if not days else f"{form}_days{days}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"forecast_{args.split}.npy").exists() and not args.limit_windows:
        print(f"{name} {args.split}: done"); return 0
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map=args.device)
    wpf = args.windows_per_forward
    chunk = args.chunk or (max(1, 2048 // N) if form != "cov" else max(1, 4096 // N))
    tod = 2 * np.pi * slot / per_day
    cal = {"tod_sin": np.sin(tod).astype(np.float32), "tod_cos": np.cos(tod).astype(np.float32),
           "weekend": (dow >= 5).astype(np.float32)}
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0, done, parts = time.time(), 0, []
    for a in range(0, len(rows), chunk):
        b = min(a + chunk, len(rows))
        part = out / f"part_{args.split}_{a:06d}_{b:06d}.npy"
        parts.append(part)
        if part.exists():
            continue
        r = rows[a:b]
        hist = r[:, None] + np.arange(-ctx, 0)[None]                          # [w, ctx] rows of the context
        fut = r[:, None] + np.arange(HORIZON)[None]                           # [w, h] rows of the targets
        x = series[hist].transpose(0, 2, 1)                                   # [w, sensors, ctx]
        if form == "plain":
            pred = pipe.predict(x, prediction_length=HORIZON, batch_size=wpf * N)
            f = np.stack([t.float().cpu().numpy() for t in pred])             # [w, sensors, quantiles, h]
        elif form == "res":
            ph = p[(dow[hist] >= 5).astype(int), slot[hist]].transpose(0, 2, 1)   # [w, sensors, ctx]
            pf = p[(dow[fut] >= 5).astype(int), slot[fut]].transpose(0, 2, 1)     # [w, sensors, h]
            pred = pipe.predict(x - ph, prediction_length=HORIZON, batch_size=wpf * N)
            f = np.stack([t.float().cpu().numpy() for t in pred]) + pf[:, :, None, :]
        elif form == "clock":
            items = [{"target": x[i], "past_covariates": {k: v[hist[i]] for k, v in cal.items()},
                      "future_covariates": {k: v[fut[i]] for k, v in cal.items()}} for i in range(len(r))]
            pred = pipe.predict(items, prediction_length=HORIZON, batch_size=wpf * (N + len(cal)))
            f = np.stack([t.float().cpu().numpy() for t in pred])
        else:                                                                  # cov: one item per sensor and window
            ph = p[(dow[hist] >= 5).astype(int), slot[hist]]                   # [w, ctx, sensors]
            pf = p[(dow[fut] >= 5).astype(int), slot[fut]]                     # [w, h, sensors]
            items = [{"target": x[i, j], "past_covariates": {"profile": ph[i, :, j]}, "future_covariates": {"profile": pf[i, :, j]}}
                     for i in range(len(r)) for j in range(N)]
            pred = pipe.predict(items, prediction_length=HORIZON, batch_size=args.alone_batch)
            f = np.stack([t.float().cpu().numpy() for t in pred])             # [w*sensors, 1, quantiles, h]
            f = f.reshape(len(r), N, *f.shape[-2:])
        med = f[:, :, pipe.quantiles.index(0.5), :].transpose(0, 2, 1)         # [w, h, sensors]
        tmp = part.with_suffix(".tmp.npy")
        np.save(tmp, med.astype(np.float32))
        tmp.replace(part)
        done += b - a
        print(f"{name} {args.split} windows {a}:{b} of {len(rows)}; {(time.time() - t0) / done:.4f} s per window", flush=True)
    fc = np.concatenate([np.load(q) for q in parts])
    y = window_view(raw[:, :, 0], rows).astype(np.float32)
    valid = np.isfinite(y) & (y != 0)
    info = {"dataset": ds, "split": args.split, "form": form, "days": days, "model": args.model, "context_steps": int(ctx),
            "windows": int(len(rows)), "sensors": int(N), "chunk": int(chunk), "windows_per_forward": wpf,
            "seconds_this_call": round(time.time() - t0, 1), "windows_this_call": int(done),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if args.device.startswith("cuda") else None,
            "limit_windows": args.limit_windows, "first_target_rows": [int(rows[0]), int(rows[-1])],
            "mae": float(np.abs(fc - y)[valid].mean()), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None}
    if args.limit_windows:
        (out / f"timing_{args.split}.json").write_text(json.dumps(info, indent=2))
    else:
        np.save(out / f"forecast_{args.split}.npy", fc)
        (out / f"forecast_{args.split}.json").write_text(json.dumps(info, indent=2))
    for q in parts:
        q.unlink()
    print(json.dumps(info))
    return 0


def masked_mae(f: np.ndarray, y: np.ndarray) -> float:
    v = np.isfinite(y) & (y != 0)
    return float(np.abs(f.astype(np.float64) - y)[v].mean())


def cmd_score(args) -> int:
    """MAE of every stored forecast of the root, and of the stored joint forecast of fmroute (check R0)."""
    raw = load_raw(args.dataset)
    root = Path(args.root)
    res = {}
    for split in ("val", "test"):
        y = window_view(raw[:, :, 0], split_rows(len(raw), WINDOW, HORIZON, split)).astype(np.float32)
        for f in sorted((root / "forms").glob(f"*/forecast_{split}.npy")):
            res[f"{split}/{f.parent.name}"] = masked_mae(np.load(f), y)
        stored = Path(args.fmroute or f"results/fmroute/{args.dataset}_h12") / "frozen" / "chronos2_joint" / f"forecast_{split}.npy"
        if stored.exists():
            res[f"{split}/fmroute_joint"] = masked_mae(np.load(stored), y)
        stored = stored.parent.parent / "chronos2_alone" / f"forecast_{split}.npy"
        if stored.exists():
            res[f"{split}/fmroute_alone"] = masked_mae(np.load(stored), y)
    (root / "scores.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def cmd_table(args) -> int:
    """The lines of the plan (Section 5), from the scores of the roots and the budget table of fmroute (T, sigma_seed, STID on
    b days, the plain blends)."""
    bud = {c["dataset"]: c for c in json.load(open(args.budget))["cities"]}
    sc = {}
    for r in args.roots:
        ds = Path(r).name.split("_")[0]
        sc[ds] = json.load(open(Path(r) / "scores.json"))
    cities = list(sc)
    pct = lambda a, b: f"{100 * (a / b - 1):+.2f} %"
    L = ["# fmprior: zero-shot Chronos-2 with a profile of the first k days, against STID on the full training part", "",
         "Masked MAE in mph, mean of the 12 steps, every valid target.  Chronos-2 forms are deterministic (one value).",
         "T and sigma_seed: STID under BasicTS on the full training part, 3 seeds (results/fmroute/compare/BUDGET_TEST.json, Nibi).", ""]
    # the choice of the form on the validation windows, at 7 days (plan, Section 4)
    ratio = {}
    for form in ("res", "cov"):
        rs = [sc[c].get(f"val/{form}_days7", np.nan) / sc[c]["val/plain"] for c in cities]
        ratio[form] = float(np.mean(rs))
    choice = min(ratio, key=lambda k: (ratio[k], k != "res"))
    L += ["## Choice of the form on the validation windows (7 days)", "", "| Form | Mean ratio to plain over the cities |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in ratio.items()] + ["", f"**Chosen form: {choice}.**", ""]
    lines = {"R0": [], "F-a": [], "F-b": []}
    out_json = {"choice": choice, "val_ratio": ratio, "cities": {}}
    for c in cities:
        b, s = bud[c], sc[c]
        T, sig = b["T"], b["sigma_seed"]
        plain = s["test/plain"]
        r0 = abs(plain - s["test/fmroute_joint"]) if "test/fmroute_joint" in s else None
        lines["R0"].append(r0 is not None and r0 < 1e-3)
        L += [f"## {c}", "", f"T = {T:.4f}, sigma_seed = {sig:.4f}.  Plain Chronos-2 = {plain:.4f} ({pct(plain, T)} against T); "
              f"stored joint forecast of fmroute = {s.get('test/fmroute_joint', float('nan')):.4f} (check R0: |diff| {r0 if r0 is None else f'{r0:.5f}'}).", "",
              f"Clock covariates (0 days): {s.get('test/clock', float('nan')):.4f} ({pct(s.get('test/clock', np.nan), plain)} against plain).", "",
              "| Days | res | cov | chosen form against plain | chosen form against T | STID on the days | best plain blend of STID and Chronos-2 |",
              "|---|---|---|---|---|---|---|"]
        kstar = None
        for k in DAYS:
            fr, fc = s.get(f"test/res_days{k}", np.nan), s.get(f"test/cov_days{k}", np.nan)
            ch = s.get(f"test/{choice}_days{k}", np.nan)
            bb = b["budgets"].get(str(k))
            stid = f"{np.mean(bb['rows']['stid']):.4f}" if bb else "not run"
            blend = (f"{min(np.mean(bb['rows'][x]) for x in ('mean of the two forecasts', 'one weight per city') if len(bb['rows'][x])):.4f}"
                     if bb else "not run")
            L.append(f"| {k} | {fr:.4f} | {fc:.4f} | {ch - plain:+.4f} ({pct(ch, plain)}) | {pct(ch, T)} | {stid} | {blend} |")
            if kstar is None and np.isfinite(ch) and ch <= T:
                kstar = k
        a7 = plain - s.get(f"test/{choice}_days7", np.nan)
        lines["F-a"].append(bool(a7 > 2 * sig))
        lines["F-b"].append(kstar is not None and kstar <= 30)
        L += ["", f"F-a: plain minus the chosen form at 7 days = {a7:+.4f}; 2 sigma_seed = {2 * sig:.4f}; pass: {lines['F-a'][-1]}.",
              f"F-b: smallest budget at or below T: {kstar} days; pass (30 days or less): {lines['F-b'][-1]}.", ""]
        out_json["cities"][c] = {"T": T, "sigma_seed": sig, "plain": plain, "R0": r0, "F-a": a7, "k_star": kstar}
    L += ["## Lines", ""] + [f"- {k}: {'pass' if all(v) else 'fail'} ({sum(v)} of {len(v)} cities)" for k, v in lines.items()]
    out_json["lines"] = {k: all(v) for k, v in lines.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(out_json, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("forecast")
    p.add_argument("--dataset", required=True, choices=sorted(BASICTS)); p.add_argument("--split", default="test")
    p.add_argument("--form", required=True, choices=FORMS); p.add_argument("--days", type=int, default=0)
    p.add_argument("--out", required=True); p.add_argument("--model", default="amazon/chronos-2"); p.add_argument("--device", default="cuda")
    p.add_argument("--windows-per-forward", type=int, default=1, help="joint forms: windows (items) per forward pass; the group attention grows with the square of the series of a batch, 16 windows run out of 80 GB")
    p.add_argument("--alone-batch", type=int, default=256, help="cov: series per forward pass (two per item)")
    p.add_argument("--chunk", type=int, default=None, help="windows per part file")
    p.add_argument("--limit-windows", type=int, default=None, help="a timing run on this many windows, spread over the split")
    p.add_argument("--rows-file", default=None, help="a .npy file of first target rows, in place of the windows of --split")
    p = sub.add_parser("score"); p.add_argument("--dataset", required=True); p.add_argument("--root", required=True)
    p.add_argument("--fmroute", default=None, help="default: results/fmroute/<dataset>_h12")
    p = sub.add_parser("table"); p.add_argument("--roots", nargs="+", required=True); p.add_argument("--budget", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"forecast": cmd_forecast, "score": cmd_score, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
