"""fmroute: a selector per sensor and target window between STID of the published protocol and zero-shot Chronos-2
(Survey/experiments/fmroute-plan.md, Section 10).

    python -m pilot.fmroute_select gate --datasets metrla pemsbay --out results/fmroute/compare/SELECT_GATE.md
    python -m pilot.fmroute_select test --datasets metrla pemsbay --out results/fmroute/compare/SELECT_TEST.md

No GPU.  Reads, per city:
  results/fmroute/<city>_in12_out12/stid/forecast_<part>_seed<s>.npy     pilot/basicts_forecast.py (published split, val and test)
  results/fmteacher/<city>_in12_out12/teacher/soft_val.npy               Chronos-2 on every validation window of the published split
  results/calibration/<city>/frozen/chronos2_joint_test.npy              Chronos-2 on the common test windows
The forecast of a sensor and a window is w * chronos2 + (1 - w) * stid, with one weight w for the 12 steps.  Rows:
  mean of the two forecasts     w = 0.5
  one weight per city           the w of a grid of step 0.05 with the lowest MAE of the fit part
  one weight per sensor         the same grid, per sensor
  weights from recent errors    w = eS^p / (eS^p + eC^p); eS, eC are the errors of the sensor over the latest K windows whose
                                labels are known when the forecast is made (the label of a window arrives 12 steps later)
  selector, trees               gradient-boosted trees predict d = (error of stid) - (error of chronos2) of the window from
                                signals known when the forecast is made; w = clip(a + k * d, 0, 1), or w = 1 if d > 0 (hard)
  selector, linear              w = sigmoid(x . b), fit on the masked MAE of the blend
gate: every fit reads the first half of the validation windows; every setting is chosen and every row is scored on the second
half.  The chosen form and settings go to <out>.json.  test: refuses to run unless the gate is met; each fitted row is fit
again on every validation window with the settings of the gate, and the common test windows are scored once.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pilot.calibration import BASE, NAME, SEEDS
from pilot.fmroute import CONGESTED_MPH, FREE_MPH, HORIZON, REGIMES, WINDOW, free_flow_speed, load_raw, regime_labels, split_rows
from pilot.fmteacher_soft import first_target_rows

GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
RECENT = [(k, p) for k in (12, 48, 288) for p in (1, 2, 4, 8)]
ITERS = (50, 100, 200)
BASES = (0.3, 0.4, 0.5, 0.6)
SLOPES = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, float("inf"))            # inf: the hard choice
LINE = ("mean of the two forecasts", "one weight per city", "weights from recent errors")
FEATURES = ("mean of C - S", "mean of |C - S|", "mean of C", "mean of S", "trend of C", "trend of S", "last speed", "last speed missing",
            "last speed - speed one hour before", "mean of the history", "std of the history", "last speed / free-flow speed",
            "sin time of day", "cos time of day", "day of week", "recent error of S, 12", "recent error of C, 12", "recent S - C, 12",
            "recent S - C, 288", "ratio C / S of the sensor on the fit part")


def part(ds: str, name: str, seed: int, basicts: Path) -> dict:
    """The windows of a part (val: every validation window of the published split; test: the common test windows)."""
    raw = load_raw(ds)[:, :, 0].astype(np.float32)
    n, N = raw.shape
    stid = Path("results/fmroute") / f"{ds}_in12_out12" / "stid" / f"forecast_{name}_seed{seed}.npy"
    if name == "val":
        rows = first_target_rows(n, "val")
        S = np.load(stid)
        teacher = Path("results/fmteacher") / f"{ds}_in12_out12" / "teacher"
        assert (np.load(teacher / "index_val.npy") == np.arange(len(rows))).all(), "a validation window has no forecast of Chronos-2"
        C = np.load(teacher / "soft_val.npy")
    else:
        rows = split_rows(n, WINDOW, HORIZON, "test")
        pub = first_target_rows(n, "test")
        S = np.load(stid)[int(rows[0] - pub[0]):]
        C = np.load(BASE / ds / "frozen" / "chronos2_joint_test.npy")
    y = raw[rows[:, None] + np.arange(HORIZON)[None]]
    assert S.shape == C.shape == y.shape, (S.shape, C.shape, y.shape)
    desc = json.load(open(basicts / "datasets" / NAME[ds] / "desc.json"))
    dat = np.memmap(basicts / "datasets" / NAME[ds] / "data.dat", dtype="float32", mode="r", shape=tuple(desc["shape"]))
    assert float(np.abs(np.asarray(dat[rows, :, 0]) - raw[rows]).max()) < 1e-2, "the file of BasicTS and the city file differ"
    hist = raw[rows[:, None] + np.arange(-12, 0)[None]]                       # [W, 12, N], the 12 rows before the target window
    v = y != 0
    ok = v.all(1)
    lab = np.full(ok.shape, 1, dtype=np.int8)
    lab[(y > FREE_MPH).all(1)], lab[(y < CONGESTED_MPH).all(1) & ok] = 0, 2
    lab[~ok] = -1
    if name == "test":
        assert (lab == regime_labels(ds, "test", load_raw(ds), "absolute")).all(), "the regime labels differ from pilot.fmroute"
    return {"rows": rows, "y": y.astype(np.float64), "v": v, "S": S.astype(np.float64), "C": C.astype(np.float64), "hist": hist, "lab": lab,
            "tod": np.asarray(dat[rows, 0, 1], dtype=np.float64), "dow": np.asarray(dat[rows, 0, 2], dtype=np.float64),
            "ffs": free_flow_speed(ds, load_raw(ds)).astype(np.float64)}


def window_errors(d: dict):
    """[W, N] masked mean absolute error of each side over the 12 steps; NaN where the window has no valid target."""
    cnt = d["v"].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        eS = np.where(d["v"], np.abs(d["S"] - d["y"]), 0).sum(1) / cnt
        eC = np.where(d["v"], np.abs(d["C"] - d["y"]), 0).sum(1) / cnt
    return eS, eC, cnt


def recent(e: np.ndarray, k: int) -> np.ndarray:
    """[W, N]: the mean of e over the k windows that end 12 windows before the window (their labels are known); NaN if none."""
    z = np.vstack([np.zeros((1, e.shape[1])), np.cumsum(np.nan_to_num(e), 0)])
    c = np.vstack([np.zeros((1, e.shape[1])), np.cumsum(np.isfinite(e), 0)])
    t = np.arange(e.shape[0])
    hi, lo = np.clip(t - 11, 0, None), np.clip(t - 11 - k, 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (z[hi] - z[lo]) / (c[hi] - c[lo])


def mae(w, d: dict, sl=slice(None), mask=None) -> float:
    w = np.broadcast_to(np.asarray(w, dtype=np.float64), d["lab"].shape)[sl][:, None, :]
    err = np.abs(w * d["C"][sl] + (1 - w) * d["S"][sl] - d["y"][sl])
    m = d["v"][sl] if mask is None else d["v"][sl] & mask[sl][:, None, :]
    return float(err[m].mean())


def recent_weight(d: dict, k: int, p: int) -> np.ndarray:
    eS, eC, _ = window_errors(d)
    a, b = recent(eS, k) ** p, recent(eC, k) ** p
    with np.errstate(invalid="ignore", divide="ignore"):
        w = a / (a + b)
    return np.where(np.isfinite(w), w, 0.5)


def sensor_ratio(d: dict, sl) -> np.ndarray:
    v = d["v"][sl]
    eS = np.where(v, np.abs(d["S"][sl] - d["y"][sl]), 0).sum((0, 1)) / np.maximum(v.sum((0, 1)), 1)
    eC = np.where(v, np.abs(d["C"][sl] - d["y"][sl]), 0).sum((0, 1)) / np.maximum(v.sum((0, 1)), 1)
    return eC / np.maximum(eS, 1e-6)


def features(d: dict, ratio: np.ndarray) -> np.ndarray:
    """[W, N, F] float32; every value exists when the forecast of the window is made."""
    W, N = d["lab"].shape
    C, S, h = d["C"], d["S"], d["hist"].astype(np.float64)
    hv = h != 0
    last, miss = h[:, -1], ~hv[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        hm = np.where(hv, h, 0).sum(1) / hv.sum(1)
        hs = np.sqrt(np.where(hv, (h - hm[:, None]) ** 2, 0).sum(1) / hv.sum(1))
    eS, eC, _ = window_errors(d)
    rS, rC = recent(eS, 12), recent(eC, 12)
    ang = 2 * np.pi * d["tod"][:, None] * np.ones((1, N))
    cols = [(C - S).mean(1), np.abs(C - S).mean(1), C.mean(1), S.mean(1), C[:, -1] - C[:, 0], S[:, -1] - S[:, 0],
            np.where(miss, np.nan, last), miss.astype(np.float64), np.where(miss | ~hv[:, 0], np.nan, last - h[:, 0]), hm, hs,
            np.where(miss, np.nan, last / d["ffs"][None]), np.sin(ang), np.cos(ang), d["dow"][:, None] * np.ones((1, N)),
            rS, rC, rS - rC, recent(eS, 288) - recent(eC, 288), np.broadcast_to(ratio[None], (W, N))]
    assert len(cols) == len(FEATURES)
    return np.stack(cols, -1).astype(np.float32)


def fit_rows(d: dict, sl, ratio):
    """Samples of a fit part: X [M, F], d = eS - eC [M], weight = count of valid steps [M]; windows with no valid target leave."""
    eS, eC, cnt = window_errors(d)
    X = features(d, ratio)[sl]
    keep = cnt[sl] > 0
    return X[keep], (eS - eC)[sl][keep], cnt[sl][keep].astype(np.float64), keep


def trees(Xf, tf, wf):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=max(ITERS), learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200,
                                      early_stopping=False, random_state=0)
    return m.fit(Xf, tf, sample_weight=wf)


def tree_weight(dhat: np.ndarray, a: float, k: float) -> np.ndarray:
    return (dhat > 0).astype(np.float64) if np.isinf(k) else np.clip(a + k * dhat, 0.0, 1.0)


def linear(d: dict, sl, ratio, steps: int = 300):
    """w = sigmoid(x . b): b from Adam on the masked MAE of the blend over the fit part.  Returns a function d, ratio -> w [W, N]."""
    import torch
    torch.manual_seed(0)
    X = features(d, ratio)[sl]
    med = np.nanmedian(X.reshape(-1, X.shape[-1]), 0)
    X = np.where(np.isfinite(X), X, med)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))                    # noqa: E731
    Xt = t(((X - mu) / sd).astype(np.float32))
    C, S, y, v = (t(np.moveaxis(d[k][sl], 1, 2).astype(np.float32)) for k in ("C", "S", "y", "v"))
    v = v.bool()
    b = torch.zeros(X.shape[-1], requires_grad=True)
    c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([b, c], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        w = torch.sigmoid(Xt @ b + c)[..., None]
        loss = (w * C + (1 - w) * S - y).abs()[v].mean()
        loss.backward()
        opt.step()
    b, c = b.detach().numpy().astype(np.float64), float(c.detach())

    def weight(d2: dict, ratio2: np.ndarray) -> np.ndarray:
        X2 = features(d2, ratio2)
        X2 = (np.where(np.isfinite(X2), X2, med) - mu) / sd
        return 1.0 / (1.0 + np.exp(-(X2 @ b + c)))
    return weight


def best_grid(d: dict, sl) -> float:
    return float(GRID[int(np.argmin([mae(a, d, sl) for a in GRID]))])


def sensor_grid(d: dict, sl) -> np.ndarray:
    v = d["v"][sl]
    per = np.stack([np.where(v, np.abs(a * d["C"][sl] + (1 - a) * d["S"][sl] - d["y"][sl]), 0).sum((0, 1)) for a in GRID])
    return GRID[np.argmin(per, 0)]


def fitted(d_fit: dict, fit, d_score: dict, settings: dict | None):
    """Every fitted row: fit on d_fit[fit].  settings None: the grids are returned as functions of the score part, for the choice
    on it (gate).  settings given: the weights of each row on d_score."""
    ratio = sensor_ratio(d_fit, fit)
    Xf, tf, wf, _ = fit_rows(d_fit, fit, ratio)
    model = trees(Xf, tf, wf)
    Xs = features(d_score, ratio)
    flat = Xs.reshape(-1, Xs.shape[-1])
    stages = {}
    for i, pr in enumerate(model.staged_predict(flat), 1):
        if i in ITERS:
            stages[i] = pr.reshape(Xs.shape[:2]).astype(np.float64)
    lin = linear(d_fit, fit, ratio)(d_score, ratio)
    rows = {"one weight per city": best_grid(d_fit, fit), "one weight per sensor": sensor_grid(d_fit, fit)[None],
            "selector, linear": lin, "better single model": float(mae(1.0, d_fit, fit) < mae(0.0, d_fit, fit))}
    return rows, stages


def gate_city(ds: str, basicts: Path) -> dict:
    out = {"dataset": ds, "rows": {}, "seeds": list(SEEDS)}
    grid_recent = {kp: [] for kp in RECENT}
    grid_trees = {(i, a, k): [] for i in ITERS for a in BASES for k in SLOPES}
    for s in SEEDS:
        d = part(ds, "val", s, basicts)
        W = len(d["rows"])
        fit, sc = slice(0, W // 2 - HORIZON), slice(W // 2, W)
        rows, stages = fitted(d, fit, d, None)
        add = lambda k, x: out["rows"].setdefault(k, []).append(x)                # noqa: E731
        add("stid", mae(0.0, d, sc)); add("chronos2", mae(1.0, d, sc)); add("mean of the two forecasts", mae(0.5, d, sc))
        for k in ("one weight per city", "one weight per sensor", "selector, linear", "better single model"):
            add(k, mae(rows[k], d, sc))
        out.setdefault("weight per city", []).append(rows["one weight per city"])
        for (k, p) in RECENT:                                                    # the setting of this row is chosen on the fit part
            grid_recent[(k, p)].append((mae(recent_weight(d, k, p), d, fit), mae(recent_weight(d, k, p), d, sc)))
        for (i, a, k) in grid_trees:
            grid_trees[(i, a, k)].append(mae(tree_weight(stages[i], a, k), d, sc))
        eS, eC = np.abs(d["S"] - d["y"]), np.abs(d["C"] - d["y"])
        add("oracle per target (upper bound)", float(np.minimum(eS, eC)[sc][d["v"][sc]].mean()))
        out["windows"] = {"validation": int(W), "fit": int(W // 2 - HORIZON), "score": int(W - W // 2)}
    kp = min(RECENT, key=lambda q: np.mean([f for f, _ in grid_recent[q]]))
    out["rows"]["weights from recent errors"] = [x for _, x in grid_recent[kp]]
    out["recent setting"] = {"windows": kp[0], "power": kp[1]}
    best = min(grid_trees, key=lambda q: np.mean(grid_trees[q]))
    out["rows"]["selector, trees"] = grid_trees[best]
    out["trees setting"] = {"iterations": best[0], "base": best[1], "slope": best[2] if np.isfinite(best[2]) else "hard"}
    out["rows"]["selector, trees, hard choice"] = grid_trees[min((q for q in grid_trees if np.isinf(q[2])), key=lambda q: np.mean(grid_trees[q]))]
    forms = {f: float(np.mean(out["rows"][f])) for f in ("selector, trees", "selector, linear")}
    out["chosen form"] = min(forms, key=forms.get)
    sel = forms[out["chosen form"]]
    out["gate"] = {b: bool(sel < np.mean(out["rows"][b])) for b in LINE}
    out["gate met"] = all(out["gate"].values())
    return out


def cell(vals) -> str:
    a = np.array(vals, dtype=np.float64)
    return f"{a.mean():.4f}" + (f" ± {a.std(ddof=1):.4f}" if len(a) > 1 else "")


def cmd_gate(args, basicts: Path) -> int:
    cities = [gate_city(ds, basicts) for ds in args.datasets]
    order = ("stid", "chronos2", "better single model") + LINE + ("one weight per sensor", "selector, trees", "selector, trees, hard choice",
                                                                 "selector, linear", "oracle per target (upper bound)")
    L = ["# fmroute: the selector per sensor and target window on the validation split of the published protocol", "",
         "Masked MAE in mph, mean of the 12 steps, every valid target of the second half of the validation windows.  Every fit reads the",
         "first half; the settings of the selector are chosen on the second half, so its rows are optimistic.  A value is the mean ± the",
         "standard deviation (ddof = 1) over the 3 seeds of STID.  The oracle reads the labels of the scored windows.", ""]
    for c in cities:
        L += [f"## {c['dataset']}", "", f"Validation windows: {c['windows']['validation']}; fit: the first {c['windows']['fit']}; scored: the last {c['windows']['score']}.  "
              f"Weight per city of the fit part, per seed: {c['weight per city']}.  Recent errors: {c['recent setting']}.  Trees: {c['trees setting']}.", "",
              "| Row | MAE | Against the mean of the two forecasts |", "|---|---|---|"]
        ref = np.mean(c["rows"]["mean of the two forecasts"])
        L += [f"| {k} | {cell(c['rows'][k])} | {100 * (np.mean(c['rows'][k]) / ref - 1):+.2f} % |" for k in order]
        L += ["", f"Chosen form: {c['chosen form']}.  Below each row that the line reads: {c['gate']}.  **Gate {'met' if c['gate met'] else 'not met'} at this city.**", ""]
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
    L = ["# fmroute: the selector per sensor and target window on the common test windows", "",
         "Masked MAE in mph, mean of the 12 steps.  Every fitted row is fit on every validation window of the published split with the",
         "settings of the gate; no row reads a test label, but the recent errors, which use labels older than the forecast.  A value is",
         "the mean ± the standard deviation (ddof = 1) over the 3 seeds of STID.  sigma_seed is that of the row stid.", ""]
    res = []
    for g in gate["cities"]:
        ds = g["dataset"]
        rows = {}
        add = lambda k, d, w: rows.setdefault(k, []).append([mae(w, d)] + [mae(w, d, mask=d["lab"] == i) for i in range(len(REGIMES))])   # noqa: E731
        for s in SEEDS:
            dv, dt = part(ds, "val", s, basicts), part(ds, "test", s, basicts)
            fr, stages = fitted(dv, slice(None), dt, g)
            add("stid", dt, 0.0); add("chronos2", dt, 1.0); add("mean of the two forecasts", dt, 0.5)
            add("one weight per city", dt, fr["one weight per city"]); add("one weight per sensor", dt, fr["one weight per sensor"])
            add("weights from recent errors", dt, recent_weight(dt, g["recent setting"]["windows"], g["recent setting"]["power"]))
            t = g["trees setting"]
            w_trees = tree_weight(stages[t["iterations"]], t["base"], float("inf") if t["slope"] == "hard" else t["slope"])
            add("selector", dt, w_trees if g["chosen form"] == "selector, trees" else fr["selector, linear"])
            rows.setdefault("oracle per target (upper bound)", []).append(
                [float(np.minimum(np.abs(dt["S"] - dt["y"]), np.abs(dt["C"] - dt["y"]))[dt["v"]].mean())] + [float("nan")] * len(REGIMES))
        a = {k: np.array(v) for k, v in rows.items()}
        sig = float(a["stid"][:, 0].std(ddof=1))
        gains = {b: float((a[b][:, 0] - a["selector"][:, 0]).mean()) for b in LINE}
        ok = {b: bool(gains[b] > 2 * sig) for b in LINE}
        room = float((a["mean of the two forecasts"][:, 0] - a["oracle per target (upper bound)"][:, 0]).mean())
        res.append({"dataset": ds, "rows": {k: v.tolist() for k, v in a.items()}, "sigma_seed": sig, "gain": gains, "line": ok, "form": g["chosen form"]})
        L += [f"## {ds}", "", f"Common test windows: {len(dt['rows'])}.  Form: {g['chosen form']}.  sigma_seed: {sig:.4f}.", "",
              "| Row | every valid target | " + " | ".join(REGIMES) + " |", "|---|---|" + "---|" * len(REGIMES)]
        L += [f"| {k} | " + " | ".join(cell(v[:, j]) for j in range(v.shape[1])) + " |" for k, v in a.items()]
        L += ["", "| Baseline that the line reads | Baseline minus selector | In sigma_seed | In % | Below by more than 2 sigma_seed |", "|---|---|---|---|---|"]
        L += [f"| {b} | {gains[b]:+.4f} | {gains[b] / sig:+.1f} | {100 * gains[b] / a[b][:, 0].mean():+.2f} | {ok[b]} |" for b in LINE]
        L += ["", f"Share of the room between the mean of the two forecasts and the oracle per target: {100 * gains['mean of the two forecasts'] / room:.1f} %.", ""]
    stop = any(not r["line"]["mean of the two forecasts"] for r in res)
    verdict = "stop" if stop else "pass" if all(all(r["line"].values()) for r in res) else "between the lines"
    L += [f"**Line: {verdict}.**", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps({"line": verdict, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("gate", "test"))
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(NAME))
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    ap.add_argument("--gate", default="results/fmroute/compare/SELECT_GATE.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS")
    return {"gate": cmd_gate, "test": cmd_test}[args.cmd](args, basicts)


if __name__ == "__main__":
    raise SystemExit(main())
