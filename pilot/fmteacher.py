"""fmteacher: is a frozen model a useful teacher for a small trained model?  (Survey/experiments/fmteacher-plan.md)

    python -m pilot.fmteacher --datasets metrla pemsbay --out results/fmteacher/compare/GATE.md

No GPU.  Reads the stored forecasts of pilot.calibration on the common test windows: STID under the published protocol
(BasicTS, one file per seed) and zero-shot Chronos-2 (chronos2_joint).  One scorer: the masked MAE in the raw unit, mean of the
12 steps, for every valid target and per regime (pilot.fmroute, absolute rule).  Rows of the table, each per seed of STID:
  stid, chronos2                the two sides alone
  share of targets              the share of the valid targets where the absolute error of the frozen model is the lower one
  mean of stid and chronos2     the forecast 0.5 * stid + 0.5 * chronos2; nothing is chosen on the test split
  mean of two stid seeds        the control of the row above: two trained models and no frozen model
  oracle per regime, per sensor and regime, per target      the side with the lower TEST error in each cell; upper bounds
  best weight                   the weight a of a * chronos2 + (1 - a) * stid with the lowest TEST error, a in steps of 0.1
"""
from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path

import numpy as np

from pilot.calibration import BASE, NAME, RUNS, SEEDS
from pilot.fmroute import HORIZON, REGIMES, WINDOW, load_raw, regime_labels, split_rows

SCOPES = ("all",) + REGIMES


def city(ds: str, basicts: Path) -> list[str]:
    raw = load_raw(ds)[:, :, 0].astype(np.float32)
    n, N = raw.shape
    test_len = int(n * 0.2)
    pub_rows = (n - test_len) + 12 + np.arange(test_len - 23)              # first target row of every published test window
    our_rows = split_rows(n, WINDOW, HORIZON, "test")
    skip = int(our_rows[0] - pub_rows[0])
    y = raw[our_rows[:, None] + np.arange(HORIZON)[None]].astype(np.float64)
    v = y != 0
    lab = np.broadcast_to(regime_labels(ds, "test", load_raw(ds), "absolute")[:, None, :], y.shape)
    masks = [v] + [v & (lab == i) for i in range(len(REGIMES))]
    S = []
    for k in SEEDS:
        f = sorted((basicts / "checkpoints" / RUNS["STID"] / NAME[ds] / f"full_s{k}").glob("*/test_results/predictions.npy"))[-1]
        p = np.memmap(f, dtype=np.float32, mode="r", shape=(len(pub_rows), HORIZON, N, 1))[..., 0]
        S.append(np.asarray(p[skip:], dtype=np.float64))
    C = np.load(BASE / ds / "frozen" / "chronos2_joint_test.npy").astype(np.float64)
    assert C.shape == y.shape == S[0].shape, (C.shape, y.shape, S[0].shape)
    eC = np.abs(C - y)
    row = lambda e: [float(e[m].mean()) for m in masks]                     # noqa: E731
    alphas = np.round(np.arange(0.0, 1.01, 0.1), 1)
    out = {k: [] for k in ("stid", "share of targets where chronos2 has the lower error", "mean of stid and chronos2",
                           "oracle per regime", "oracle per sensor and regime", "oracle per target", "best weight")}
    best, sensors = [], []
    for p in S:
        eS = np.abs(p - y)
        out["stid"].append(row(eS))
        out["share of targets where chronos2 has the lower error"].append([float((eC[m] < eS[m]).mean()) for m in masks])
        out["mean of stid and chronos2"].append(row(np.abs(0.5 * (p + C) - y)))
        pick_r, pick_s = np.zeros(y.shape, bool), np.zeros(y.shape, bool)
        for i in range(len(REGIMES)):
            m = masks[i + 1]
            if eC[m].mean() < eS[m].mean():
                pick_r |= lab == i
            pick_s |= (lab == i) & (np.where(m, eC, 0).sum((0, 1)) < np.where(m, eS, 0).sum((0, 1)))[None, None, :]
        out["oracle per regime"].append(row(np.where(pick_r, eC, eS)))
        out["oracle per sensor and regime"].append(row(np.where(pick_s, eC, eS)))
        out["oracle per target"].append(row(np.minimum(eC, eS)))
        per = [float(np.abs(a * C + (1 - a) * p - y)[v].mean()) for a in alphas]
        a = float(alphas[int(np.argmin(per))])
        best.append(a)
        out["best weight"].append(row(np.abs(a * C + (1 - a) * p - y)))
        sensors.append(float(((np.where(v, eC, 0).sum((0, 1)) / v.sum((0, 1))) < (np.where(v, eS, 0).sum((0, 1)) / v.sum((0, 1)))).mean()))
    out["mean of two stid seeds"] = [row(np.abs(0.5 * (S[a] + S[b]) - y)) for a, b in itertools.combinations(range(len(S)), 2)]
    out["mean of three stid seeds"] = [row(np.abs(sum(S) / len(S) - y))]
    out["mean of three stid seeds, then the mean with chronos2"] = [row(np.abs(0.5 * sum(S) / len(S) + 0.5 * C - y))]

    def cell(vals, j, digits=4):
        a = np.array(vals)[:, j]
        return f"{a.mean():.{digits}f}" + (f" ± {a.std(ddof=1):.{digits}f}" if len(a) > 1 else "")

    L = [f"## {ds}", "",
         f"Common test windows: {y.shape[0]}; sensors: {N}.  Share of the valid targets: "
         + ", ".join(f"{r} {masks[i + 1].sum() / v.sum():.3f}" for i, r in enumerate(REGIMES)) + ".",
         f"Share of the sensors where chronos2 has the lower MAE: {np.mean(sensors):.3f} ± {np.std(sensors, ddof=1):.3f}.  "
         f"Best weight of chronos2 per seed of stid: {best}.", "",
         "| Row | " + " | ".join(SCOPES) + " |", "|---|" + "---|" * len(SCOPES),
         "| chronos2 | " + " | ".join(f"{x:.4f}" for x in row(eC)) + " |"]
    for k, vals in out.items():
        L.append(f"| {k} | " + " | ".join(cell(vals, j) for j in range(len(SCOPES))) + " |")
    return L + [""]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(NAME))
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS")
    L = ["# fmteacher: the stored forecasts of STID and of zero-shot Chronos-2 on the common test windows", "",
         "Masked MAE in the raw unit (mph), mean of the 12 steps; a target of 0 is missing.  A value with ± is the mean and the",
         "standard deviation (ddof = 1) over the 3 seeds of STID, or over the 3 pairs of seeds.  The regime columns hold the targets",
         "of a window with that regime label (absolute rule).  The oracle rows and the best weight read the test split.", ""]
    for ds in args.datasets:
        L += city(ds, basicts)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
