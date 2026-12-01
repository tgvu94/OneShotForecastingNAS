"""fmteacher: the students with soft targets against the student with the labels alone.  (Survey/experiments/fmteacher-plan.md, Part B)

    python -m pilot.fmteacher_student --datasets metrla pemsbay --out results/fmteacher/compare/STUDENT.md

No GPU.  Reads the forecasts that pilot/fmteacher_student.sbatch wrote under $NAS_ROOT/BasicTS/checkpoints/STID_soft/<DATASET>/
<arm>_s<seed>/ and scores them on the common test windows with the scorer of pilot.fmteacher: the masked MAE in the raw unit,
mean of the 12 steps, for every valid target and per regime (pilot.fmroute, absolute rule).  One row per arm:
  mean and standard deviation (ddof = 1) over the seeds
  gain          the MAE of the arm 'labels' minus the MAE of the arm, every valid target
  in sd         the gain divided by the standard deviation of the arm 'labels'
  share of room the gain divided by the room: the MAE of 'labels' minus the MAE of the forecast 0.5 * labels + 0.5 * chronos2
Two reference rows: zero-shot chronos2, and the forecast 0.5 * labels + 0.5 * chronos2 (it needs the frozen model at every forecast).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from pilot.calibration import BASE, NAME
from pilot.fmroute import HORIZON, REGIMES, WINDOW, load_raw, regime_labels, split_rows

SCOPES = ("all",) + REGIMES
BASELINE = "labels"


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
    row = lambda p: [float(np.abs(p - y)[m].mean()) for m in masks]         # noqa: E731
    C = np.load(BASE / ds / "frozen" / "chronos2_joint_test.npy").astype(np.float64)
    arms: dict[str, dict[int, list[float]]] = {}
    mix: dict[int, list[float]] = {}
    for d in sorted((basicts / "checkpoints" / "STID_soft" / NAME[ds]).glob("*_s*")):
        files = sorted(d.glob("*/test_results/predictions.npy"))
        if not files:
            continue
        arm, seed = d.name.rsplit("_s", 1)
        p = np.memmap(files[-1], dtype=np.float32, mode="r", shape=(len(pub_rows), HORIZON, N, 1))[..., 0]
        p = np.asarray(p[skip:], dtype=np.float64)
        assert p.shape == y.shape == C.shape, (p.shape, y.shape, C.shape)
        arms.setdefault(arm, {})[int(seed)] = row(p)
        if arm == BASELINE:
            mix[int(seed)] = row(0.5 * (p + C))
    L = [f"## {ds}", "", f"Common test windows: {y.shape[0]}; sensors: {N}.", ""]
    if BASELINE not in arms:
        return L + [f"No run of the arm '{BASELINE}'.", ""]
    base = np.array([arms[BASELINE][k] for k in sorted(arms[BASELINE])])
    sd = float(base[:, 0].std(ddof=1)) if len(base) > 1 else float("nan")
    room = float(base[:, 0].mean() - np.array(list(mix.values()))[:, 0].mean())

    def cells(a):
        a = np.array(a)
        return " | ".join(f"{a[:, j].mean():.4f}" + (f" ± {a[:, j].std(ddof=1):.4f}" if len(a) > 1 else "") for j in range(len(SCOPES)))

    L += [f"Standard deviation of '{BASELINE}' over its seeds: {sd:.4f}.  Room: {room:.4f}.", "",
          "| Arm | seeds | " + " | ".join(SCOPES) + " | gain | in sd | share of room |", "|---|---|" + "---|" * (len(SCOPES) + 3),
          f"| chronos2, zero-shot | - | {cells([row(C)])} | | | |",
          f"| 0.5 * {BASELINE} + 0.5 * chronos2 | {len(mix)} | {cells(list(mix.values()))} | | | |"]
    for arm in [BASELINE] + sorted(a for a in arms if a != BASELINE):
        a = np.array([arms[arm][k] for k in sorted(arms[arm])])
        gain = float(base[:, 0].mean() - a[:, 0].mean())
        tail = "| | |" if arm == BASELINE else f"{gain:+.4f} | {gain / sd:+.1f} | {gain / room:+.2f} |"
        L.append(f"| {arm} | {' '.join(str(k) for k in sorted(arms[arm]))} | {cells(a)} | {tail}")
    L += ["", "Per seed, every valid target:", "", "| Arm | " + " | ".join(f"seed {k}" for k in sorted(arms[BASELINE])) + " |",
          "|---|" + "---|" * len(arms[BASELINE])]
    for arm in [BASELINE] + sorted(a for a in arms if a != BASELINE):
        L.append(f"| {arm} | " + " | ".join(f"{arms[arm][k][0]:.4f}" if k in arms[arm] else "-" for k in sorted(arms[BASELINE])) + " |")
    return L + [""]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(NAME))
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS")
    L = ["# fmteacher: STID with soft targets of zero-shot Chronos-2 against STID with the labels alone", "",
         "Masked MAE in the raw unit (mph), mean of the 12 steps, on the common test windows; a target of 0 is missing.  A value",
         "with ± is the mean and the standard deviation (ddof = 1) over the seeds.  The regime columns hold the targets of a window",
         "with that regime label (absolute rule).  A positive gain means that the arm has the lower error.", ""]
    for ds in args.datasets:
        L += city(ds, basicts)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
