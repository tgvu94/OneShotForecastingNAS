"""Lines A and B of Survey/experiments/stkopt-plan.md, Section 8, from the files of the roots results/stkopt/<city>_h1.

  python -m pilot.stkopt_controls pick  --root results/stkopt/metrla_h1        # the choice of the STID grid, as json
  python -m pilot.stkopt_controls table [--out results/stkopt/compare/CONTROLS.md]

Arm B: the STID grid (stidgrid/grid), its choice on validation RMSE, the final seeds (stidgrid/final/best_grid_seed<k>.json) and the
transfer from the other city (stidgrid/final/from_<city>_seed<k>.json), against R4 (stid/seed<k>.json).  Control A: the search
search/meta and its final seeds (final/best_meta_seed<k>_train.json), against arm W (search/warm, final/best_warm_seed<k>_train.json).
"""
import argparse
import glob
import json
import os
import re

import numpy as np

CITIES = ("metrla", "pemsbay")
SIGMA = {"metrla": 0.084, "pemsbay": 0.038}          # sigma_seed of plan Section 4
OTHER = {"metrla": "pemsbay", "pemsbay": "metrla"}


def root_of(city):
    return f"results/stkopt/{city}_h1"


def load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def grid_pick(root):
    rows = load(os.path.join(root, "stidgrid", "grid", "*_seed0.json"))
    if not rows:
        return None, rows
    return min(rows, key=lambda r: r["val_rmse"]), rows


def seeds(pattern):
    rows = load(pattern)
    return np.array([r["test_rmse"] for r in rows]), rows


def t_pick(root, arm):
    """Search seconds of the brackets up to and including the bracket of the final choice (the choice is the last rung of its
    bracket, so its bracket is complete at that point)."""
    ev = load(os.path.join(root, "search", arm, "evals", "*.json"))
    if not ev:
        return None, None
    top = max(e["epochs"] for e in ev)
    pick = min((e for e in ev if e["epochs"] == top), key=lambda e: e["val_rmse"])
    s_pick = int(re.match(r"s(\d+)_", pick["tag"]).group(1))
    seconds = sum(e["seconds"] for e in ev if int(re.match(r"s(\d+)_", e["tag"]).group(1)) >= s_pick)
    return seconds, pick


def fmt(a):
    return f"{a.mean():.3f} (n={a.size})" if a.size else "not run"


def table(out):
    lines = ["# stkopt, plan Section 8: arm B (STID inside the knowledge space) and control A (meta-learning TPE)", "",
             "Plain test RMSE over all targets, 60-minute slots, one step, train fit; mean over seeds.  sigma_seed of plan Section 4.", ""]
    lines += ["## Arm B", "", "| City | R4 | Choice of the grid (windows) | Arm B | Arm B-T (choice of the other city) | Rank of R4 in the grid (validation) | Best test of the grid | Grid GPU-hours | Line B |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c in CITIES:
        r = root_of(c)
        r4, _ = seeds(os.path.join(r, "stid", "seed*.json"))
        pick, grid = grid_pick(r)
        b, _ = seeds(os.path.join(r, "stidgrid", "final", "best_grid_seed*.json"))
        bt, _ = seeds(os.path.join(r, "stidgrid", "final", f"from_{OTHER[c]}_seed*.json"))
        if pick is None:
            lines.append(f"| {c} | {fmt(r4)} | grid not run | | | | | | |")
            continue
        order = sorted(grid, key=lambda g: g["val_rmse"])
        rank = next((i + 1 for i, g in enumerate(order) if (g["cfg"]["lc"], g["cfg"]["ld"], g["cfg"]["lw"]) == (12, 0, 0)), None)
        best_test = min(g["test_rmse"] for g in grid)
        hours = sum(g["seconds"] for g in grid) / 3600
        line = "not read"
        if b.size == 3 and r4.size == 3:
            line = "pass" if b.mean() < r4.mean() - 2 * SIGMA[c] else "fail"
        w = pick["cfg"]
        lines.append(f"| {c} | {fmt(r4)} | ({w['lc']}, {w['ld']}, {w['lw']}), {len(grid)} of 480 | {fmt(b)} | {fmt(bt)} | {rank} | {best_test:.3f} | "
                     f"{hours:.2f} | {line} |")
    lines += ["", "## Control A", "", "| City | Arm W | Control A | W - C | Read | t_pick W (s) | t_pick C (s) | Choice of C |", "|---|---|---|---|---|---|---|---|"]
    for c in CITIES:
        r = root_of(c)
        w, _ = seeds(os.path.join(r, "final", "best_warm_seed*_train.json"))
        a, _ = seeds(os.path.join(r, "final", "best_meta_seed*_train.json"))
        tw, _ = t_pick(r, "warm")
        tc, pc = t_pick(r, "meta")
        read = "not read"
        if w.size == 3 and a.size == 3:
            d = w.mean() - a.mean()
            read = "W ahead" if d < -SIGMA[c] else ("C ahead" if d > SIGMA[c] else "level")
        diff = f"{w.mean() - a.mean():+.3f}" if w.size and a.size else ""
        lines.append(f"| {c} | {fmt(w)} | {fmt(a)} | {diff} | {read} | {tw if tw is None else round(tw)} | {tc if tc is None else round(tc)} | "
                     f"{pc['tag'] if pc else ''} |")
    text = "\n".join(lines) + "\n"
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pick", "table"])
    ap.add_argument("--root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "pick":
        pick, grid = grid_pick(a.root)
        print(json.dumps(dict(cfg=pick["cfg"], val_rmse=pick["val_rmse"], test_rmse=pick["test_rmse"], n=len(grid))))
    else:
        table(a.out)


if __name__ == "__main__":
    main()
