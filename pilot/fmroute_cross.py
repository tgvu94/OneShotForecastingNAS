"""fmroute: a selector between Chronos-2 and STID that is learned on other cities and used at a new city with no fit there.

    python -m pilot.fmroute_cross rows --dataset pems03                 (the windows that Chronos-2 forecasts at a source)
    python -m pilot.fmroute_cross forward --dataset pems03              (the BasicTS venv; STID after the budget)
    python -m pilot.fmroute_cross train --seed 0                        (a GPU; the fits that choose the selector)
    python -m pilot.fmroute_cross choose                                (the choice and the gate, on source cities only)
    python -m pilot.fmroute_cross final                                 (a GPU; refuses to run unless the gate is met)
    python -m pilot.fmroute_cross city                                  (a GPU; the fits at the target and the test part)
    python -m pilot.fmroute_cross table --out results/fmroute/compare/CROSS_CITY.md

Plan: Survey/experiments/fmroute-plan.md, Section 13.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from pilot import fmroute_long as fl

H, LENGTHS, SEEDS = fl.H, fl.LENGTHS, fl.SEEDS
SCORED, SOURCES = fl.SCORED, ("pems03", "pems07")
CITIES = SCORED + SOURCES
ROOT = Path("results/fmroute/crosscity_in288_out12")
LAST_DAY, STRIDE, AGAIN = 42, 3, 12
FIT_CAP, VAL_CAP = 2000, 500
EPOCHS, WINDOWS, BATCH, HIDDEN, LR = 40, 6000, 32, 128, 1e-3
TUNE_EPOCHS, TUNE_LR = 20, 1e-4
SHIFTS = [float(x) for x in np.round(np.arange(-1.0, 1.01, 0.25), 2)]
SPANS, RECENT_SPANS, POWERS = (12, 288), (12, 48, 288), (1, 2, 4, 8)
FORMS = {"step": False, "step_pool": True}
ARMS = ("two", "three")
SIMPLE = [f"{kind}{e}" for e in (2, 3) for kind in ("mean", "fixed", "recent")]
OLD_BEST = {"pems04": 28, "pems08": 28, "metrla": 45, "pemsbay": None}
HALF = {"pems04": 14, "pems08": 14, "metrla": 30, "pemsbay": 45}


# ------------------------------------------------------------------------------------------------------------- forecasts
def train_end(ds: str, n: int) -> int:
    return n - int(n * 0.2) - int(n * fl.CITY[ds]["val"])


def forward_dir(ds: str) -> Path:
    return fl.root(ds) / "chronos_forward"


def cmd_rows(args, basicts: Path) -> int:
    ds = args.dataset
    last = train_end(ds, fl.record(ds, basicts).shape[0]) - H
    if ds in SOURCES:
        rows = np.arange(288, min(last, 288 * LAST_DAY - H) + 1, STRIDE)
    else:
        old = np.load(Path("results/fmroute") / f"{ds}_in12_out12" / "chronos_budget" / "rows_budget.npy")
        rows = np.concatenate([old[-AGAIN:], np.arange(old[-1] + STRIDE, last + 1, STRIDE)])
    out = forward_dir(ds)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rows_forward.npy", rows)
    print(json.dumps({"dataset": ds, "windows": int(len(rows)), "first_target_rows": [int(rows[0]), int(rows[-1])], "rows of the training part": last + H}))
    return 0


def frozen(ds: str, n: int):
    """(position of a first target row or -1, the forecasts of Chronos-2, the largest gap on the windows that ran twice)."""
    if ds in ("metrla", "pemsbay"):
        return (*fl.chronos_budget(ds, n), None)
    rows, new = np.load(forward_dir(ds) / "rows_forward.npy"), np.load(forward_dir(ds) / "forecast_forward.npy")
    if ds in SOURCES:
        pos = np.full(n, -1, dtype=np.int64)
        pos[rows] = np.arange(len(rows))
        return pos, new, None
    pos, old = fl.chronos_budget(ds, n)
    old = np.asarray(old)
    gap = float(np.abs(old[pos[rows[:AGAIN]]] - new[:AGAIN]).max())
    pos[rows[AGAIN:]] = len(old) + np.arange(len(rows) - AGAIN)
    return pos, np.concatenate([old, new[AGAIN:]]), gap


def cmd_forward(args, basicts: Path) -> int:
    import torch
    ds = args.dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = fl.record(ds, basicts)
    n = data.shape[0]
    pos, _, gap = frozen(ds, n)
    if gap is not None:
        print(f"{ds}: largest gap of Chronos-2 on the windows that ran twice {gap:.6f}")
    sd, end = fl.root(ds) / "stid", train_end(ds, n)
    sd.mkdir(parents=True, exist_ok=True)
    has = np.flatnonzero(pos >= 0)
    for days in fl.CITY[ds]["days"]:
        fit = fl.budget_rows(days)[1]
        x = np.asarray(data[:fit, :, 0])
        mean, std = float(x.mean()), float(x.std())
        stop, rows = fl.stop_targets(days), has[(has >= 288 * days) & (has + H <= end)]
        np.save(sd / f"forward_days{days}_rows.npy", rows)
        for length, seed in itertools.product(LENGTHS, SEEDS):
            tag = f"in{length}_days{days}_seed{seed}"
            if (sd / f"forward_{tag}.json").exists():
                continue
            model, info = fl.load_run(ds, length, days, seed, basicts, data.shape[1], device)
            if model is None:
                print(f"absent: {ds} {tag}")
                return 1
            c, p = fl.forecast(model, data, stop, length, mean, std, device), fl.forecast(model, data, rows, length, mean, std, device)
            np.save(sd / f"forward_{tag}.npy", p)
            if ds in SOURCES:
                np.save(sd / f"stop_{tag}.npy", c)
            info.update(dataset=ds, input_len=length, days=days, seed=seed, check_mae=fl.mae(c, fl.targets_of(data, stop)), forward_windows=len(rows),
                        forward_mae=fl.mae(p, np.asarray(data[int(rows[0]):int(rows[-1]) + H, :, 0])[(rows - rows[0])[:, None] + np.arange(H)].astype(np.float64)))
            (sd / f"forward_{tag}.json").write_text(json.dumps(info, indent=2))
            print(json.dumps({k: info[k] for k in ("dataset", "input_len", "days", "seed", "val_mae_best_of_the_log", "check_mae", "forward_windows", "forward_mae")}))
    return 0


# ---------------------------------------------------------------------------------------------------------------- windows
def load_city(ds: str, basicts: Path) -> dict:
    data = fl.record(ds, basicts)
    n = data.shape[0]
    pos, soft, gap = frozen(ds, n)
    length = {}
    for b in fl.CITY[ds]["days"]:
        if ds in SOURCES:
            stop = {L: np.mean([json.loads((fl.root(ds) / "stid" / f"forward_in{L}_days{b}_seed{s}.json").read_text())["check_mae"] for s in SEEDS]) for L in LENGTHS}
            length[b] = min(LENGTHS, key=stop.get)
        else:
            length[b] = fl.chosen_length(ds, b)
    return {"ds": ds, "data": data, "n": n, "pos": pos, "soft": soft, "gap": gap, "length": length, "days": fl.CITY[ds]["days"]}


def part_rows(c: dict, b: int, seed: int, sides: tuple, part: str):
    """(first target rows, one forecast array per side) of a part: forward, stop, oof or test."""
    ds, sd = c["ds"], fl.root(c["ds"]) / "stid"
    if part == "test":
        common = fl.common_count(c["n"])
        C = np.load(fl.CITY[ds]["chronos"], mmap_mode="r")
        return fl.part_targets(ds, c["n"], "test")[-common:], [np.asarray(C[len(C) - common:])] + [np.load(sd / f"test_in{L}_days{b}_seed{seed}.npy") for L in sides]
    if part == "forward":
        rows = np.load(sd / f"forward_days{b}_rows.npy")
        assert rows[0] >= 288 * b and rows[-1] + H <= train_end(ds, c["n"])
    elif part == "stop":
        rows = fl.stop_targets(b)
    else:
        rows = np.load(sd / f"oof_in{sides[0]}_days{b}_seed{seed}_rows.npy")
    keep = c["pos"][rows] >= 0
    if part != "forward":
        assert rows[-1] + H <= 288 * b
    return rows[keep], [np.asarray(c["soft"][c["pos"][rows[keep]]])] + [np.load(sd / f"{part}_in{L}_days{b}_seed{seed}.npy", mmap_mode="r")[keep] for L in sides]


def side_errors(y: np.ndarray, F: list) -> list:
    v = y != 0
    cnt = v.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return [(np.abs(f - y) * v).sum(1) / cnt for f in F]


def window_values(c: dict, rows: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    lo, hi = int(rows[0]) + int(offsets[0]), int(rows[-1]) + int(offsets[-1]) + 1
    return np.asarray(c["data"][lo:hi, :, 0])[(rows - lo)[:, None] + offsets]


def describe(c: dict, b: int, seed: int, sides: tuple) -> dict:
    """The scale and the description of each sensor, from the budget only."""
    x = np.asarray(c["data"][:fl.budget_rows(b)[1], :, 0], dtype=np.float64)
    x[x == 0] = np.nan
    mean, std = float(np.nanmean(x)), float(np.nanstd(x))
    ok = np.isfinite(x).sum(0) > 1
    m, s = np.full(x.shape[1], mean), np.full(x.shape[1], std)
    m[ok], s[ok] = np.nanmean(x[:, ok], 0), np.nanstd(x[:, ok], 0)
    s = np.maximum(s, 0.1 * std)
    rows, F = part_rows(c, b, seed, sides, "stop")
    y = window_values(c, rows, np.arange(H))
    v = y != 0
    err = [np.where(v, np.abs(f - y), 0).sum((0, 1)) / np.maximum(v.sum((0, 1)), 1) / s for f in F]
    return {"m": m.astype(np.float32), "s": s.astype(np.float32), "text": np.stack(err + [s / np.maximum(m, 1e-6), s / std], -1).astype(np.float32)}


def windows(c: dict, b: int, seed: int, sides: tuple, part: str, device, cap: int = 0, recent: bool = False) -> dict:
    """The inputs, the forecasts and the labels of a part as tensors [W, N, ...]; the recent errors read every window of the part."""
    import torch
    from pilot.fmroute_neural import recent_rows
    d = describe(c, b, seed, sides)
    rows, F = part_rows(c, b, seed, sides, part)
    e = side_errors(window_values(c, rows, np.arange(H)), F)
    i = np.unique(np.linspace(0, len(rows) - 1, cap).astype(int)) if cap and len(rows) > cap else np.arange(len(rows))
    r = rows[i]
    y, h = window_values(c, r, np.arange(H)), window_values(c, r, np.arange(-H, 0))
    F = [np.asarray(f[i], dtype=np.float32) for f in F]
    m, s = d["m"], d["s"]
    hv, N = h != 0, y.shape[2]
    seq = [np.where(hv, (h - m) / s, 0), hv] + [(f - m) / s for f in F] + [(f - F[0]) / s for f in F[1:]]
    rec = [recent_rows(rows, x, k)[i] / s for k in SPANS for x in e]
    flags = [~np.isfinite(rec[k * len(F)]) for k in range(len(SPANS))]
    ang = 2 * np.pi * np.asarray(c["data"][r, 0, 1], dtype=np.float64)
    day = np.eye(7, dtype=np.float32)[np.rint(np.asarray(c["data"][r, 0, 2], dtype=np.float64) * 7).astype(int) % 7]
    clock = np.concatenate([np.sin(ang)[:, None], np.cos(ang)[:, None], day], 1)
    X = np.concatenate([np.moveaxis(a, 1, 2).astype(np.float32) for a in seq] + [np.nan_to_num(a)[..., None].astype(np.float32) for a in rec + flags]
                       + [np.broadcast_to(d["text"][None], (len(r), *d["text"].shape)), np.broadcast_to(clock[:, None].astype(np.float32), (len(r), N, 9))], -1)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)                 # noqa: E731
    out = {"X": t(np.clip(X, -10, 10)), "F": t(np.stack([np.moveaxis(f, 1, 2) for f in F], -1)), "y": t(np.moveaxis(y, 1, 2).astype(np.float32)), "v": t(np.moveaxis(y != 0, 1, 2))}
    if recent:
        out["R"] = t(np.stack([np.stack([recent_rows(rows, x, k)[i] for x in e], -1) for k in RECENT_SPANS], -1).astype(np.float32))
    return out


def join(parts: list) -> dict:
    import torch
    out = {k: torch.cat([p[k] for p in parts]) for k in ("X", "F", "y", "v")}
    out["unit"] = mae_of(torch.full((out["F"].shape[-1],), 1.0 / out["F"].shape[-1], device=out["F"].device), out)
    return out


def mae_of(w, d: dict) -> float:
    total = 0.0
    for a in range(0, len(d["y"]), 1024):
        s = slice(a, a + 1024)
        u = w[s] if w.dim() == 4 else w
        total += float((((u * d["F"][s]).sum(-1) - d["y"][s]).abs() * d["v"][s]).double().sum())
    return total / float(d["v"].sum())


# --------------------------------------------------------------------------------------------------------------- selector
def network(dim: int, sides: int, pool: bool):
    import torch
    from torch import nn

    class Selector(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Sequential(nn.Linear(dim, HIDDEN), nn.ReLU())
            self.rest = nn.Sequential(nn.Linear(HIDDEN * (2 if pool else 1), HIDDEN), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, H * sides))

        def forward(self, x):                                                          # [B, N, dim] -> logits [B, N, H, sides]
            h = self.first(x)
            if pool:
                h = torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1)
            return self.rest(h).view(*x.shape[:2], H, sides)
    return Selector()


def fit(tensors: list, form: str, seed: int, epochs: int, lr: float, count: int, device, model=None):
    """Yields the model after each epoch; an epoch draws `count` windows, in equal parts from the cities."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    model = (model or network(tensors[0]["X"].shape[-1], tensors[0]["F"].shape[-1], FORMS[form])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    per = math.ceil(count / len(tensors) / BATCH)
    for _ in range(epochs):
        model.train()
        plan = []
        for t in tensors:
            i = torch.randperm(len(t["X"]))[:per * BATCH].to(device)
            plan += [(t, i[a:a + BATCH]) for a in range(0, len(i), BATCH)]
        for j in torch.randperm(len(plan)).tolist():
            t, i = plan[j]
            blend = (torch.softmax(model(t["X"][i]), -1) * t["F"][i]).sum(-1)
            loss = (blend - t["y"][i]).abs()[t["v"][i]].mean() / t["unit"]
            opt.zero_grad(); loss.backward(); opt.step()
        yield model


def shifted_maes(model, d: dict, shifts) -> list:
    import torch
    model.eval()
    total = torch.zeros(len(shifts), dtype=torch.float64, device=d["y"].device)
    with torch.no_grad():
        for a in range(0, len(d["y"]), 256):
            s = slice(a, a + 256)
            z = model(d["X"][s])
            for k, shift in enumerate(shifts):
                u = z.clone()
                u[..., 0] += shift
                total[k] += (((torch.softmax(u, -1) * d["F"][s]).sum(-1) - d["y"][s]).abs() * d["v"][s]).double().sum()
    return (total / d["v"].sum()).tolist()


def mean_weights(model, d: dict, shift: float) -> list:
    import torch
    model.eval()
    total = 0
    with torch.no_grad():
        for a in range(0, len(d["y"]), 256):
            z = model(d["X"][a:a + 256])
            z[..., 0] += shift
            total = total + torch.softmax(z, -1).mean((1, 2)).double().sum(0)
    return (total / len(d["y"])).tolist()


def simple_blends(stop: dict, d: dict) -> dict:
    """MAE of the blends with no learned network; `recent` holds one value per span and power."""
    import torch
    E, dev = d["F"].shape[-1], d["F"].device
    steps = 20 if E == 2 else 10
    grid = [torch.tensor(w, dtype=torch.float32, device=dev) / steps for w in itertools.product(range(steps + 1), repeat=E) if sum(w) == steps]
    best = min(grid, key=lambda w: mae_of(w, stop))
    out = {f"mean{E}": mae_of(torch.full((E,), 1.0 / E, device=dev), d), f"fixed{E}": mae_of(best, d), f"weights{E}": best.tolist(), f"recent{E}": {}}
    for k, span in enumerate(RECENT_SPANS):
        for p in POWERS:
            q = d["R"][..., k].clamp_min(1e-3).pow(-float(p))
            w = torch.nan_to_num(q / q.sum(-1, keepdim=True), nan=1.0 / E)
            out[f"recent{E}"][f"{span},{p}"] = mae_of(w[:, :, None, :], d)
    return out


def arm_sides(c: dict, b: int, arm: str) -> tuple:
    return (c["length"][b],) if arm == "two" else LENGTHS


# ------------------------------------------------------------------------------------------------- the choice on the sources
def source_tensors(c: dict, arm: str, seed: int, device) -> dict:
    sets = [LENGTHS] if arm == "three" else [(L,) for L in LENGTHS]
    return join([windows(c, b, seed, s, "forward", device, FIT_CAP) for b in c["days"] for s in sets])


def pairs() -> list:
    return [p for p in itertools.combinations(CITIES, 2) if set(p) & set(SCORED)]


def cmd_train(args, basicts: Path) -> int:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed, out = args.seed, ROOT / "choice"
    out.mkdir(parents=True, exist_ok=True)
    cities = {ds: load_city(ds, basicts) for ds in CITIES}
    print("input length per budget", {ds: c["length"] for ds, c in cities.items()})
    for arm in ARMS:
        t0 = time.time()
        fits = {ds: source_tensors(c, arm, seed, device) for ds, c in cities.items()}
        held = {}
        for ds, c in cities.items():
            held[ds], rows = [], {}
            for b in c["days"]:
                s = arm_sides(c, b, arm)
                d = windows(c, b, seed, s, "forward", device, VAL_CAP, recent=True)
                held[ds].append(d)
                rows[b] = simple_blends(windows(c, b, seed, s, "stop", device), d)
            (out / f"simple_{arm}_{ds}_s{seed}.json").write_text(json.dumps(rows, indent=1))
        print(f"{arm} seed {seed}: windows loaded in {time.time() - t0:.0f} s; fit windows {({ds: len(t['X']) for ds, t in fits.items()})}", flush=True)
        for form, pair in itertools.product(FORMS, pairs()):
            f = out / f"{arm}_{form}_no_{pair[0]}_{pair[1]}_s{seed}.npz"
            if f.exists():
                continue
            t0, grid = time.time(), {ds: [] for ds in pair}
            for model in fit([fits[ds] for ds in CITIES if ds not in pair], form, seed, args.epochs, LR, WINDOWS, device):
                for ds in pair:
                    grid[ds].append([shifted_maes(model, d, SHIFTS) for d in held[ds]])
            np.savez(f, **{ds: np.array(g) for ds, g in grid.items()})                  # [epoch, budget, shift]
            print(f"{arm} {form} without {pair} seed {seed} {time.time() - t0:.0f} s", {ds: round(float(np.min(np.mean(g, 1))), 4) for ds, g in grid.items()}, flush=True)
        del fits, held
        torch.cuda.empty_cache()
    return 0


def simple_rows(ds: str) -> dict:
    """blend -> [seed, budget] MAE at a source city; a recent blend has one entry per span and power."""
    out = {}
    for s in SEEDS:
        for arm, e in zip(ARMS, (2, 3)):
            r = json.loads((ROOT / "choice" / f"simple_{arm}_{ds}_s{s}.json").read_text())
            for b, v in r.items():
                for k in (f"mean{e}", f"fixed{e}"):
                    out.setdefault(k, {}).setdefault(s, []).append(v[k])
                for k, x in v[f"recent{e}"].items():
                    out.setdefault(f"recent{e}", {}).setdefault(k, {}).setdefault(s, []).append(x)
    arr = lambda d: np.array([d[s] for s in SEEDS])                                     # noqa: E731
    return {k: ({q: arr(x) for q, x in v.items()} if k.startswith("recent") else arr(v)) for k, v in out.items()}


def recent_setting(simple: dict, cities: list, e: int) -> str:
    ratio = lambda q: np.mean([(simple[c][f"recent{e}"][q] / simple[c]["mean2"]).mean() for c in cities])      # noqa: E731
    return min(simple[cities[0]][f"recent{e}"], key=ratio)


def cmd_choose(args, basicts: Path) -> int:
    simple = {ds: simple_rows(ds) for ds in CITIES}
    res, L = {}, ["| Target | Chosen: arm, form, epoch, shift | " + " | ".join(f"At {c}" for c in CITIES) + " | Mean | Gate |", "|---" * (len(CITIES) + 4) + "|"]
    for D in SCORED:
        src = [c for c in CITIES if c != D]
        cands = {}
        for arm, form in itertools.product(ARMS, FORMS):
            g = {}
            for C in src:
                pair = next(p for p in pairs() if set(p) == {C, D})
                m = np.stack([np.load(ROOT / "choice" / f"{arm}_{form}_no_{pair[0]}_{pair[1]}_s{s}.npz")[C] for s in SEEDS])     # [seed, epoch, budget, shift]
                g[C] = (m / simple[C]["mean2"][:, None, :, None]).mean((0, 2))
            mean = np.mean(list(g.values()), 0)
            e, k = np.unravel_index(int(mean.argmin()), mean.shape)
            cands[f"{arm},{form}"] = {"arm": arm, "form": form, "epoch": int(e) + 1, "shift": SHIFTS[k], "score": float(mean[e, k]), "at": {C: float(g[C][e, k]) for C in src}}
        best = min(cands.values(), key=lambda c: c["score"])
        two = min((c for c in cands.values() if c["arm"] == "two"), key=lambda c: c["score"])
        ratio, rows = {}, {}
        for C in src:
            rest = [c for c in src if c != C]
            q = {k: (v if not k.startswith("recent") else v[recent_setting(simple, rest, int(k[-1]))]) for k, v in simple[C].items()}
            rows[C] = {k: float((v / simple[C]["mean2"]).mean()) for k, v in q.items()}
            ratio[C] = best["at"][C] / min(rows[C].values())
        met = bool(np.mean(list(ratio.values())) < 1)
        res[D] = {"chosen": best, "two sides": two, "candidates": cands, "simple blends": rows, "ratio to the best simple blend": ratio, "mean ratio": float(np.mean(list(ratio.values()))), "met": met,
                  "recent setting": {str(e): recent_setting(simple, src, e) for e in (2, 3)}}
        L.append(f"| {D} | {best['arm']}, {best['form']}, {best['epoch']}, {best['shift']:+.2f} | " + " | ".join(f"{ratio[c]:.4f}" if c in ratio else "" for c in CITIES) + f" | {res[D]['mean ratio']:.4f} | {met} |")
    ok = sum(r["met"] for r in res.values()) >= 2
    (ROOT / "choice.json").write_text(json.dumps({"gate": ok, "targets": res, "table": L}, indent=1))
    print("\n".join(L), f"\ngate: {'met' if ok else 'not met'}")
    print(json.dumps({D: {k: round(v["score"], 4) for k, v in r["candidates"].items()} for D, r in res.items()}))
    return 0


def gate() -> dict:
    c = json.loads((ROOT / "choice.json").read_text())
    if not c["gate"]:
        raise SystemExit("refusing: the gate on the source cities is not met, the test part is not read")
    return c["targets"]


# ------------------------------------------------------------------------------------------------------- the target cities
def cmd_final(args, basicts: Path) -> int:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    choice, out = gate(), ROOT / "final"
    out.mkdir(parents=True, exist_ok=True)
    cities = {ds: load_city(ds, basicts) for ds in CITIES}
    for seed, arm in itertools.product(SEEDS, ARMS):
        todo = []
        for D, r in choice.items():
            if r["chosen"]["arm"] == arm:
                todo += [(D, "all", r["chosen"], [c for c in CITIES if c != D]), (D, "three_sources", r["chosen"], [c for c in SCORED if c != D])]
            if arm == "two" and r["chosen"]["arm"] != "two":
                todo.append((D, "two_sides", r["two sides"], [c for c in CITIES if c != D]))
        todo = [t for t in todo if not (out / f"{t[0]}_{t[1]}_s{seed}.pt").exists()]
        if not todo:
            continue
        fits = {ds: source_tensors(c, arm, seed, device) for ds, c in cities.items()}
        for D, name, cand, src in todo:
            assert D not in src
            t0 = time.time()
            for model in fit([fits[c] for c in src], cand["form"], seed, cand["epoch"], LR, WINDOWS, device):
                pass
            torch.save({"state": model.state_dict(), "cand": cand, "sources": src, "seconds": time.time() - t0}, out / f"{D}_{name}_s{seed}.pt")
            print(f"final {D} {name} {arm} {cand['form']} epochs {cand['epoch']} seed {seed} {time.time() - t0:.0f} s", flush=True)
        del fits
        torch.cuda.empty_cache()
    return 0


def stored(D: str, name: str, seed: int, dim: int, device):
    import torch
    s = torch.load(ROOT / "final" / f"{D}_{name}_s{seed}.pt", map_location=device)
    model = network(dim, 2 if s["cand"]["arm"] == "two" else 3, FORMS[s["cand"]["form"]]).to(device)
    model.load_state_dict(s["state"])
    return model, s["cand"]


def fit_at_city(c: dict, b: int, r: dict, device) -> dict:
    """The two arms with a fit on the out-of-fold windows of the budget: from the transferred weights and from a random start."""
    side = (c["length"][b],)
    name = "all" if r["chosen"]["arm"] == "two" else "two_sides"
    runs, t0 = {"tuned": {}, "random": {}}, time.time()
    for seed in SEEDS:
        t, stop = join([windows(c, b, seed, side, "oof", device)]), windows(c, b, seed, side, "stop", device)
        model, cand = stored(c["ds"], name, seed, t["X"].shape[-1], device)
        keep = [({k: v.clone() for k, v in model.state_dict().items()}, shifted_maes(model, stop, SHIFTS))]
        for m in fit([t], cand["form"], seed, TUNE_EPOCHS, TUNE_LR, len(t["X"]), device, model):
            keep.append(({k: v.clone() for k, v in m.state_dict().items()}, shifted_maes(m, stop, SHIFTS)))
        runs["tuned"].setdefault(cand["form"], []).append(keep)
        for form in FORMS:
            runs["random"].setdefault(form, []).append([({k: v.clone() for k, v in m.state_dict().items()}, shifted_maes(m, stop, SHIFTS))
                                                        for m in fit([t], form, seed, EPOCHS, LR, len(t["X"]), device)])
    out = {"seconds": time.time() - t0, "fit_windows": len(t["X"])}
    for arm, forms in runs.items():
        grid = {form: np.mean([[e[1] for e in run] for run in per], 0) for form, per in forms.items()}
        form = min(grid, key=lambda f: grid[f].min())
        e, k = np.unravel_index(int(grid[form].argmin()), grid[form].shape)
        maes = []
        for seed in SEEDS:
            d = windows(c, b, seed, side, "test", device)
            m = network(d["X"].shape[-1], 2, FORMS[form]).to(device)
            m.load_state_dict(forms[form][seed][e][0])
            maes.append(shifted_maes(m, d, [SHIFTS[k]])[0])
        out[arm] = {"form": form, "epoch": int(e) + (arm == "random"), "shift": SHIFTS[k], "test": maes}
    return out


def cmd_city(args, basicts: Path) -> int:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    choice, out = gate(), ROOT / "test"
    out.mkdir(parents=True, exist_ok=True)
    for D, r in choice.items():
        if (out / f"{D}.json").exists():
            continue
        c = load_city(D, basicts)
        arm, shift = r["chosen"]["arm"], r["chosen"]["shift"]
        res = {}
        for b in c["days"]:
            rows = {k: [] for k in ["transferred", "three sources", "mean weights"] + SIMPLE}
            for seed in SEEDS:
                for a, e in zip(ARMS, (2, 3)):
                    s = arm_sides(c, b, a)
                    d = windows(c, b, seed, s, "test", device, recent=True)
                    q = simple_blends(windows(c, b, seed, s, "stop", device), d)
                    rows[f"mean{e}"].append(q[f"mean{e}"]); rows[f"fixed{e}"].append(q[f"fixed{e}"])
                    rows[f"recent{e}"].append(q[f"recent{e}"][r["recent setting"][str(e)]])
                    if a == arm:
                        for key, name in (("transferred", "all"), ("three sources", "three_sources")):
                            model, _ = stored(D, name, seed, d["X"].shape[-1], device)
                            rows[key].append(shifted_maes(model, d, [shift])[0])
                            if name == "all":
                                rows["mean weights"].append(mean_weights(model, d, shift))
                    del d
            res[b] = {"length": c["length"][b], "rows": rows}
            if b in c["days"][-2:]:
                res[b]["fit at the city"] = fit_at_city(c, b, r, device)
            print(D, b, {k: round(float(np.mean(v)), 4) for k, v in rows.items() if k != "mean weights"}, res[b].get("fit at the city", ""), flush=True)
        (out / f"{D}.json").write_text(json.dumps({"dataset": D, "gap of Chronos-2 on the windows that ran twice": c["gap"], "budgets": res}, indent=1))
    return 0


# ----------------------------------------------------------------------------------------------------------------- table
def cmd_table(args, basicts: Path) -> int:
    ch = json.loads((ROOT / "choice.json").read_text())
    local = {(r["dataset"], r["days"]): r["selector"] for r in json.loads(Path("results/fmroute/compare/LONG_INPUT_SELECTOR.json").read_text())["rows"]}
    L = ["# fmroute: a selector between Chronos-2 and STID that is learned on other cities", "",
         "Masked MAE, mean of the 12 steps, on the common test windows, mean ± the standard deviation (ddof = 1) over 3 seeds.  T* and sigma*",
         "come from LONG_INPUT.json.  Transferred: no fit at the city.  Q(b): the lowest of six blends with no learned network; the number 2",
         "or 3 is the number of sides.  Reach: at or below T* and below Q(b) by more than 2 sigma*.", "", "## The choice and the gate, on source cities only", "",
         "Each cell is the MAE of the selector at a held-out source city over that of the best simple blend there.", ""] + ch["table"] + [""]
    out, near, cells, gaps = {}, 0, 0, []
    for D in SCORED:
        f = json.loads((ROOT / "test" / f"{D}.json").read_text())
        s1 = fl.stage1(D)
        t, sig = s1["T_star"], s1["sigma_star"]
        L += [f"## {D}", "", f"T* = {t:.4f}, sigma* = {sig:.4f}.", "",
              "| Days | L(b) | Transferred | Against T* | Q(b) | Q(b) minus transferred, in sigma* | Seeds at or below T* | Reach | Stored selector | Transferred, 3 sources | Tuned at the city | No transfer | Mean weights |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        S = ["", "| Days | " + " | ".join(SIMPLE) + " |", "|---" * (len(SIMPLE) + 1) + "|"]
        reach = []
        for b, r in ((int(k), v) for k, v in f["budgets"].items()):
            x, q = r["rows"]["transferred"], {k: float(np.mean(r["rows"][k])) for k in SIMPLE}
            m, Q, best = float(np.mean(x)), min(q.values()), min(q, key=q.get)
            ok = bool(m <= t and Q - m > 2 * sig)
            if ok:
                reach.append(b)
            old, at = local.get((D, b)), r.get("fit at the city")
            if old:
                cells += 1
                near += bool(m <= 1.005 * np.mean(old))
            z = s1["budgets"][str(b)]["rows"][str(r["length"])]
            gaps += [abs(q["mean2"] - np.mean(z["mean"])), abs(q["fixed2"] - np.mean(z["weight"]))]
            arm = lambda k: f"{fl.cell(at[k]['test'])} ({at[k]['form']}, {at[k]['epoch']}, {at[k]['shift']:+.2f})" if at else ""      # noqa: E731
            L.append(f"| {b} | {r['length']} | {fl.cell(x)} | {100 * (m / t - 1):+.2f} % | {Q:.4f} ({best}) | {(Q - m) / sig:+.1f} | {sum(v <= t for v in x)} of 3 | {ok} | {fl.cell(old) if old else ''} | "
                     f"{fl.cell(r['rows']['three sources'])} | {arm('tuned')} | {arm('random')} | {', '.join(f'{w:.2f}' for w in np.mean(r['rows']['mean weights'], 0))} |")
            S.append(f"| {b} | " + " | ".join(fl.cell(r["rows"][k]) for k in SIMPLE) + " |")
        L += S + [""]
        out[D] = reach
    better = {D: min(v) for D, v in out.items() if v and (OLD_BEST[D] is None or min(v) < OLD_BEST[D])}
    line = "pass" if len(better) >= 2 and any(b <= HALF[D] for D, b in better.items()) else "between the lines" if better else "stop"
    L += [f"Budgets with a reach: {out}.  Smaller than in Section 12: {better}.", "", f"**Line: {line}.**", "",
          f"**Compute at the city: {near} of {cells} cells at most 0.5 % above the stored selector; {'holds' if near >= 6 else 'does not hold'}.**", "",
          f"Largest gap of the two-sided blends to LONG_INPUT.json: {max(gaps):.5f}.", ""]
    Path(args.out).write_text("\n".join(L))
    Path(args.out).with_suffix(".json").write_text(json.dumps({"line": line, "reach": out, "smaller": better, "cells near the stored selector": [near, cells], "gap": float(max(gaps))}, indent=1))
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basicts", default=None, help="default: $NAS_ROOT/BasicTS")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rows", "forward"):
        sub.add_parser(name).add_argument("--dataset", required=True, choices=CITIES)
    p = sub.add_parser("train"); p.add_argument("--seed", type=int, required=True); p.add_argument("--epochs", type=int, default=EPOCHS)
    for name in ("choose", "final", "city"):
        sub.add_parser(name)
    sub.add_parser("table").add_argument("--out", required=True)
    args = ap.parse_args(argv)
    basicts = Path(args.basicts or Path(os.environ["NAS_ROOT"]) / "BasicTS").resolve()
    return {"rows": cmd_rows, "forward": cmd_forward, "train": cmd_train, "choose": cmd_choose, "final": cmd_final, "city": cmd_city, "table": cmd_table}[args.cmd](args, basicts)


if __name__ == "__main__":
    raise SystemExit(main())
