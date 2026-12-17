"""fmshort: a new city with less than one week of data.  A foundation model reads the last b days of the city; the arms differ in
what stands in for the missing days: nothing (``own``), or rows of other cities with the same clock (``borrow``).

    python -m pilot.fmshort check                                              (a GPU; seconds, memory, the sizes of Chronos-3, source windows)
    python -m pilot.fmshort base                                               (the choice of the base model, on source windows only)
    python -m pilot.fmshort zero --model chronos-3-small                       (a GPU; no training, every budget, the test windows)
    python -m pilot.fmshort old                                                (a GPU; the fine-tuned Chronos-2 of fmtune, every budget)
    python -m pilot.fmshort fit --arm own --out pems04 metrla --lr 1e-5        (a GPU; a fit that chooses, scored at the two cities left out)
    python -m pilot.fmshort choose --arm own                                   (the choice and the gate, on source cities only)
    python -m pilot.fmshort final --arm own --target pems04 --seed 0           (a GPU; the borrow arm refuses to run unless its gate is met)
    python -m pilot.fmshort table --to results/fmshort/compare/SHORT_RECORD.md

Plan: Survey/experiments/fmshort-plan.md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np

from pilot import fmroute_long as fl
from pilot import fmtune as ft
from pilot.fmroute_cross import train_end

H, PATCH, DAY, WEEK = fl.H, ft.PATCH, ft.DAY, 7 * ft.DAY
SEEDS, TARGETS, CITIES, PAIRS = fl.SEEDS, ft.TARGETS, ft.CITIES, ft.PAIRS
ROOT = Path("results/fmshort/crosscity_out12")
BUDGETS, LONG, MORE = (1, 2, 3, 5, 7), 7, 14
MODELS, FITTED = ("chronos-2", "chronos-3-small", "chronos-3-base"), ("chronos-2", "chronos-3-small")
BASE_MARGIN, GATE, KEY_DAYS = 0.98, 0.99, (1, 3)
GROUP, GROUPS, NEW_LR = ft.GROUP, ft.GROUPS, ft.NEW_LR
RATES, STEPS, MARKS = (1e-6, 1e-5), 2000, (1000, 2000)
DONORS, MATCHED, FILLED = 5, 0.9, 0.8
UP, UP_STEPS = 4, 1024                                                    # the release of Chronos-3 repeats each step 4 times up to 1,024 steps
ARMS = ("own", "borrow")
DAYS_OF = {"own": BUDGETS, "borrow": BUDGETS[:-1]}                        # a week of own rows leaves nothing to borrow
FIRST_DAY = {"pems03": 5, "pems04": 0, "pems07": 0, "pems08": 4, "metrla": 3, "pemsbay": 6}        # Monday is 0; the loader starts the PEMS0x files at 0


# ------------------------------------------------------------------------------------------------------------- the clock
def clock_of(ds: str, basicts: Path) -> np.ndarray:
    """Row of the week of every record row; Monday 00:00 is 0."""
    f = np.asarray(fl.record(ds, basicts)[:, 0, 1:3], dtype=np.float64)
    slot, day = np.rint(f[:, 0] * DAY).astype(np.int64), np.rint(f[:, 1] * 7).astype(np.int64)
    return (day - day[0] + FIRST_DAY[ds]) % 7 * DAY + slot


class City:
    def __init__(self, ds: str, basicts: Path, device):
        import torch
        self.ds, self.x = ds, ft.values(ds, basicts, device)
        self.clock = clock_of(ds, basicts)
        self.end = train_end(ds, len(self.x))
        self.hours = torch.from_numpy(self.clock // 12).to(device)


# ---------------------------------------------------------------------------------------------------- the borrowed history
class Bank:
    """The sensor weeks of the other cities.  Only rows of their training parts are read."""

    def __init__(self, cities: list):
        self.cities = cities

    def starts(self, city: City, phase: int) -> np.ndarray:
        """First target rows with the clock of the query and LONG days of history before them."""
        r = np.flatnonzero(city.clock[:city.end - H + 1] == phase)
        r = r[r >= DAY * LONG]
        return r[city.clock[r - DAY * LONG] == phase]                      # a record that skips an hour breaks the clock

    def fill(self, own, phase: int, without: str = "", matched: bool = True):
        """own [G, 288 b], NaN where missing -> [G, 288 (LONG - b)]: the mean of the donors, on the scale of each sensor."""
        import torch
        T = own.shape[1]
        seg = torch.cat([c.x[r - DAY * LONG:r] for c in self.cities if c.ds != without for r in self.starts(c, phase)], 1).T     # [M, 4032]
        near, far = seg[:, -T:], seg[:, :-T]
        ok = (torch.isfinite(near).float().mean(1) > MATCHED) & (torch.isfinite(far).float().mean(1) > FILLED)
        near, far = near[ok], far[ok]
        zo, mo, so = standard(own)
        zn, mn, sn = standard(near)
        score = zo.nan_to_num(0.0) @ zn.nan_to_num(0.0).T / T
        top = score.abs().topk(DONORS, 1).indices if matched else torch.randint(len(near), (len(own), DONORS), device=own.device)   # [G, K]
        z = (far[top] - mn[top]) / sn[top] * score.gather(1, top).sign()[..., None]
        return (z.nanmean(1) * so + mo).clamp_min(0.0)


def standard(a):
    import torch
    m = a.nanmean(1, keepdim=True).nan_to_num(0.0)
    s = (a - m).square().nanmean(1, keepdim=True).sqrt().nan_to_num(0.0) + 1e-3
    return (a - m) / s, m, s


# ----------------------------------------------------------------------------------------------------------------- model
def build(name: str, stock: bool, device):
    import torch
    from torch import nn
    from chronos import BaseChronosPipeline

    class Short(nn.Module):
        """Two inputs more than the release, added to the patch vectors and zero at the start: the hour of the week, and a mark
        on the patches that hold borrowed rows."""

        def __init__(self):
            super().__init__()
            self.base = BaseChronosPipeline.from_pretrained(f"amazon/{name}", device_map=device, dtype=torch.float32).model
            self.median = list(self.base.chronos_config.quantiles).index(0.5)
            d, self.extra, self.stock, self.third = self.base.config.d_model, [], stock, name.startswith("chronos-3")
            if not stock:
                self.hour, self.mark = nn.Embedding(168, d), nn.Parameter(torch.zeros(d))
                nn.init.zeros_(self.hour.weight)
                self.base.input_patch_embedding.register_forward_hook(lambda m, i, o: o + self.extra.pop(0).to(o.dtype) if self.extra else o)

        def forward(self, x, groups, hours=None, ahead=None, borrowed: int = 0, y=None):
            """(loss, median [R, 12]).  x [R, C] raw, NaN where missing; hours [C] and ahead [12] are hours of the week; borrowed counts
            steps from the left."""
            u = UP if self.third and x.shape[1] <= UP_STEPS else 1
            if hours is not None:
                at = torch.arange(PATCH // 2, x.shape[1] * u, PATCH, device=x.device) // u
                past = self.hour(hours[at])
                if borrowed:
                    past = past + self.mark * (at < borrowed)[:, None]
                self.extra = [past[None], self.hour(ahead.repeat_interleave(u)[PATCH // 2::PATCH])[None]]
            out = self.base(context=x.repeat_interleave(u, 1), group_ids=groups, num_output_patches=-(-H * u // PATCH),
                            future_target=None if y is None else y.repeat_interleave(u, 1))
            return out.loss, out.quantile_preds[:, self.median, :H * u].unflatten(-1, (H, u)).mean(-1)

        def point(self, x, groups, *more):
            """The median as the release gives it; Chronos-3 also takes the mean with the negated forecast of the negated series."""
            q = self(x, groups, *more)[1].float()
            return ((q - self(-x, groups, *more)[1].float()) / 2).clamp_min(0) if self.third else q
    return Short().to(device)


def context(arm: str, city: City, bank: Bank | None, r: int, b: int, sensors, without: str = ""):
    """(x [G, C], hours of the past rows, hours of the target rows, borrowed rows)."""
    import torch
    own = ft.context_of(city.x, r, sensors, DAY * b)
    if arm == "own" or b >= LONG:
        hours, borrowed, x = weekly(city, r, DAY * b), 0, own
    else:
        x = torch.cat([bank.fill(own, int(city.clock[r]), without, arm != "random"), own], 1)
        hours, borrowed = weekly(city, r, DAY * LONG), DAY * (LONG - b)
    return x, hours, city.hours[r:r + H], borrowed


def weekly(city: City, r: int, steps: int):
    import torch
    return torch.from_numpy((int(city.clock[r]) + np.arange(-steps, 0)) % WEEK // 12).to(city.x.device)


def forecast(model, arm: str, city: City, bank: Bank | None, rows, b: int) -> np.ndarray:
    """[W, 12, N]: every sensor of the city in one group, the median."""
    import torch
    sensors = torch.arange(city.x.shape[1], device=city.x.device)
    groups, out = torch.zeros_like(sensors), np.empty((len(rows), H, len(sensors)), dtype=np.float32)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=city.x.is_cuda):
        for i, r in enumerate(rows):
            x, hours, ahead, borrowed = context(arm, city, bank, int(r), b, sensors)
            out[i] = (model.point(x, groups) if model.stock else model.point(x, groups, hours, ahead, borrowed)).float().T.cpu().numpy()
    return out


def fit(name: str, arm: str, sources: tuple, lr: float, seed: int, stop: int, basicts: Path, device, marks=(), steps: int = STEPS):
    """Yields (step, model, bank) at each mark.  Each group is one source city in the place of the new city; its donors are the others."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, cities = build(name, False, device), {ds: City(ds, basicts, device) for ds in sources}
    bank = Bank(list(cities.values()))
    new = [p for k, p in model.named_parameters() if not k.startswith("base.")]
    opt = torch.optim.AdamW([{"params": list(model.base.parameters()), "lr": lr}, {"params": new, "lr": NEW_LR}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1 - k / steps)
    groups = torch.zeros(GROUP, dtype=torch.long, device=device)
    t0, total = time.time(), 0.0
    for step in range(1, stop + 1):
        model.train()
        for _ in range(GROUPS):
            ds, b = sources[rng.integers(len(sources))], int(rng.choice(BUDGETS))
            c = cities[ds]
            sensors = torch.from_numpy(rng.permutation(c.x.shape[1])[:GROUP]).to(device)
            r = int(rng.integers(DAY * b, c.end - H + 1))
            x, hours, ahead, borrowed = context(arm, c, bank, r, b, sensors, without=ds)
            sign = int(rng.choice((-1, 1))) if model.third else 1
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(sign * x, groups, hours, ahead, borrowed, sign * c.x[r:r + H][:, sensors].T)[0] / GROUPS
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            print(f"{arm} step {step} loss {total / 100:.4f} {(time.time() - t0) / step:.3f} s per step", flush=True)
            total = 0.0
        if step in marks or step == stop:
            yield step, model, bank


# -------------------------------------------------------------------------------------------------------------- commands
def cmd_check(args, basicts: Path, device) -> int:
    """No training: every model and budget on 42 windows of the last week of each training part; then the seconds and the memory of a step."""
    import torch
    path = ROOT / "check.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name in MODELS:
        if name in res:
            continue
        model, out = build(name, True, device), {}
        for ds in CITIES:
            c = City(ds, basicts, device)
            rows = ft.choice_rows(ds, len(c.x))[::4]
            y, out[ds] = fl.targets_of(fl.record(ds, basicts), rows), {}
            for b in BUDGETS + (MORE,):
                t0 = time.time()
                try:
                    out[ds][b] = {"mae": ft.mae(forecast(model, "own", c, None, rows, b), y), "seconds per window": (time.time() - t0) / len(rows)}
                except torch.cuda.OutOfMemoryError:
                    out[ds][b] = None
                    torch.cuda.empty_cache()
            print(name, ds, json.dumps(out[ds]), flush=True)
        del model
        step = {}
        for arm in ARMS if name in FITTED else ():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                for k, _, _ in fit(name, arm, ("pems03", "pems07", "pems08"), 1e-5, 0, 60, basicts, device, marks=(20,)):
                    t0 = time.time() if k == 20 else t0
                step[arm] = {"seconds per step": (time.time() - t0) / 40, "peak GB": torch.cuda.max_memory_allocated() / 1e9}
            except torch.cuda.OutOfMemoryError:
                step[arm] = None
            print(name, arm, json.dumps(step[arm]), flush=True)
        res[name] = {"mae": out, "step": step}
        path.write_text(json.dumps(res, indent=1))
    return 0


def cmd_base(args, basicts: Path, device) -> int:
    """The smallest model is kept unless the next one is better by more than 2 percent at the budgets of the lines."""
    res, best, ratio = json.loads((ROOT / "check.json").read_text()), MODELS[0], {}
    for name in FITTED[1:]:
        cells = [res[name]["mae"][ds][str(b)]["mae"] / res[best]["mae"][ds][str(b)]["mae"] for ds in CITIES for b in KEY_DAYS]
        ratio[f"{name} / {best}"] = float(np.mean(cells))
        if np.mean(cells) < BASE_MARGIN and all(res[name]["step"][a] for a in ARMS):
            best = name
    (ROOT / "base.json").write_text(json.dumps({"base": best, "ratio": ratio}))
    print("base", best, ratio)
    return 0


def base() -> str:
    return json.loads((ROOT / "base.json").read_text())["base"]


def cmd_zero(args, basicts: Path, device) -> int:
    """No training.  The base model runs also on the windows of the choice and with the borrowed history."""
    import torch
    name = args.model
    model = build(name, True, device)
    for part, ds in itertools.product(("choice", "test") if name == base() else ("test",), TARGETS):
        c = City(ds, basicts, device)
        bank = Bank([City(x, basicts, device) for x in CITIES if x != ds])
        rows, at = (ft.choice_rows(ds, len(c.x)), slice(None)) if part == "choice" else ft.test_rows(ds, len(c.x))
        for arm, b in itertools.product(ARMS if name == base() else ("own",), BUDGETS + ((MORE,) if part == "test" else ())):
            path, t0 = ROOT / "zero" / f"{part}_{name}_{arm}_{ds}_days{b}.npy", time.time()
            if path.exists() or b not in DAYS_OF[arm] + ((MORE,) if arm == "own" else ()):
                continue
            ft.save(path, forecast(model, arm, c, bank, rows[at], b))
            print(part, name, arm, ds, b, f"{time.time() - t0:.0f} s", flush=True)
        del c, bank
        torch.cuda.empty_cache()
    return 0


def cmd_old(args, basicts: Path, device) -> int:
    """The fine-tuned Chronos-2 of fmtune (contexts of 7 and 14 days) with the shorter budgets, no new fit."""
    import torch
    model = ft.build("plain", device)
    for ds, seed in itertools.product(TARGETS, SEEDS):
        model.load_state_dict(torch.load(ft.ROOT / "final" / f"plain_{ds}_s{seed}.pt", map_location=device))
        x = ft.values(ds, basicts, device)
        rows, at = ft.test_rows(ds, len(x))
        for b in BUDGETS:
            path = ROOT / "old" / f"{ds}_days{b}_s{seed}.npy"
            if not path.exists():
                ft.save(path, ft.forecast(model, x, rows[at], b, amp=True))
        print("old", ds, seed, flush=True)
    return 0


def choice_dir(arm: str, out: tuple, lr: float) -> Path:
    return ROOT / "choice" / f"{arm}_{'_'.join(out)}_lr{lr:g}"


def cmd_fit(args, basicts: Path, device) -> int:
    out = tuple(args.out)
    assert out in PAIRS
    lr = args.lr or json.loads((ROOT / "choice_own.json").read_text())["rate of the borrow arm"]
    d, sources, t0 = choice_dir(args.arm, out, lr), tuple(c for c in CITIES if c not in out), time.time()
    if (d / "done.json").exists():
        return 0
    for step, model, bank in fit(base(), args.arm, sources, lr, 0, STEPS, basicts, device, MARKS):
        for ds in out:
            c = City(ds, basicts, device)
            for b in DAYS_OF[args.arm]:
                ft.save(d / f"{ds}_days{b}_step{step}.npy", forecast(model, args.arm, c, bank, ft.choice_rows(ds, len(c.x)), b))
        print(f"scored step {step} {time.time() - t0:.0f} s", flush=True)
    (d / "done.json").write_text(json.dumps({"base": base(), "sources": sources, "seconds": time.time() - t0}))
    return 0


def cmd_choose(args, basicts: Path, device) -> int:
    """Ratios at the two cities that a fit leaves out; the target of a choice is one of them and only the other one is read.
    own is divided by the base model with no training, borrow by own at its chosen setting; the mean is over the budgets of the lines."""
    arm, cells, info = args.arm, {}, {}
    own = json.loads((ROOT / "choice_own.json").read_text()) if arm == "borrow" else None
    for out, lr, step in itertools.product(PAIRS, (own["rate of the borrow arm"],) if own else RATES, MARKS):
        for C in out:
            D = next(x for x in out if x != C)
            data = fl.record(C, basicts)
            y, d = fl.targets_of(data, ft.choice_rows(C, len(data))), choice_dir(arm, out, lr)
            p = own["targets"][D] if own else None
            bar = {b: ft.mae(np.load(choice_dir("own", out, p["lr"]) / f"{C}_days{b}_step{p['step']}.npy" if own else ROOT / "zero" / f"choice_{base()}_own_{C}_days{b}.npy"), y) for b in DAYS_OF[arm]}
            val = {b: ft.mae(np.load(d / f"{C}_days{b}_step{step}.npy"), y) for b in DAYS_OF[arm]}
            ratio = {b: val[b] / bar[b] for b in bar}
            cells.setdefault(D, {}).setdefault((lr, step), []).append(float(np.mean([ratio[b] for b in KEY_DAYS])))
            info.setdefault(D, []).append({"held out": C, "lr": lr, "step": step, "mae": val, "bar": bar, "ratio": ratio})
    res = {}
    for D, grid in cells.items():
        assert all(len(v) == 2 for v in grid.values())
        (lr, step), v = min(grid.items(), key=lambda kv: np.mean(kv[1]))
        res[D] = {"lr": lr, "step": step, "ratio": float(np.mean(v)), "held out": v, "met": bool(np.mean(v) <= GATE)}
        print(arm, D, res[D])
    met = sum(r["met"] for r in res.values())
    out = {"base": base(), "targets": res, "gate": bool(met >= 3), "met": met, "grid": info}
    if arm == "own":
        pooled = {k: float(np.mean([np.mean(cells[D][k]) for D in cells])) for k in cells[TARGETS[0]]}
        out["pooled"], out["rate of the borrow arm"] = {f"{k[0]:g},{k[1]}": v for k, v in pooled.items()}, min(pooled, key=pooled.get)[0]
    (ROOT / f"choice_{arm}.json").write_text(json.dumps(out, indent=1))
    print(f"gate {arm}: {met} of {len(res)} targets", out["gate"])
    return 0


def cmd_final(args, basicts: Path, device) -> int:
    import torch
    arm, D, seed = args.arm, args.target, args.seed
    choice = json.loads((ROOT / f"choice_{arm}.json").read_text())
    if not choice["gate"]:
        print(f"refusing: the gate of the {arm} arm is not met")
        return 1
    done = ROOT / "test" / f"{arm}_{D}_s{seed}.json"
    if done.exists():
        return 0
    s, sources, t0 = choice["targets"][D], tuple(x for x in CITIES if x != D), time.time()
    for _, model, bank in fit(base(), arm, sources, s["lr"], seed, s["step"], basicts, device):
        pass
    seconds = time.time() - t0
    (ROOT / "final").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ROOT / "final" / f"{arm}_{D}_s{seed}.pt")
    c, t0 = City(D, basicts, device), time.time()
    rows, at = ft.test_rows(D, len(c.x))
    for how, days in ((arm, DAYS_OF[arm]), ("random", KEY_DAYS if arm == "borrow" else ())):
        for b in days:
            ft.save(ROOT / "test" / f"{how}_{D}_days{b}_s{seed}.npy", forecast(model, how, c, bank, rows[at], b))
    done.write_text(json.dumps({"base": base(), "lr": s["lr"], "step": s["step"], "sources": sources, "fit seconds": seconds, "test seconds": time.time() - t0, "windows": len(at)}))
    print(f"final {arm} {D} seed {seed} fit {seconds:.0f} s", flush=True)
    return 0


def cmd_table(args, basicts: Path, device) -> int:
    has_borrow = (ROOT / "choice_borrow.json").exists() and json.loads((ROOT / "choice_borrow.json").read_text())["gate"]
    name, res = base(), {}
    L = ["# fmshort: a new city with less than one week of data", "",
         "Masked MAE, mean of the 12 steps, on every 6th common test window (METR-LA: every 12th), mean ± the standard deviation (ddof = 1) over 3 seeds.",
         "T*: STID on the full training part.  Every other column reads the last b days of the city and is not trained there.  Z2 and Z3: Chronos-2 and",
         f"chronos-3-small, no training.  F: Chronos-2 fine-tuned on other cities with contexts of 7 and 14 days (fmtune).  Own: the base model ({name})",
         "fine-tuned on other cities with short contexts and the clock.  Borrow: own with the missing days from matched sensors of other cities.",
         "Random: the model of borrow with random donors.  Z borrow: the base model with the borrowed days, no training.", ""]
    for D in TARGETS:
        data = fl.record(D, basicts)
        rows, at = ft.test_rows(D, len(data))
        y = fl.targets_of(data, rows)[at]
        star = next(c for c in json.loads(fl.TABLE.read_text())["cities"] if c["dataset"] == D)
        T = [ft.mae(np.load(fl.root(D) / "stid" / f"test_in{star['L_star']}_full_seed{s}.npy", mmap_mode="r")[at], y) for s in SEEDS]
        t = float(np.mean(T))

        def read(paths, step=slice(None)):
            return [ft.mae(np.load(p)[:, step], y[:, step]) for p in paths] if all(p.exists() for p in paths) else None

        files = {}
        for b in BUDGETS + (MORE,):
            files[b] = {
                "Z2": [ROOT / "zero" / f"test_chronos-2_own_{D}_days{b}.npy"],
                "Z3": [ROOT / "zero" / f"test_chronos-3-small_own_{D}_days{b}.npy"],
                "F": [ROOT / "old" / f"{D}_days{b}_s{s}.npy" if b <= 7 else ft.ROOT / "test" / f"plain_{D}_context{b}_s{s}.npy" for s in SEEDS],
                **{a: [ROOT / "test" / f"{a}_{D}_days{b}_s{s}.npy" for s in SEEDS] for a in ("own", "borrow", "random")},
                "Z borrow": [ROOT / "zero" / f"test_{name}_borrow_{D}_days{b}.npy"]}
        cells = {b: {a: read(p) for a, p in f.items()} for b, f in files.items()}
        steps = {a: [float(np.mean(read(p, k))) for k in (1, 11)] for a, p in files[3].items() if cells[3][a]}
        first = {a: next((b for b, c in cells.items() if c[a] and np.mean(c[a]) <= t), None) for a in ("Z2", "Z3", "F", "own", "borrow")}
        res[D] = {"T": T, "cells": cells, "first day": first, "3 days, 10 and 60 minutes": steps}
        L += [f"## {D}", "", f"T* = {t:.4f} ± {np.std(T, ddof=1):.4f}.", "", "| Days | " + " | ".join(cells[1]) + " |", "|---" * (len(cells[1]) + 1) + "|"]
        for b, c in cells.items():
            L.append(f"| {b} | " + " | ".join("" if not v else (ft.cell(v) if len(v) > 1 else f"{v[0]:.4f}") + f" ({100 * (np.mean(v) / t - 1):+.2f} %)" for v in c.values()) + " |")
        L += ["", "First budget at or below T*: " + ", ".join(f"{a} {d or 'none'}" for a, d in first.items()) + ".",
              "At 3 days, 10 and 60 minutes ahead: " + ", ".join(f"{a} {v[0]:.2f} and {v[1]:.2f}" for a, v in steps.items()) + ".", ""]

    def below(D, arm, others, b, margin=0.0):
        c = res[D]["cells"][b]
        k = min(np.mean(c[o]) for o in others if c[o])
        return bool(c[arm]) and k - np.mean(c[arm]) > max(2 * np.std(c[arm], ddof=1), margin * k)

    known = ("Z2", "Z3", "F", "own")
    N = [D for D, v in res.items() if v["cells"][MORE]["Z3"] and np.mean(v["cells"][MORE]["F"]) - v["cells"][MORE]["Z3"][0] > 2 * np.std(v["cells"][MORE]["F"], ddof=1)]
    A = [D for D in TARGETS if below(D, "own", known[:3], 3)]
    days = {D: (min((res[D]["first day"][a] or 999) for a in ("own", "borrow")), min((res[D]["first day"][a] or 999) for a in known[:3])) for D in TARGETS}
    B = [D for D, (new, old) in days.items() if new <= 5 and new < old]
    C = {b: [D for D in TARGETS if below(D, "borrow", known, b, 0.01)] for b in KEY_DAYS}
    L += ["## Lines", "", f"- Line N (Z3 below F at 14 days by two standard deviations of F): {len(N)} of 4 cities {N}; needs 3.",
          f"- Line A (own below Z2, Z3 and F at 3 days by two standard deviations): {len(A)} of 4 cities {A}; needs 3.",
          f"- Line B (own or borrow reaches T* with 5 days or less, and with fewer days than Z2, Z3 and F): {len(B)} of 4 cities {B}; needs 2.",
          "- Line C (borrow below Z2, Z3, F and own by 1 percent and by two standard deviations): "
          + (", ".join(f"{b} day(s) {len(v)} of 4 cities {v}" for b, v in C.items()) + "; needs 3 at each." if has_borrow else "not run, its gate is not met.")]
    to = Path(args.to)
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text("\n".join(L) + "\n")
    to.with_suffix(".json").write_text(json.dumps({"N": N, "A": A, "B": B, "C": C if has_borrow else None, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "base", "zero", "old", "fit", "choose", "final", "table"])
    p.add_argument("--model", choices=FITTED, default=MODELS[0])
    p.add_argument("--arm", choices=ARMS, default="own")
    p.add_argument("--out", nargs=2, default=[])
    p.add_argument("--target", choices=TARGETS)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--to", default="results/fmshort/compare/SHORT_RECORD.md")
    args = p.parse_args()
    basicts = Path(os.environ.get("NAS_ROOT", "..")) / "BasicTS"
    ROOT.mkdir(parents=True, exist_ok=True)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return globals()[f"cmd_{args.cmd}"](args, basicts, device)


if __name__ == "__main__":
    raise SystemExit(main())
