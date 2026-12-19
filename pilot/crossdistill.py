"""crossdistill: one small model for many cities, with no embedding of a sensor and no training at the new city.  It reads the last
3 hours and the same hours of the day of the last 14 days.  The label arms learn from the records of the other cities; the distilled
arms also learn from the forecasts of zero-shot Chronos-3 there.

    python -m pilot.crossdistill check                          (a GPU; the windows against the stored error of Chronos-2, seconds, memory)
    python -m pilot.crossdistill bars                           (a GPU; zero-shot models on the test windows, seconds of one online forecast)
    python -m pilot.crossdistill choice --family label          (a GPU; fits that leave two cities out, then the choice for each target)
    python -m pilot.crossdistill final --family label           (a GPU; 5 seeds for each target; the label family also writes line H)
    python -m pilot.crossdistill teacher                        (a GPU; Chronos-3 on the source windows; refuses when line H stops)
    python -m pilot.crossdistill table --to results/crossdistill/compare/CROSS_DISTILL.md

Plan: Survey/experiments/crossdistill-plan.md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pilot import fmroute_long as fl
from pilot import fmshort as fs
from pilot import fmtune as ft

H, DAY, WEEK = fl.H, 288, 2016
DAYS, RECENT, SIDE = 14, 36, 12
FIRST = DAY * DAYS + SIDE
TARGETS, CITIES, PAIRS = ft.TARGETS, ft.CITIES, ft.PAIRS
BASE = Path("results/crossdistill/crosscity_out12")                        # the teacher, the checks and the zero-shot bars
ROOT = Path("results/crossdistill/crosscity_validscale_out12")
TEACHER, SMALLEST, OLD = "chronos-3-small", "chronos-3-tiny", "chronos-2"
STRIDE = {"pems03": 6, "pems04": 6, "pems08": 6, "pems07": 12, "metrla": 12, "pemsbay": 12}
FAMILY = {"label": ("label", "label_same"), "distill": ("mix", "soft")}
SOFT_SHARE = {"label": 0.0, "label_same": 0.0, "mix": 0.5, "soft": 1.0}
STEPS, SEEDS = (10000, 40000), (0, 1, 2, 3, 4)
WINDOWS, SENSORS, WIDTH, BLOCKS = 16, 256, 512, 3
GAP_ROW, GAP = 20184, 12                                                  # PEMS-BAY has no rows for the hour that the clock skips
# STID on the full training part and zero-shot Chronos-2 with 14 days, on the same test windows: results/fmtune/compare/CROSS_CITY.md
STID_FULL = {"pems04": (17.9889, 0.0264), "pems08": (13.4947, 0.0027), "metrla": (3.1293, 0.0018), "pemsbay": (1.5281, 0.0027)}
OLD_STORED = {"pems04": 18.0003, "pems08": 13.4234, "metrla": 3.1752}
H_MARGIN, H_CITIES, M_MARGIN, NEED = 0.03, 3, 0.01, 3
YEAR = 365 * DAY
LIVE = 0.1                                                                # a context with fewer valid values has no usable scale: no loss there


def data_root() -> Path:
    return Path(os.environ["NAS_DATA_ROOT"]) / "PEMS"


def pick_device():
    name = os.environ.get("CROSSDISTILL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ------------------------------------------------------------------------------------------------------------------ data
class City:
    def __init__(self, ds: str, device):
        x = np.load(data_root() / f"{fl.CITY[ds]['name']}.npz")["data"][..., 0].astype(np.float32)
        n = len(x)
        train = n - int(n * 0.2) - int(n * fl.CITY[ds]["val"])
        test = fl.part_targets(ds, n, "test")[-fl.common_count(n):]
        choice = np.arange(train - H, 0, -12)[:168][::-1].copy()
        if ds == "pemsbay":
            x = np.concatenate([x[:GAP_ROW], np.zeros((GAP, x.shape[1]), np.float32), x[GAP_ROW:]])
            train, test, choice = train + GAP, test + GAP, choice + GAP
        self.ds, self.n, self.N, self.device = ds, len(x), x.shape[1], device
        self.test, self.choice = test[::ft.TEST_STRIDE.get(ds, 6)], choice
        self.last = train - 7 * DAY - H                                   # the last week of the training part is for the choice
        self.day0 = fs.FIRST_DAY[ds]
        self.x = torch.from_numpy(x).to(device)
        self.ok = (self.x != 0).float()
        ok, v = (x != 0), x.astype(np.float64)
        total = [np.concatenate([np.zeros((1, self.N)), np.cumsum(a, 0)]) for a in (ok, v, v * v)]
        r = np.arange(len(x) + 1)
        k, s1, s2 = (t[r] - t[np.maximum(r - DAY * DAYS, 0)] for t in total)
        self.live = torch.from_numpy((k >= LIVE * DAY * DAYS).astype(np.float32)).to(device)
        k = np.maximum(k, 1)
        mean = s1 / k
        sd = np.sqrt(np.maximum(s2 / k - mean ** 2, 0)) + 0.01 * np.abs(mean) + 1e-3
        self.mean, self.sd = (torch.from_numpy(a.astype(np.float32)).to(device) for a in (mean, sd))

    def rows(self, arm: str) -> np.ndarray:
        return np.arange(FIRST, self.last + 1, 1 if arm == "label" else STRIDE[self.ds])

    def truth(self, rows: np.ndarray) -> np.ndarray:
        return self.x[torch.from_numpy(rows[:, None] + np.arange(H)).to(self.device)].cpu().numpy().astype(np.float64)

    def clock(self, r: np.ndarray):
        return clock_features(r, self.day0, self.device)

    def features(self, r: np.ndarray, j):
        """(inputs [B, F], mean and scale [B, 1]) of the sensors j before the first target rows r; no row from r on is read."""
        at, J = torch.from_numpy(r).to(self.device)[:, None], j[:, None]
        m, s = self.mean[at, J], self.sd[at, J]
        back = at + offsets(self.device)[None]
        return assemble(self.x[back, J], self.ok[back, J], m, s, self.clock(r)), m, s


def offsets(device):
    lags = torch.cat([torch.arange(-SIDE, SIDE, device=device) - DAY * d for d in range(1, DAYS + 1)])
    return torch.cat([torch.arange(-RECENT, 0, device=device), lags])


def clock_features(r: np.ndarray, day0: int, device):
    t = (r + day0 * DAY) % WEEK
    a = 2 * np.pi * (t % DAY) / DAY
    return torch.from_numpy(np.concatenate([np.sin(a)[:, None], np.cos(a)[:, None], np.eye(7)[t // DAY]], 1).astype(np.float32)).to(device)


def assemble(v, ok, m, s, clock):
    z = ((v - m) / s * ok).clamp(-6, 6)
    return torch.cat([z, ok[:, RECENT - SIDE:RECENT], ok[:, RECENT:].view(len(v), DAYS, -1).mean(2), clock], 1)


WIDTH_IN = RECENT + 2 * SIDE * DAYS + SIDE + DAYS + 9


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.skip, self.last = nn.Linear(WIDTH_IN, WIDTH), nn.Linear(WIDTH_IN, H), nn.Linear(WIDTH, H)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Dropout(0.1),
                                                  nn.Linear(2 * WIDTH, WIDTH)) for _ in range(BLOCKS))

    def forward(self, f):
        z = self.first(f)
        for b in self.blocks:
            z = z + b(z)
        return self.last(z) + self.skip(f)


# ------------------------------------------------------------------------------------------------------------ the student
def soft_path(ds: str) -> Path:
    return BASE / "teacher" / f"{ds}.npy"


def fit(arm: str, sources: tuple, steps: int, seed: int, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cities = [City(ds, device) for ds in sources]
    rows, share = [c.rows(arm) for c in cities], SOFT_SHARE[arm]
    soft = [torch.from_numpy(np.load(soft_path(c.ds))).to(device) for c in cities] if share else None
    if share:
        assert all(len(a) == len(b) for a, b in zip(soft, rows))
    model = Student().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ahead, t0 = torch.arange(H, device=device)[None], time.time()
    for step in range(1, steps + 1):
        k = int(rng.integers(len(cities)))
        c, w = cities[k], rng.integers(0, len(rows[k]), WINDOWS).repeat(SENSORS)
        j = torch.from_numpy(rng.integers(0, c.N, len(w))).to(device)
        r = rows[k][w]
        f, m, s = c.features(r, j)
        at = torch.from_numpy(r).to(device)[:, None] + ahead
        live = c.live[at[:, :1], j[:, None]]
        p, y, ok = model(f), (c.x[at, j[:, None]] - m) / s, c.ok[at, j[:, None]] * live
        loss = (1 - share) * ((p - y).abs() * ok).sum() / ok.sum().clamp_min(1)
        if share:
            loss = loss + share * ((p - (soft[k][torch.from_numpy(w).to(device), :, j] - m) / s).abs() * live).sum() / (live.sum().clamp_min(1) * H)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 5000 == 0:
            print(f"{arm} step {step} loss {loss.item():.4f} {time.time() - t0:.0f} s", flush=True)
    return model.eval(), time.time() - t0


@torch.no_grad()
def forecast(model, c: City, rows: np.ndarray) -> np.ndarray:
    j, out = torch.arange(c.N, device=c.device), np.empty((len(rows), H, c.N), dtype=np.float32)
    for i, r in enumerate(rows):
        f, m, s = c.features(np.full(c.N, r), j)
        out[i] = (model(f) * s + m).clamp_min(0).T.cpu().numpy()
    return out


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    e, ok = np.abs(p.astype(np.float64) - y), y != 0
    return {"mae": float(e[ok].mean()), "rmse": float(np.sqrt((e[ok] ** 2).mean())), "step": [float(e[:, k][ok[:, k]].mean()) for k in range(H)],
            "window": [float(a[b].mean()) if b.any() else None for a, b in zip(e, ok)]}


def slot_mean(c: City, rows: np.ndarray) -> float:
    """The mean of the same slot of the last 14 days: the unit of the ratios of the choice."""
    at = torch.from_numpy(rows[:, None, None] + np.arange(H)[None, :, None] - DAY * np.arange(1, DAYS + 1)).to(c.device)
    v, ok = c.x[at], c.ok[at]
    return scores(((v * ok).sum(2) / ok.sum(2).clamp_min(1)).cpu().numpy(), c.truth(rows))["mae"]


def put(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


# -------------------------------------------------------------------------------------------------------- the large models
class Frozen:
    def __init__(self, name: str, device):
        self.model, self.parts = fs.build(name, True, device).eval(), 1

    @torch.no_grad()
    def one(self, x):
        """x [N, C], NaN where missing -> the median [N, 12]; every sensor in one group, or in random parts when the card is too small."""
        while True:
            try:
                out = torch.empty(len(x), H, device=x.device)
                for part in torch.randperm(len(x), device=x.device).chunk(self.parts):
                    with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
                        out[part] = self.model.point(x[part], torch.zeros(len(part), dtype=torch.long, device=x.device)).float()
                return out
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.parts *= 2
                print("parts", self.parts, flush=True)

    def forecast(self, c: City, rows: np.ndarray) -> np.ndarray:
        self.parts = 1
        raw = torch.where(c.ok > 0, c.x, torch.nan)
        return np.stack([self.one(raw[r - DAY * DAYS:r].T).T.cpu().numpy() for r in rows])


# -------------------------------------------------------------------------------------------------------------- commands
def cmd_check(args, device) -> int:
    out, frozen = {}, Frozen(OLD, device)
    for ds in OLD_STORED:
        c = City(ds, device)
        t0, rows = time.time(), c.test
        mae = scores(frozen.forecast(c, rows), c.truth(rows))["mae"]
        out[ds] = {"windows": len(rows), "mae": mae, "stored": OLD_STORED[ds], "gap": mae / OLD_STORED[ds] - 1, "seconds": time.time() - t0, "parts": frozen.parts}
        print(json.dumps({ds: out[ds]}), flush=True)
    del frozen
    frozen = Frozen(TEACHER, device)
    for ds in CITIES:
        if device.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        c = City(ds, device)
        rows = c.rows("soft")[:10]
        frozen.forecast(c, rows[:2])
        t0 = time.time()
        p = frozen.forecast(c, rows)
        one = (time.time() - t0) / len(rows)
        out[f"teacher {ds}"] = {"seconds per window": one, "windows": len(c.rows("soft")), "hours": one * len(c.rows("soft")) / 3600, "parts": frozen.parts,
                                "mae": scores(p, c.truth(rows))["mae"], "peak GB": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None}
        print(json.dumps({f"teacher {ds}": out[f"teacher {ds}"]}), flush=True)
    del frozen
    model, seconds = fit("label", ("pems03", "pems07", "pems08"), 2000, 0, device)
    c = City("pems04", device)
    changed = City("pems04", device)
    r = int(c.choice[0])
    changed.x[r:] = 1.0
    same = np.abs(forecast(model, c, c.choice[:1]) - forecast(model, changed, c.choice[:1])).max()
    out["student"] = {"seconds per step": seconds / 2000, "change of a forecast when the rows after it change": float(same), "weights": sum(p.numel() for p in model.parameters())}
    print(json.dumps(out["student"]), flush=True)
    put(BASE / "check.json", out)
    return 0


def cmd_teacher(args, device) -> int:
    line = json.loads((BASE / "line_h.json").read_text())
    if line["stop"]:
        print("refusing: line H stops the plan")
        return 1
    frozen = Frozen(TEACHER, device)
    for ds in CITIES:
        if soft_path(ds).exists():
            continue
        c, t0 = City(ds, device), time.time()
        p = frozen.forecast(c, c.rows("soft"))
        ft.save(soft_path(ds), p)
        put(BASE / "teacher" / f"{ds}.json", {"windows": len(p), "seconds": time.time() - t0, "parts": frozen.parts, "mae": scores(p, c.truth(c.rows("soft")))["mae"]})
        print("teacher", ds, len(p), f"{time.time() - t0:.0f} s", flush=True)
    return 0


def choice_path(arm: str, out: tuple, steps: int) -> Path:
    return ROOT / "choice" / f"{arm}_{'_'.join(out)}_steps{steps}.json"


def cmd_choice(args, device) -> int:
    """The target of a choice is never scored: each of its two fits left out a second city, and only that city is read."""
    for out, arm, steps in itertools.product(PAIRS, FAMILY[args.family], STEPS):
        path = choice_path(arm, out, steps)
        if path.exists():
            continue
        model, seconds = fit(arm, tuple(c for c in CITIES if c not in out), steps, 0, device)
        res = {"seconds": seconds}
        for ds in out:
            c = City(ds, device)
            res[ds] = scores(forecast(model, c, c.choice), c.truth(c.choice))["mae"] / slot_mean(c, c.choice)
        put(path, res)
        print("choice", arm, out, steps, {d: round(res[d], 4) for d in out}, f"{seconds:.0f} s", flush=True)
    chosen = {}
    for D in TARGETS:
        grid = {(arm, steps): [json.loads(choice_path(arm, out, steps).read_text())[next(c for c in out if c != D)] for out in PAIRS if D in out]
                for arm, steps in itertools.product(FAMILY[args.family], STEPS)}
        (arm, steps), v = min(grid.items(), key=lambda kv: np.mean(kv[1]))
        chosen[D] = {"arm": arm, "steps": steps, "ratio": float(np.mean(v)), "grid": {f"{a} {s}": float(np.mean(u)) for (a, s), u in grid.items()}}
        print("chosen", D, chosen[D], flush=True)
    put(ROOT / f"choice_{args.family}.json", chosen)
    return 0


def final_path(family: str, ds: str, seed: int) -> Path:
    return ROOT / "test" / f"{family}_{ds}_s{seed}.json"


def cmd_final(args, device) -> int:
    chosen = json.loads((ROOT / f"choice_{args.family}.json").read_text())
    for D, seed in itertools.product(TARGETS, SEEDS):
        path, s = final_path(args.family, D, seed), chosen[D]
        if path.exists():
            continue
        model, seconds = fit(s["arm"], tuple(c for c in CITIES if c != D), s["steps"], seed, device)
        c = City(D, device)
        put(path, {"arm": s["arm"], "steps": s["steps"], "fit seconds": seconds, **scores(forecast(model, c, c.test), c.truth(c.test))})
        torch.save(model.state_dict(), path.with_suffix(".pt"))
        print("final", args.family, D, seed, f"{json.loads(path.read_text())['mae']:.4f}", f"{seconds:.0f} s", flush=True)
    if args.family == "label":
        gap = {D: float(np.mean([json.loads(final_path("label", D, s).read_text())["mae"] for s in SEEDS]) / STID_FULL[D][0] - 1) for D in TARGETS}
        far = [D for D, g in gap.items() if g > H_MARGIN]
        put(ROOT / "line_h.json", {"gap": gap, "far": far, "stop": len(far) >= H_CITIES})
        print("line H", gap, "stop" if len(far) >= H_CITIES else "go on", flush=True)
    return 0


class StidShape(nn.Module):
    """The layers of STID with 288 input steps and the published sizes, for the seconds of one forecast only."""

    def __init__(self, N: int):
        super().__init__()
        self.node, self.tod, self.dow = (nn.Parameter(torch.randn(k, 32)) for k in (N, DAY, 7))
        self.first = nn.Conv2d(3 * DAY, 32, 1)
        self.layers = nn.ModuleList(nn.Sequential(nn.Conv2d(128, 128, 1), nn.ReLU(), nn.Dropout(0.15), nn.Conv2d(128, 128, 1)) for _ in range(3))
        self.last = nn.Conv2d(128, H, 1)

    def forward(self, x):
        """x [1, 288, N, 3]."""
        N = x.shape[2]
        z = torch.cat([self.first(x.transpose(1, 2).reshape(1, N, -1).transpose(1, 2)[..., None]), self.node.T[None, ..., None],
                       self.tod[3].expand(N, -1).T[None, ..., None], self.dow[2].expand(N, -1).T[None, ..., None]], 1)
        for b in self.layers:
            z = z + b(z)
        return self.last(z)


@torch.no_grad()
def online(step, device, repeats: int = 30) -> float:
    """Median seconds of one forecast of the whole network, one forecast time at a time."""
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    t = []
    for k in range(repeats + 5):
        sync(); t0 = time.perf_counter()
        step()
        sync(); t.append(time.perf_counter() - t0)
    return float(np.median(t[5:]))


def cmd_bars(args, device) -> int:
    path = BASE / "bars.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    cities = {ds: City(ds, device) for ds in TARGETS}
    for name in (SMALLEST, TEACHER, OLD):
        frozen = None
        for ds, c in cities.items():
            key = f"{name} {ds}"
            if key in res:
                continue
            frozen = frozen or Frozen(name, device)
            t0 = time.time()
            s = scores(frozen.forecast(c, c.test), c.truth(c.test))
            x = torch.where(c.ok > 0, c.x, torch.nan)[c.test[0] - DAY * DAYS:c.test[0]].T
            res[key] = {**s, "seconds": time.time() - t0, "parts": frozen.parts, "online": online(lambda: frozen.one(x), device)}
            put(path, res)
            print(key, f"{s['mae']:.4f} {res[key]['online']:.4f} s online, {res[key]['seconds']:.0f} s", flush=True)
        del frozen
    for ds, c in cities.items():
        student, stid, r = Student().to(device).eval(), StidShape(c.N).to(device).eval(), int(c.test[0])
        raw, back, x = c.x[r - FIRST:r].clone(), offsets(device) + FIRST, torch.rand(1, DAY, c.N, 3, device=device)

        def small():
            """From the raw record of the last 14 days to the forecast, with the mean and the scale computed again."""
            h = raw[SIDE:]
            ok = (h != 0).float()
            k = ok.sum(0).clamp_min(1)
            m = h.sum(0) / k
            s = ((h.square().sum(0) / k - m.square()).clamp_min(0).sqrt() + 0.01 * m.abs() + 1e-3)[:, None]
            v = raw[back].T
            return student(assemble(v, (v != 0).float(), m[:, None], s, clock_features(np.full(c.N, r), c.day0, device))) * s + m[:, None]
        res[f"student {ds}"], res[f"stid {ds}"] = {"online": online(small, device)}, {"online": online(lambda: stid(x), device)}
        print(ds, "student", res[f"student {ds}"], "stid", res[f"stid {ds}"], flush=True)
    res["hardware"] = torch.cuda.get_device_name() if device.type == "cuda" else str(device)
    put(path, res)
    return 0


def cmd_table(args, device) -> int:
    bars, line_h = json.loads((BASE / "bars.json").read_text()), json.loads((ROOT / "line_h.json").read_text())
    runs = {(f, D): [json.loads(final_path(f, D, s).read_text()) for s in SEEDS] for f in FAMILY for D in TARGETS if all(final_path(f, D, s).exists() for s in SEEDS)}
    v = {k: np.array([r["mae"] for r in x]) for k, x in runs.items()}
    L = ["# crossdistill: one small model for many cities, with no training at the new city", "",
         "Masked MAE, mean of the 12 steps, on every 6th common test window (METR-LA: every 12th), mean ± the standard deviation (ddof = 1) over the seeds.",
         "T*: STID on the full training part (results/fmtune/compare/CROSS_CITY.md).  Every other column reads the last 14 days and is not trained at the city.", "",
         "| City | T* | Student, labels | Student, distilled | chronos-3-tiny | chronos-3-small | chronos-2 |", "|---|---|---|---|---|---|---|"]
    show = lambda x, t: f"{np.mean(x):.4f}" + (f" ± {np.std(x, ddof=1):.4f}" if np.size(x) > 1 else "") + f" ({100 * (np.mean(x) / t - 1):+.2f} %)"
    for D in TARGETS:
        t = STID_FULL[D][0]
        L.append(f"| {D} | {t:.4f} ± {STID_FULL[D][1]:.4f} | " + " | ".join([show(v[f, D], t) if (f, D) in v else "not run" for f in FAMILY] + [show(bars[f"{n} {D}"]["mae"], t) for n in (SMALLEST, TEACHER, OLD)]) + " |")
    L += ["", f"## Inference at the city ({bars['hardware']})", "", "Milliseconds of one forecast of the whole network, one forecast time at a time, and GPU-hours of one year with a forecast at every step of 5 minutes.", "",
          "| City | Student | STID | chronos-3-tiny | chronos-3-small | chronos-2 |", "|---|---|---|---|---|---|"]
    for D in TARGETS:
        L.append(f"| {D} | " + " | ".join(f"{1000 * bars[f'{n} {D}']['online']:.2f} / {bars[f'{n} {D}']['online'] * YEAR / 3600:.2f} h" for n in ("student", "stid", SMALLEST, TEACHER, OLD)) + " |")
    L += ["", "## Lines", "", f"- Line H: the label family is more than 3 percent above T* at {len(line_h['far'])} of 4 cities {line_h['far']}; stops at 3."]
    if all(("distill", D) in v for D in TARGETS):
        M, B, P = [], [], []
        for D in TARGETS:
            a, b = v["label", D], v["distill", D]
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            M += [D] if a.mean() - b.mean() > max(M_MARGIN * a.mean(), 2 * pooled) else []
            B += [D] if b.mean() <= sum(STID_FULL[D]) else []
            P += [D] if b.mean() < bars[f"{SMALLEST} {D}"]["mae"] and bars[f"student {D}"]["online"] <= bars[f"{SMALLEST} {D}"]["online"] else []
        L += [f"- Line M (distilled below labels by 1 percent and by two pooled standard deviations): {len(M)} of 4 cities {M}; needs {NEED}.",
              f"- Line B (distilled at or below T* plus one standard deviation): {len(B)} of 4 cities {B}; needs {NEED}.",
              f"- Line P (distilled below chronos-3-tiny at the same seconds or less): {len(P)} of 4 cities {P}; needs {NEED}."]
    to = Path(args.to)
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "bars", "choice", "final", "teacher", "table"])
    p.add_argument("--family", choices=tuple(FAMILY), default="label")
    p.add_argument("--to", default="results/crossdistill/compare/CROSS_DISTILL.md")
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    return globals()[f"cmd_{args.cmd}"](args, pick_device())


if __name__ == "__main__":
    raise SystemExit(main())
