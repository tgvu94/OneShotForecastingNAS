"""fmtune: Chronos-2 fine-tuned on other cities and used at a new city with no fit there.  Two arms: ``plain`` reads the sensors
only; ``fused`` also reads the forecasts of STID trained on the first b days, with copies of the same budget at the source cities.

    python -m pilot.fmtune timing                                        (a GPU; seconds, memory, the stored zero-shot error)
    python -m pilot.fmtune context                                       (a GPU; zero-shot, 1 to 28 days of context, source windows)
    python -m pilot.fmtune before                                        (the BasicTS venv; STID in the two weeks before the test part)
    python -m pilot.fmtune zero                                          (a GPU; zero-shot, 7 to 28 days of context, choice and test windows)
    python -m pilot.fmtune fit --arm plain --out pems04 metrla --lr 1e-5 (a GPU; a fit that chooses, scored at the two cities left out)
    python -m pilot.fmtune choose --arm plain                            (the choice and the gate, on source cities only)
    python -m pilot.fmtune final --arm plain --target pems04 --seed 0    (a GPU; refuses to run unless the gate is met)
    python -m pilot.fmtune table --to results/fmtune/compare/CROSS_CITY.md

Plan: Survey/experiments/fmtune-plan.md.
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
from pilot.fmroute_cross import frozen, side_errors, train_end
from pilot.fmroute_neural import recent_rows

H, PATCH, DAY = fl.H, 16, 288
LENGTHS, SEEDS, TARGETS = fl.LENGTHS, fl.SEEDS, fl.SCORED
CITIES = TARGETS + ("pems03", "pems07")
PAIRS = (("pems04", "metrla"), ("pems08", "pemsbay"), ("pems04", "pems08"), ("metrla", "pemsbay"))
ROOT = Path("results/fmtune/crosscity_out12")
GROUP, GROUPS, NEW_LR = 128, 2, 1e-3
FIT_DAYS, ZERO_DAYS = (7, 14), (7, 14, 28)
RATES, STEPS, MARKS = (1e-6, 1e-5, 1e-4), 2000, (500, 1000, 2000)
FUSED_DAYS = {"pems04": (7, 14, 21), "pems08": (7, 14, 21), "metrla": (7, 14, 30), "pemsbay": (14, 30, 45)}
TEST_STRIDE = {"pems04": 6, "pems08": 6, "metrla": 12, "pemsbay": 12}
HALF = {"pems04": 14, "pems08": 14, "metrla": 30, "pemsbay": 45}
GATE = {"plain": 0.99, "fused": 0.995}
SPAN, POWER = 288, 8
CONTEXT_DAYS = (1, 3, 7, 14, 28)


# ------------------------------------------------------------------------------------------------------------------ data
def context_days(b: int, allowed: tuple) -> int:
    """A budget of b days holds the context too."""
    return max(d for d in allowed if d <= b)


def values(ds: str, basicts: Path, device):
    import torch
    x = np.array(fl.record(ds, basicts)[:, :, 0], dtype=np.float32)
    x[x == 0] = np.nan
    return torch.from_numpy(x).to(device)


def choice_rows(ds: str, n: int) -> np.ndarray:
    """Hourly windows of the last week of the training part; every row has a stored forecast of Chronos-2 and of STID."""
    rows = np.load(fl.root(ds) / "stid" / f"forward_days{max(fl.CITY[ds]['days'])}_rows.npy")
    assert (np.diff(rows) == 3).all() and rows[-1] + H <= train_end(ds, n)
    return rows[::-4][:168][::-1].copy()


def test_rows(ds: str, n: int):
    """(the common test windows, the positions of the scored ones)."""
    rows = fl.part_targets(ds, n, "test")[-fl.common_count(n):]
    return rows, np.arange(0, len(rows), TEST_STRIDE[ds])


class Local:
    """The forecasts of STID(b) of one seed at the two input lengths, by first target row."""

    def __init__(self, ds: str, b: int, seed: int, n: int, device, part: str = "forward"):
        import torch
        sd = fl.root(ds) / "stid"
        if part == "forward":
            rows = np.load(sd / f"forward_days{b}_rows.npy")
            assert rows[0] >= DAY * b and rows[-1] + H <= train_end(ds, n)
            F = [np.load(sd / f"forward_in{L}_days{b}_seed{seed}.npy") for L in LENGTHS]
        else:
            rows = test_rows(ds, n)[0]
            rows = np.concatenate([np.arange(rows[0] - DAY * FIT_DAYS[-1], rows[0]), rows])
            F = [np.concatenate([np.load(ROOT / "before" / f"{ds}_in{L}_days{b}_seed{seed}.npy"), np.load(sd / f"test_in{L}_days{b}_seed{seed}.npy")]) for L in LENGTHS]
        pos = np.full(n + 1, -1, dtype=np.int64)
        pos[rows] = np.arange(len(rows))
        self.rows, self.pos = rows, torch.from_numpy(pos).to(device)
        self.F = torch.from_numpy(np.stack(F, 1).astype(np.float32)).to(device)                     # [W, 2, 12, N]

    def read(self, r: int, sensors, steps: int):
        """[G, 2, steps + 12]: the forecasts issued each 12 rows up to r; every one reads rows before its own first target row."""
        import torch
        k = torch.arange(r - steps, r + 1, H, device=self.pos.device)
        p = torch.where(k >= 0, self.pos[k.clamp_min(0)], -1)
        v = self.F[p.clamp_min(0)][..., sensors]
        v = torch.where((p >= 0)[:, None, None, None], v, torch.nan)                                  # [blocks, 2, 12, G]
        return v.permute(3, 1, 0, 2).reshape(len(sensors), 2, -1)


def context_of(x, r: int, sensors, steps: int):
    import torch
    c = x[max(r - steps, 0):r][:, sensors].T
    return torch.nn.functional.pad(c, (steps - c.shape[1], 0), value=torch.nan)


# ----------------------------------------------------------------------------------------------------------------- model
def stock(device):
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device).model


def build(arm: str, device):
    import torch
    from torch import nn

    class Tuned(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = stock(device)
            self.median = self.base.chronos_config.quantiles.index(0.5)
            if arm == "fused":
                d = self.base.config.d_model
                self.read = nn.Sequential(nn.Linear(6 * PATCH, 256), nn.ReLU(), nn.Linear(256, d))
                self.gate = nn.Linear(d, 2 * PATCH)
                for m in (self.read[-1], self.gate):
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
                self.extra = []
                self.base.input_patch_embedding.register_forward_hook(lambda m, i, o: o + self.extra.pop(0).to(o.dtype) if self.extra else o)

        def forward(self, x, groups, local=None):
            """x [R, C] and local [R, 2, C + 12], raw, NaN where missing -> (quantiles [R, Q, 16] in the normalised space, loc and scale)."""
            base, R = self.base, len(x)
            if local is not None:
                z, scale = base.instance_norm(x)
                s = base.instance_norm(local.reshape(R, -1), scale)[0].view(R, 2, -1)
                s = nn.functional.pad(s, (0, PATCH - H), value=torch.nan).clamp(-10, 10)
                gap = nn.functional.pad(s[..., :x.shape[1]] - z[:, None], (0, PATCH))
                u = torch.cat([s.nan_to_num(0.0), gap.nan_to_num(0.0), torch.isfinite(s).to(s.dtype)], 1)
                e = self.read(u.view(R, 6, -1, PATCH).transpose(1, 2).flatten(2))
                self.extra = [e[:, :-1], e[:, -1:]]
            enc, scale, _, _ = base.encode(context=x, group_ids=groups, num_output_patches=1)
            h = enc[0][:, -1]
            q = base.output_patch_embedding(h).view(R, -1, PATCH)
            if local is not None:
                f = s[..., -PATCH:]
                move = torch.where(torch.isfinite(f), f.nan_to_num(0.0) - q[:, self.median][:, None], 0.0)
                q = q + (self.gate(h).view(R, 2, PATCH) * move).sum(1, keepdim=True)
            return q, scale

        def loss(self, q, scale, y):
            known = torch.zeros(len(y), 1, PATCH, device=y.device)
            return self.base._compute_loss(q, y, None, known, scale, 1)

        def point(self, q, scale):
            return self.base.instance_norm.inverse(q[:, self.median], scale)[:, :H]
    return Tuned().to(device)


def forecast(model, x, rows, days: int, local: Local | None = None, amp: bool = False) -> np.ndarray:
    """[W, 12, N]: every sensor of the city in one group, the median, with `days` of context."""
    import torch
    sensors = torch.arange(x.shape[1], device=x.device)
    steps, groups, out = DAY * days, torch.zeros_like(sensors), np.empty((len(rows), H, x.shape[1]), dtype=np.float32)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp and x.is_cuda):
        for i, r in enumerate(rows):
            q, scale = model(context_of(x, int(r), sensors, steps), groups, local.read(int(r), sensors, steps) if local else None)
            out[i] = model.point(q.float(), scale).T.cpu().numpy()
    return out


def fit(arm: str, sources: tuple, lr: float, seed: int, stop: int, basicts: Path, device, marks=(), steps: int = STEPS):
    """Yields (step, model) at each mark; the learning rate falls linearly to zero at `steps`."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(arm, device)
    X = {ds: values(ds, basicts, device) for ds in sources}
    episodes = {ds: [Local(ds, b, s, len(X[ds]), device) for b in fl.CITY[ds]["days"] for s in SEEDS] for ds in sources} if arm == "fused" else None
    new = [p for k, p in model.named_parameters() if not k.startswith("base.")]
    opt = torch.optim.AdamW([{"params": list(model.base.parameters()), "lr": lr}] + ([{"params": new, "lr": NEW_LR}] if new else []), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1 - k / steps)
    groups = torch.zeros(GROUP, dtype=torch.long, device=device)
    t0, total = time.time(), 0.0
    for step in range(1, stop + 1):
        model.train()
        for _ in range(GROUPS):
            ds, length = sources[rng.integers(len(sources))], DAY * int(rng.choice(FIT_DAYS))
            x, local = X[ds], None
            sensors = torch.from_numpy(rng.permutation(x.shape[1])[:GROUP]).to(device)
            if arm == "fused":
                e = episodes[ds][rng.integers(len(episodes[ds]))]
                r = int(e.rows[rng.integers(len(e.rows))])
                local = e.read(r, sensors, length)
            else:
                r = int(rng.integers(DAY, train_end(ds, len(x)) - H + 1))
            with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                q, scale = model(context_of(x, r, sensors, length), groups, local)
            loss = model.loss(q.float(), scale, x[r:r + H][:, sensors].T) / GROUPS
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            print(f"{arm} step {step} loss {total / 100:.4f} {(time.time() - t0) / step:.3f} s per step", flush=True)
            total = 0.0
        if step in marks or step == stop:
            yield step, model


# ---------------------------------------------------------------------------------------------------------------- scores
def mae(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.abs(p.astype(np.float64) - y)[y != 0].mean())


def blends(rows: np.ndarray, y: np.ndarray, frozen_side: np.ndarray, local: dict, length: int) -> dict:
    """MAE of the blends with no learned network; 2 sides read STID with the chosen input length, 3 sides read both lengths."""
    out = {"alone": mae(frozen_side, y)}
    for k, F in ((2, [frozen_side, local[length]]), (3, [frozen_side] + [local[L] for L in LENGTHS])):
        out[f"mean{k}"] = mae(sum(F) / k, y)
        e = np.stack([recent_rows(rows, x, SPAN) for x in side_errors(y, F)])
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.maximum(e, 1e-3) ** -float(POWER)
            w = np.nan_to_num(w / w.sum(0), nan=1.0 / k)
        out[f"recent{k}"] = mae(sum(w[i][:, None] * F[i] for i in range(k)), y)
    return out


def source_side(ds: str, b: int, seed: int, rows: np.ndarray) -> dict:
    sd = fl.root(ds) / "stid"
    at = np.searchsorted(np.load(sd / f"forward_days{b}_rows.npy"), rows)
    return {L: np.load(sd / f"forward_in{L}_days{b}_seed{seed}.npy", mmap_mode="r")[at] for L in LENGTHS}


def test_side(ds: str, b: int, seed: int, at: np.ndarray) -> dict:
    sd = fl.root(ds) / "stid"
    return {L: np.load(sd / f"test_in{L}_days{b}_seed{seed}.npy", mmap_mode="r")[at] for L in LENGTHS}


def stored_frozen(ds: str, n: int, rows: np.ndarray) -> np.ndarray:
    pos, soft, _ = frozen(ds, n)
    assert (pos[rows] >= 0).all()
    return np.asarray(soft[pos[rows]], dtype=np.float32)


def save(path: Path, a: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, a)
    tmp.replace(path)


# -------------------------------------------------------------------------------------------------------------- commands
def cmd_timing(args, basicts: Path, device) -> int:
    import torch
    out = {}
    for ds in ("pems04", "pems08"):
        x = values(ds, basicts, device)
        n = len(x)
        rows = choice_rows(ds, n)[::4]
        y, old = fl.targets_of(fl.record(ds, basicts), rows), stored_frozen(ds, n, rows)
        out[ds] = {"stored": mae(old, y)}
        for amp in (False, True):
            m = build("plain", device)
            t0 = time.time()
            p = forecast(m, x, rows, 7, amp=amp)
            out[ds][f"bf16 {amp}"] = {"mae": mae(p, y), "largest gap": float(np.abs(p - old).max()), "seconds per window": (time.time() - t0) / len(rows)}
        f, e = build("fused", device), Local(ds, 14, 0, n, device)
        t0 = time.time()
        out[ds]["fused at step 0"] = {"mae": mae(forecast(f, x, rows, 7, e), y), "seconds per window": (time.time() - t0) / len(rows)}
        print(json.dumps({ds: out[ds]}), flush=True)
    for arm in ("plain", "fused"):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for step, _ in fit(arm, ("pems03", "pems07", "pems08"), 1e-5, 0, 100, basicts, device, marks=(20,)):
            if step == 20:
                t0 = time.time()
        out[f"fit {arm}"] = {"seconds per step": (time.time() - t0) / 80, "peak GB": torch.cuda.max_memory_allocated() / 1e9}
        print(json.dumps({arm: out[f"fit {arm}"]}), flush=True)
    (ROOT / "timing.json").write_text(json.dumps(out, indent=2))
    return 0


def cmd_context(args, basicts: Path, device) -> int:
    model, res = build("plain", device), {}
    for ds in CITIES:
        x = values(ds, basicts, device)
        rows = choice_rows(ds, len(x))[::4]
        y = fl.targets_of(fl.record(ds, basicts), rows)
        res[ds] = {}
        for d in CONTEXT_DAYS:
            t0 = time.time()
            res[ds][d] = {"mae": mae(forecast(model, x, rows, d, amp=True), y), "seconds per window": (time.time() - t0) / len(rows)}
        print(ds, json.dumps(res[ds]), flush=True)
    (ROOT / "context.json").write_text(json.dumps(res, indent=2))
    return 0


def cmd_before(args, basicts: Path, device) -> int:
    for ds in TARGETS:
        data = fl.record(ds, basicts)
        first = int(test_rows(ds, len(data))[0][0])
        rows = np.arange(first - DAY * FIT_DAYS[-1], first)
        for b, L, seed in itertools.product(fl.CITY[ds]["days"], LENGTHS, SEEDS):
            path = ROOT / "before" / f"{ds}_in{L}_days{b}_seed{seed}.npy"
            if path.exists():
                continue
            x = np.asarray(data[:fl.budget_rows(b)[1], :, 0])
            model, _ = fl.load_run(ds, L, b, seed, basicts, data.shape[1], device)
            if model is None:
                print(f"FAILED absent: {ds} in{L} days{b} seed{seed}")
                return 1
            save(path, fl.forecast(model, data, rows, L, float(x.mean()), float(x.std()), device))
        print("before", ds, "done", flush=True)
    return 0


def cmd_zero(args, basicts: Path, device) -> int:
    """The zero-shot side: the choice windows in the precision of the fits that choose, the scored test windows in float32."""
    model = build("plain", device)
    for part, ds in itertools.product(("choice", "test"), TARGETS):
        x = values(ds, basicts, device)
        rows, at = (choice_rows(ds, len(x)), slice(None)) if part == "choice" else test_rows(ds, len(x))
        for d in FIT_DAYS if part == "choice" else ZERO_DAYS[1:]:
            path, t0 = ROOT / "zero" / f"{part}_{ds}_context{d}.npy", time.time()
            if not path.exists():
                save(path, forecast(model, x, rows[at], d, amp=part == "choice"))
                print(part, ds, d, f"{time.time() - t0:.0f} s", flush=True)
    return 0


def choice_dir(arm: str, out: tuple, lr: float) -> Path:
    return ROOT / "choice" / f"{arm}_{'_'.join(out)}_lr{lr:g}"


def cmd_fit(args, basicts: Path, device) -> int:
    out = tuple(args.out)
    assert out in PAIRS
    d, sources = choice_dir(args.arm, out, args.lr), tuple(c for c in CITIES if c not in out)
    if (d / "done.json").exists():
        return 0
    t0 = time.time()
    for step, model in fit(args.arm, sources, args.lr, 0, STEPS, basicts, device, MARKS):
        for ds in out:
            x = values(ds, basicts, device)
            rows = choice_rows(ds, len(x))
            if args.arm == "plain":
                for c in FIT_DAYS:
                    save(d / f"{ds}_context{c}_step{step}.npy", forecast(model, x, rows, c, amp=True))
            else:
                for b in fl.CITY[ds]["days"]:
                    save(d / f"{ds}_days{b}_step{step}.npy", forecast(model, x, rows, context_days(b, FIT_DAYS), Local(ds, b, 0, len(x), device), amp=True))
        print(f"scored step {step} {time.time() - t0:.0f} s", flush=True)
    (d / "done.json").write_text(json.dumps({"sources": sources, "seconds": time.time() - t0}))
    return 0


def cmd_choose(args, basicts: Path, device) -> int:
    """Ratios at the two cities that a fit leaves out; the target of a choice is one of them and only the other one is read."""
    arm, cells, info = args.arm, {}, {}
    rates = [lr for lr in RATES if all((choice_dir("plain", out, lr) / "done.json").exists() for out in PAIRS)] if arm == "plain" else (json.loads((ROOT / "choice_plain.json").read_text())["rate of the fused arm"],)
    plain = json.loads((ROOT / "choice_plain.json").read_text())["targets"] if arm == "fused" else None
    for out, lr, step in itertools.product(PAIRS, rates, MARKS):
        for C in out:
            D = next(x for x in out if x != C)
            data = fl.record(C, basicts)
            rows = choice_rows(C, len(data))
            y = fl.targets_of(data, rows)
            d = choice_dir(arm, out, lr)
            if arm == "plain":
                bar = {c: mae(np.load(ROOT / "zero" / f"choice_{C}_context{c}.npy"), y) for c in FIT_DAYS}
                val = {c: mae(np.load(d / f"{C}_context{c}_step{step}.npy"), y) for c in FIT_DAYS}
            else:
                p = plain[D]
                F = {c: np.load(choice_dir("plain", out, p["lr"]) / f"{C}_context{c}_step{p['step']}.npy") for c in FIT_DAYS}
                bar = {b: min(blends(rows, y, F[context_days(b, FIT_DAYS)], source_side(C, b, 0, rows), fl.chosen_length(C, b)).values()) for b in fl.CITY[C]["days"]}
                val = {b: mae(np.load(d / f"{C}_days{b}_step{step}.npy"), y) for b in fl.CITY[C]["days"]}
            ratio = {k: val[k] / bar[k] for k in bar}
            cells.setdefault(D, {}).setdefault((lr, step), []).append(float(np.mean(list(ratio.values()))))
            info.setdefault(D, []).append({"held out": C, "lr": lr, "step": step, "mae": val, "bar": bar, "ratio": ratio})
    res = {}
    for D, grid in cells.items():
        assert all(len(v) == 2 for v in grid.values())
        (lr, step), v = min(grid.items(), key=lambda kv: np.mean(kv[1]))
        res[D] = {"lr": lr, "step": step, "ratio": float(np.mean(v)), "held out": v, "met": bool(np.mean(v) <= GATE[arm])}
        print(arm, D, res[D])
    met = sum(r["met"] for r in res.values())
    out = {"targets": res, "gate": bool(met >= 3), "met": met, "grid": info}
    if arm == "plain":
        pooled = {k: float(np.mean([np.mean(cells[D][k]) for D in cells])) for k in cells[TARGETS[0]]}
        out["pooled"] = {f"{k[0]:g},{k[1]}": v for k, v in pooled.items()}
        out["rate of the fused arm"] = min(pooled, key=pooled.get)[0]
    (ROOT / f"choice_{arm}.json").write_text(json.dumps(out, indent=2))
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
    c, sources, t0 = choice["targets"][D], tuple(x for x in CITIES if x != D), time.time()
    for step, model in fit(arm, sources, c["lr"], seed, c["step"], basicts, device):
        pass
    seconds = time.time() - t0
    (ROOT / "final").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ROOT / "final" / f"{arm}_{D}_s{seed}.pt")
    x = values(D, basicts, device)
    rows, at = test_rows(D, len(x))
    t0 = time.time()
    if arm == "plain":
        for d in FIT_DAYS:
            save(ROOT / "test" / f"{arm}_{D}_context{d}_s{seed}.npy", forecast(model, x, rows[at], d))
    else:
        for b in FUSED_DAYS[D]:
            save(ROOT / "test" / f"{arm}_{D}_days{b}_s{seed}.npy", forecast(model, x, rows[at], context_days(b, FIT_DAYS), Local(D, b, seed, len(x), device, "test")))
    done.write_text(json.dumps({"lr": c["lr"], "step": c["step"], "sources": sources, "fit seconds": seconds, "test seconds": time.time() - t0, "windows": len(at)}))
    print(f"final {arm} {D} seed {seed} fit {seconds:.0f} s", flush=True)
    return 0


def cell(v) -> str:
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"


def first_day(cells: dict, side: str, t: float):
    """The smallest budget at which the side alone, or its blend of recent errors with STID at two lengths, is at or below T*."""
    return next((b for b, c in sorted(cells.items()) if min(np.mean(c[side]["alone"]), np.mean(c[side]["recent3"])) <= t), None)


def cmd_table(args, basicts: Path, device) -> int:
    fused = (ROOT / "choice_fused.json").exists() and json.loads((ROOT / "choice_fused.json").read_text())["gate"]
    L = ["# fmtune: Chronos-2 fine-tuned on other cities", "",
         "Masked MAE, mean of the 12 steps, on every 6th (flow) or 12th (speed) common test window, mean ± the standard deviation (ddof = 1) over 3 seeds.",
         "T*: STID on the full training part.  Z: Chronos-2, zero-shot.  F: Chronos-2 fine-tuned on five other cities.  A budget of b days holds the context:",
         "Z reads the largest of 7, 14 and 28 days that b holds, F and the fused arm the largest of 7 and 14.  Recent: the blend with STID on b days at 12 and",
         "at 288 input steps, weights from recent errors.  K(b): the lowest of Z and F alone and of their four blends.", ""]
    res = {}
    for D in TARGETS:
        data = fl.record(D, basicts)
        n = len(data)
        rows, at = test_rows(D, n)
        y, rows = fl.targets_of(data, rows)[at], rows[at]
        star = next(c for c in json.loads(fl.TABLE.read_text())["cities"] if c["dataset"] == D)
        T = [mae(np.load(fl.root(D) / "stid" / f"test_in{star['L_star']}_full_seed{s}.npy", mmap_mode="r")[at], y) for s in SEEDS]
        C = np.load(fl.CITY[D]["chronos"], mmap_mode="r")
        Z = {7: np.asarray(C[len(C) - fl.common_count(n):])[at]} | {d: np.load(ROOT / "zero" / f"test_{D}_context{d}.npy") for d in ZERO_DAYS[1:]}
        F = {d: [np.load(ROOT / "test" / f"plain_{D}_context{d}_s{s}.npy") for s in SEEDS] for d in FIT_DAYS}
        t, sig = float(np.mean(T)), float(np.std(T, ddof=1))
        r = {"T": T, "T all windows": star["T_star"], "Z": {d: mae(p, y) for d, p in Z.items()}, "Z with 7 days, all windows": star["chronos2"],
             "F": {d: [mae(p, y) for p in v] for d, v in F.items()}, "days": {}}
        L += [f"## {D}", "", f"T* = {t:.4f} ± {sig:.4f} (all windows {star['T_star']:.4f}).  Z with 7 days on all windows: {star['chronos2']:.4f}.", "",
              "| Context, days | Z | Against T* | F | Against T* | F against Z |", "|---|---|---|---|---|---|"]
        for d in ZERO_DAYS:
            z, f = r["Z"][d], r["F"].get(d)
            L.append(f"| {d} | {z:.4f} | {100 * (z / t - 1):+.2f} % | " + (f"{cell(f)} | {100 * (np.mean(f) / t - 1):+.2f} % | {100 * (np.mean(f) / z - 1):+.2f} % |" if f else "| | |"))
        L += ["", "| Days | Recent, Z | Against T* | Recent, F | Against T* | K(b) | Fused | Against T* | K(b) minus fused, in sigma* |", "|---|---|---|---|---|---|---|---|---|"]
        for b in fl.CITY[D]["days"]:
            q = {"Z": [], "F": []}
            for s in SEEDS:
                S = test_side(D, b, s, at)
                q["Z"].append(blends(rows, y, Z[context_days(b, ZERO_DAYS)], S, fl.chosen_length(D, b)))
                q["F"].append(blends(rows, y, F[context_days(b, FIT_DAYS)][s], S, fl.chosen_length(D, b)))
            c = {a: {k: [v[k] for v in q[a]] for k in q[a][0]} for a in q}
            side, name = min(itertools.product("ZF", c["Z"]), key=lambda k: np.mean(c[k[0]][k[1]]))
            c["K"] = [f"{side} {name}", float(np.mean(c[side][name]))]
            c["fused"] = E = [mae(np.load(ROOT / "test" / f"fused_{D}_days{b}_s{s}.npy"), y) for s in SEEDS] if fused and b in FUSED_DAYS[D] else None
            r["days"][b] = c
            L.append(f"| {b} | " + " | ".join(f"{cell(c[a]['recent3'])} | {100 * (np.mean(c[a]['recent3']) / t - 1):+.2f} %" for a in "ZF") + f" | {c['K'][1]:.4f} ({c['K'][0]}) | "
                     + (f"{cell(E)} | {100 * (np.mean(E) / t - 1):+.2f} % | {(c['K'][1] - np.mean(E)) / sig:+.1f} |" if E else "| | |"))
        r["first day"] = {a: first_day(r["days"], a, t) for a in "ZF"}
        L += ["", f"First budget at or below T*: {r['first day']['Z']} days with Z, {r['first day']['F']} days with F.", ""]
        res[D] = r
    better = [D for D, r in res.items() if r["Z"][14] - np.mean(r["F"][14]) > 2 * np.std(r["F"][14], ddof=1)]
    in_days = [D for D, r in res.items() if r["first day"]["F"] and r["first day"]["F"] <= HALF[D] and r["first day"]["F"] < (r["first day"]["Z"] or 999)]
    method = [D for D, r in res.items() if any(b <= HALF[D] and c["fused"] and np.mean(c["fused"]) <= np.mean(r["T"])
                                               and c["K"][1] - np.mean(c["fused"]) > 2 * np.std(r["T"], ddof=1) for b, c in r["days"].items())]
    L += ["## Lines", "", f"- Line A (F below Z with 14 days of context by more than two standard deviations of F): {len(better)} of 4 cities {better}; needs 3.",
          f"- Line B (F reaches T* at a smaller budget than Z, of at most one half of the training part): {len(in_days)} of 4 cities {in_days}; needs 2.",
          "- Line C (the fused arm at or below T* at such a budget, and below K(b) by more than 2 sigma*): " + (f"{len(method)} of 4 cities {method}; needs 2." if fused else "not run, its gate is not met.")]
    to = Path(args.to)
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text("\n".join(L) + "\n")
    to.with_suffix(".json").write_text(json.dumps({"A": better, "B": in_days, "C": method if fused else None, "cities": res}, indent=1))
    print("\n".join(L))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["timing", "context", "before", "zero", "fit", "choose", "final", "table"])
    p.add_argument("--arm", choices=["plain", "fused"], default="plain")
    p.add_argument("--out", nargs=2, default=[])
    p.add_argument("--target", choices=TARGETS)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--to", default="results/fmtune/compare/CROSS_CITY.md")
    args = p.parse_args()
    basicts = Path(os.environ.get("NAS_ROOT", "..")) / "BasicTS"
    ROOT.mkdir(parents=True, exist_ok=True)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return globals()[f"cmd_{args.cmd}"](args, basicts, device)


if __name__ == "__main__":
    raise SystemExit(main())
