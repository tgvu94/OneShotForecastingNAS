"""seriesgroup: which sensors a frozen Chronos-2 reads together, chosen by a rule.

Chronos-2 attends across the series of one item.  An arm of this experiment is a partition of the sensors of a city into groups;
every group of a window is one item, so a sensor is forecast once per window, with the sensors of its group as the other variates.
``alone`` is the partition into single sensors and ``joint`` is the partition with one group; the other arms have groups of k
sensors, made at random (a seed), from the road graph, from the correlation of the first week of the training split (``corr``),
or from the correlation of that week after the mean daily profile of each sensor is removed (``resid``).  Every arm
runs through one code path, on the same windows, with the context of fmroute (one week, a raw 0 is a missing value).

    python -m pilot.seriesgroup groups --dataset metrla --out results/seriesgroup/metrla_h12/data
    python -m pilot.seriesgroup near   --dataset metrla --out results/seriesgroup/metrla_h12/data
    python -m pilot.seriesgroup run    --dataset metrla --root results/seriesgroup/metrla_h12 --arm graph_k8 [--timing 30]
    python -m pilot.seriesgroup table  --roots results/seriesgroup/*_h12 --out results/seriesgroup/compare

The module runs in the chronos venv: it imports numpy, torch and ``pilot.fmroute`` only.
An arm stores no forecast.  It stores the sum of the absolute error and the count of valid targets per window and sensor
(``cells.npz``: float32 and int16 [windows, sensors]) and per step, which is enough for every paired reading.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from pilot.datasets import adj_pickle_path
from pilot.fmroute import CITY, HORIZON, WINDOW, load_raw, split_rows, window_view

SIZES = (8, 32, 128)
RANDOM_SEEDS = (0, 1, 2)
RULES = ("graph", "corr", "resid")
CORR_DAYS = 7
NEAR_SIZE = 8                         # sensors of one item in the form with one group per target sensor
SERIES_PER_BATCH = 768                # series of one batch; a group larger than this sets the batch (the joint arm of a large city)


def arm_names() -> list[str]:
    names = ["alone", "joint"]
    for k in SIZES:
        names += [f"random_k{k}_s{s}" for s in RANDOM_SEEDS] + [f"{rule}_k{k}" for rule in RULES]
    return names


def near_names() -> list[str]:
    """Arms of the form with one group per target sensor: the target and its NEAR_SIZE - 1 companions are one item, and only the
    forecast of the target is kept.  The companions are random (a seed) or the most similar sensors under a rule."""
    return [f"near_random_k{NEAR_SIZE}_s{s}" for s in RANDOM_SEEDS] + [f"near_{rule}_k{NEAR_SIZE}" for rule in RULES]


# ---- similarity matrices ------------------------------------------------------------------------------------------------------
def graph_similarity(dataset: str) -> np.ndarray:
    """Symmetric, zero-diagonal [sensors, sensors] from the adjacency file of the city: the larger weight of the two directions."""
    ref = pickle.load(open(adj_pickle_path(dataset), "rb"), encoding="latin1")
    a = np.asarray(ref[-1] if isinstance(ref, (list, tuple)) else ref, dtype=np.float64)
    s = np.maximum(a, a.T)
    np.fill_diagonal(s, 0.0)
    return s


def corr_similarity(dataset: str, raw: np.ndarray | None = None, days: int = CORR_DAYS, residual: bool = False) -> np.ndarray:
    """Pearson correlation between the sensors on the first ``days`` days of the record (inside the training split), negative
    values set to 0, zero diagonal.  A missing value (raw 0) takes the mean of its sensor.  ``residual``: the mean of each
    sensor at each time of the day over these days is removed first, so the correlation reads the events that two sensors
    share and not the daily cycle that every sensor has."""
    raw = load_raw(dataset) if raw is None else raw
    per_day = 24 * 60 // CITY[dataset]["step_min"]
    n = days * per_day
    x = raw[:n, :, 0].astype(np.float64)
    x[~np.isfinite(x) | (x == 0)] = np.nan
    if residual:
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                profile = np.nanmean(x.reshape(days, per_day, -1), axis=0)          # [time of day, sensors]
        x = x - np.tile(profile, (days, 1))
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(x, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    x = np.where(np.isnan(x), mu[None, :], x) - mu[None, :]
    sd = np.sqrt((x ** 2).sum(0))
    c = (x.T @ x) / np.maximum(sd[:, None] * sd[None, :], 1e-12)
    c = np.clip(c, 0.0, 1.0)
    np.fill_diagonal(c, 0.0)
    return c


# ---- partitions ---------------------------------------------------------------------------------------------------------------
def _bisect(sim: np.ndarray, idx: np.ndarray, k: int, out: list[np.ndarray]) -> None:
    """Recursive spectral bisection of the sensors ``idx``: order them by the second eigenvector of the Laplacian of their
    similarity, cut the order at a multiple of k near the middle, repeat on each side.  Every group but one has k sensors."""
    if len(idx) <= k:
        out.append(np.sort(idx))
        return
    s = sim[np.ix_(idx, idx)] + 1e-6              # a small weight between every pair keeps the order defined on a split graph
    np.fill_diagonal(s, 0.0)
    lap = np.diag(s.sum(1)) - s
    _, vec = np.linalg.eigh(lap)
    order = np.argsort(vec[:, 1], kind="stable")
    cut = k * int(np.ceil(len(idx) / (2 * k)))
    _bisect(sim, idx[order[:cut]], k, out)
    _bisect(sim, idx[order[cut:]], k, out)


def partition_by_similarity(sim: np.ndarray, k: int) -> np.ndarray:
    """[sensors] group id of every sensor."""
    groups: list[np.ndarray] = []
    _bisect(sim, np.arange(len(sim)), k, groups)
    gid = np.empty(len(sim), dtype=np.int32)
    for g, members in enumerate(groups):
        gid[members] = g
    return gid


def partition_random(n: int, k: int, seed: int) -> np.ndarray:
    perm = np.random.default_rng(seed).permutation(n)
    gid = np.empty(n, dtype=np.int32)
    gid[perm] = np.arange(n) // k
    return gid


def within_share(sim: np.ndarray, gid: np.ndarray) -> float:
    """Share of the total similarity that is between two sensors of one group."""
    same = gid[:, None] == gid[None, :]
    return float(sim[same].sum() / max(sim.sum(), 1e-12))


def nearest(sim: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """[sensors, k] for every target sensor: itself, then its k - 1 most similar sensors.  Ties (a sensor with fewer than k - 1
    graph neighbours) are broken by the similarity over two hops, then by a fixed random order."""
    n = len(sim)
    two = sim @ sim
    score = sim + 1e-3 * two / max(two.max(), 1e-12) + 1e-9 * np.random.default_rng(seed).random((n, n))
    score[np.arange(n), np.arange(n)] = -np.inf
    order = np.argsort(-score, axis=1)[:, :k - 1]
    return np.concatenate([np.arange(n)[:, None], order], axis=1).astype(np.int32)


def nearest_random(n: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + seed)
    out = np.empty((n, k), dtype=np.int32)
    for i in range(n):
        out[i, 0] = i
        out[i, 1:] = rng.choice(np.delete(np.arange(n), i), size=k - 1, replace=False)
    return out


def cmd_near(args) -> int:
    """Writes data/near.npz: one int32 array [sensors, NEAR_SIZE] per near arm; column 0 is the target sensor."""
    raw = load_raw(args.dataset)
    n = raw.shape[1]
    sims = {"graph": graph_similarity(args.dataset), "corr": corr_similarity(args.dataset, raw),
            "resid": corr_similarity(args.dataset, raw, residual=True)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = {f"near_random_k{NEAR_SIZE}_s{s}": nearest_random(n, NEAR_SIZE, s) for s in RANDOM_SEEDS}
    arms.update({f"near_{rule}_k{NEAR_SIZE}": nearest(sim, NEAR_SIZE) for rule, sim in sims.items()})
    np.savez_compressed(out / "near.npz", **arms)
    info = {"dataset": args.dataset, "sensors": int(n), "size": NEAR_SIZE, "arms": {}}
    for name, m in arms.items():       # mean similarity between a target and its companions, under each rule
        info["arms"][name] = {f"{r}_to_companions": round(float(np.mean([sims[r][i, m[i, 1:]].mean() for i in range(n)])), 4) for r in RULES}
        info["arms"][name]["graph_companions_with_an_edge"] = round(float(np.mean([(sims["graph"][i, m[i, 1:]] > 0).mean() for i in range(n)])), 4)
    (out / "near.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


def cmd_groups(args) -> int:
    raw = load_raw(args.dataset)
    n = raw.shape[1]
    sims = {"graph": graph_similarity(args.dataset), "corr": corr_similarity(args.dataset, raw),
            "resid": corr_similarity(args.dataset, raw, residual=True)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {"alone": np.arange(n, dtype=np.int32), "joint": np.zeros(n, dtype=np.int32)}
    for k in SIZES:
        for s in RANDOM_SEEDS:
            parts[f"random_k{k}_s{s}"] = partition_random(n, k, s)
        for rule, sim in sims.items():
            parts[f"{rule}_k{k}"] = partition_by_similarity(sim, k)
    np.savez_compressed(out / "groups.npz", **parts)
    info = {"dataset": args.dataset, "sensors": int(n), "sizes": list(SIZES), "random_seeds": list(RANDOM_SEEDS), "corr_days": CORR_DAYS,
            "graph_edges": int((sims["graph"] > 0).sum() // 2), "arms": {}}
    for name, gid in parts.items():
        sizes = np.bincount(gid)
        info["arms"][name] = {"groups": int(len(sizes)), "largest": int(sizes.max()), "smallest": int(sizes.min()),
                              **{f"{r}_within": round(within_share(sims[r], gid), 4) for r in RULES}}
    (out / "groups.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


# ---- the run of one arm -------------------------------------------------------------------------------------------------------
def test_rows(dataset: str, n_rows: int, stride: int) -> np.ndarray:
    """First target rows of the windows of this experiment: every ``stride``-th window of the test split of fmroute."""
    return split_rows(n_rows, WINDOW, HORIZON, "test")[::stride]


def cmd_run(args) -> int:
    import torch
    from chronos import Chronos2Pipeline

    root = Path(args.root)
    near = args.arm.startswith("near_")        # one item per target sensor; only the forecast of the target (variate 0) is kept
    if near:
        groups = list(np.load(root / "data" / "near.npz")[args.arm])
    else:
        gid = np.load(root / "data" / "groups.npz")[args.arm]
        groups = [np.flatnonzero(gid == g) for g in range(int(gid.max()) + 1)]
    raw = load_raw(args.dataset)
    series = raw[:, :, 0].astype(np.float32)
    series[~np.isfinite(series) | (series == 0)] = np.nan
    n_sensors = series.shape[1]
    rows = test_rows(args.dataset, len(raw), args.stride)
    timing = bool(args.timing)
    if timing:
        rows = rows[np.unique(np.linspace(0, len(rows) - 1, args.timing).astype(int))]
    ctx = 7 * 24 * 60 // CITY[args.dataset]["step_min"]
    largest = max(len(g) for g in groups)
    bs = args.batch_size or max(largest, SERIES_PER_BATCH)
    per_call = max(1, bs // sum(len(g) for g in groups))                     # windows per call of the pipeline
    out = root / ("timing" if timing else "arms") / args.arm
    out.mkdir(parents=True, exist_ok=True)
    final, partial = out / "cells.npz", out / "partial.npz"
    if final.exists() and not timing:
        print(f"{args.arm}: done")
        return 0
    sums = np.zeros((len(rows), n_sensors), dtype=np.float32)
    counts = np.zeros((len(rows), n_sensors), dtype=np.int16)
    step_sums, step_counts, start = np.zeros(HORIZON), np.zeros(HORIZON), 0
    seconds_before = 0.0
    if partial.exists() and not timing:
        p = np.load(partial)
        if int(p["stride"]) == args.stride and len(p["sums"]) == len(rows):
            sums, counts, step_sums, step_counts = p["sums"], p["counts"], p["step_sums"], p["step_counts"]
            start, seconds_before = int(p["done"]), float(p["seconds"])
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map=args.device)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = last_save = time.time()

    def save_partial(done: int) -> None:
        tmp = out / "partial.tmp.npz"
        np.savez(tmp, sums=sums, counts=counts, step_sums=step_sums, step_counts=step_counts, done=done, stride=args.stride,
                 seconds=seconds_before + time.time() - t0)
        tmp.replace(partial)

    for a in range(start, len(rows), per_call):
        b = min(a + per_call, len(rows))
        items = []
        for r in rows[a:b]:
            w = series[max(r - ctx, 0):r].T                                              # [sensors, context]
            if w.shape[1] < ctx:
                w = np.pad(w, ((0, 0), (ctx - w.shape[1], 0)), constant_values=np.nan)
            items += [w[g] for g in groups]
        q, _ = pipe.predict_quantiles(items, prediction_length=HORIZON, quantile_levels=[0.5], batch_size=bs)
        f = np.empty((b - a, HORIZON, n_sensors), dtype=np.float32)
        for i, t in enumerate(q):                                                        # item i: [variates, horizon, 1]
            if near:
                f[i // len(groups), :, groups[i % len(groups)][0]] = t[0, :, 0].float().cpu().numpy()
            else:
                f[i // len(groups), :, groups[i % len(groups)]] = t[..., 0].float().cpu().numpy()
        y = window_view(raw[:, :, 0], rows[a:b]).astype(np.float32)
        valid = np.isfinite(y) & (y != 0)
        err = np.where(valid, np.abs(f - y), 0.0)
        sums[a:b], counts[a:b] = err.sum(1), valid.sum(1)
        step_sums += err.sum((0, 2))
        step_counts += valid.sum((0, 2))
        if not timing and time.time() - last_save > 300:
            save_partial(b)
            last_save = time.time()
            print(f"{args.arm}: windows {b} of {len(rows)}; {(time.time() - t0) / (b - start):.3f} s per window", flush=True)
    seconds = seconds_before + time.time() - t0
    info = {"dataset": args.dataset, "arm": args.arm, "model": args.model, "context_steps": int(ctx), "stride": int(args.stride),
            "windows": int(len(rows)), "sensors": int(n_sensors), "groups": len(groups), "largest_group": int(largest),
            "batch_size": int(bs), "seconds": round(seconds, 1), "seconds_per_window": round(seconds / max(len(rows), 1), 4),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if args.device.startswith("cuda") else None,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
            "first_target_rows": [int(rows[0]), int(rows[-1])], "torch": torch.__version__}
    if timing:   # a timing run reads the cost only: no error is stored or printed, so the lines stay blind
        (out / "timing.json").write_text(json.dumps(info, indent=2))
    else:
        info["mae"] = float(sums.sum(dtype=np.float64) / max(int(counts.sum(dtype=np.int64)), 1))
        info["mae_per_step"] = (step_sums / np.maximum(step_counts, 1)).round(5).tolist()
        np.savez_compressed(out / "cells.tmp.npz", sums=sums, counts=counts, step_sums=step_sums, step_counts=step_counts,
                            first_target_rows=rows)
        (out / "cells.tmp.npz").replace(final)
        (out / "arm.json").write_text(json.dumps(info, indent=2))
        partial.unlink(missing_ok=True)
    print(json.dumps(info), flush=True)
    return 0


# ---- the table ----------------------------------------------------------------------------------------------------------------
def _mae(c) -> float:
    return float(c["sums"].sum(dtype=np.float64) / max(int(c["counts"].sum(dtype=np.int64)), 1))


def _day_blocks(rows: np.ndarray, dataset: str) -> np.ndarray:
    return rows // (24 * 60 // CITY[dataset]["step_min"])


def paired_interval(a, b, blocks: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of MAE(a) - MAE(b) from a bootstrap over the days of the test split (a day is one block of windows)."""
    ids = np.unique(blocks)
    per = lambda c: (np.array([c["sums"][blocks == d].sum(dtype=np.float64) for d in ids]),
                     np.array([c["counts"][blocks == d].sum(dtype=np.int64) for d in ids]))
    (sa, ca), (sb, cb) = per(a), per(b)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(draws, len(ids)))
    d = sa[pick].sum(1) / ca[pick].sum(1) - sb[pick].sum(1) / cb[pick].sum(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def city_table(root: Path) -> dict:
    arms = {p.parent.name: np.load(p) for p in sorted((root / "arms").glob("*/cells.npz")) if not p.parent.name.startswith("near_")}
    meta = {p.parent.name: json.loads(p.read_text()) for p in sorted((root / "arms").glob("*/arm.json")) if not p.parent.name.startswith("near_")}
    dataset = next(iter(meta.values()))["dataset"]
    blocks = _day_blocks(next(iter(arms.values()))["first_target_rows"], dataset)
    ginfo = json.loads((root / "data" / "groups.json").read_text())["arms"]
    res = {"dataset": dataset, "arms": {}, "sizes": {}}
    for name, c in arms.items():
        res["arms"][name] = {"mae": _mae(c), "peak_mem_gb": meta[name]["peak_mem_gb"], "seconds_per_window": meta[name]["seconds_per_window"],
                             "windows": meta[name]["windows"], "gpu": meta[name]["gpu"], **ginfo.get(name, {})}
    for k in SIZES:
        draws = [f"random_k{k}_s{s}" for s in RANDOM_SEEDS]
        if not all(d in arms for d in draws):
            continue
        r = np.array([_mae(arms[d]) for d in draws])
        row = {"random_mean": float(r.mean()), "random_min": float(r.min()), "random_max": float(r.max()), "random_range": float(r.max() - r.min())}
        for rule in RULES:
            name = f"{rule}_k{k}"
            if name not in arms:
                continue
            gain = float(r.mean()) - _mae(arms[name])
            lo, hi = paired_interval(arms[draws[0]], arms[name], blocks)
            row[rule] = {"mae": _mae(arms[name]), "gain_over_random": gain, "passes_line_a": bool(gain > row["random_range"]),
                         "interval_first_draw_minus_rule": [lo, hi]}
            for ref in ("joint", "alone"):
                if ref in arms:
                    row[rule][f"minus_{ref}"] = _mae(arms[name]) - _mae(arms[ref])
        res["sizes"][str(k)] = row
    if "joint" in arms and "alone" in arms:                                  # line H, and the cost of a smaller group against joint
        res["alone_minus_joint"] = {"diff": _mae(arms["alone"]) - _mae(arms["joint"]),
                                    "interval": list(paired_interval(arms["alone"], arms["joint"], blocks))}
        res["minus_joint"] = {n: {"diff": _mae(arms[n]) - _mae(arms["joint"]), "interval": list(paired_interval(arms[n], arms["joint"], blocks))}
                              for n in arms if n not in ("joint", "alone")}
    if "joint" in meta:                                                      # line R reads these steps
        res["joint_mae_per_step"] = meta["joint"]["mae_per_step"]
    return res


def near_table(root: Path) -> dict | None:
    """The near arms of one root against the stored arms, on the windows that the near arms have (a subset of the stored ones)."""
    near = {p.parent.name: np.load(p) for p in sorted((root / "arms").glob("near_*/cells.npz"))}
    if not near:
        return None
    meta = {n: json.loads((root / "arms" / n / "arm.json").read_text()) for n in near}
    dataset = next(iter(meta.values()))["dataset"]
    rows = next(iter(near.values()))["first_target_rows"]
    assert all(np.array_equal(c["first_target_rows"], rows) for c in near.values())

    def cut(name: str):
        c = np.load(root / "arms" / name / "cells.npz")
        idx = np.searchsorted(c["first_target_rows"], rows)
        assert np.array_equal(c["first_target_rows"][idx], rows), name
        return {"sums": c["sums"][idx], "counts": c["counts"][idx]}

    refs = ["alone", "joint"] + [f"random_k{NEAR_SIZE}_s{s}" for s in RANDOM_SEEDS] + [f"{r}_k{NEAR_SIZE}" for r in RULES]
    arms = {**{n: cut(n) for n in refs if (root / "arms" / n / "cells.npz").exists()}, **near}
    blocks = _day_blocks(rows, dataset)
    draws = [f"near_random_k{NEAR_SIZE}_s{s}" for s in RANDOM_SEEDS]
    r = np.array([_mae(arms[d]) for d in draws])
    res = {"dataset": dataset, "windows": int(len(rows)), "mae": {n: _mae(c) for n, c in arms.items()},
           "cost": {n: {"seconds_per_window": meta[n]["seconds_per_window"], "peak_mem_gb": meta[n]["peak_mem_gb"], "gpu": meta[n]["gpu"]} for n in near},
           "near_random_mean": float(r.mean()), "near_random_range": float(r.max() - r.min()), "rules": {}}
    for rule in RULES:
        name = f"near_{rule}_k{NEAR_SIZE}"
        if name not in arms:
            continue
        row = {"mae": _mae(arms[name]), "gain_over_near_random": float(r.mean()) - _mae(arms[name])}
        for label, other in (("near_random_first_draw", draws[0]), ("partition_of_the_rule", f"{rule}_k{NEAR_SIZE}"), ("joint", "joint"), ("alone", "alone")):
            row[f"minus_{label}"] = {"diff": _mae(arms[name]) - _mae(arms[other]), "interval": list(paired_interval(arms[name], arms[other], blocks))}
        res["rules"][rule] = row
    res["near_random_first_draw_minus_partition_random_first_draw"] = {
        "diff": _mae(arms[draws[0]]) - _mae(arms[f"random_k{NEAR_SIZE}_s0"]),
        "interval": list(paired_interval(arms[draws[0]], arms[f"random_k{NEAR_SIZE}_s0"], blocks))}
    return res


def near_lines(c: dict) -> list[str]:
    f = lambda d: f"{d['diff']:+.4f} ({d['interval'][0]:+.4f} to {d['interval'][1]:+.4f})"
    lines = [f"### {c['dataset']}: one group per target sensor, k = {NEAR_SIZE}, {c['windows']} windows", "",
             "MAE on these windows. A difference is given with its 95 % interval over days.", "", "| Arm | MAE |", "|---|---|"]
    lines += [f"| `{n}` | {m:.4f} |" for n, m in c["mae"].items()]
    lines += ["", f"Random companions: mean {c['near_random_mean']:.4f}, range {c['near_random_range']:.4f}.", "",
              "| Rule | MAE | Gain over random companions | Rule minus first random draw | Rule minus its partition | Rule minus joint | Rule minus alone |",
              "|---|---|---|---|---|---|---|"]
    for rule, r in c["rules"].items():
        lines.append(f"| {rule} | {r['mae']:.4f} | {r['gain_over_near_random']:+.4f} | {f(r['minus_near_random_first_draw'])} | "
                     f"{f(r['minus_partition_of_the_rule'])} | {f(r['minus_joint'])} | {f(r['minus_alone'])} |")
    lines += ["", f"Random companions minus random partition (first draws): {f(c['near_random_first_draw_minus_partition_random_first_draw'])}.", "",
              "| Arm | Seconds per window | Peak memory (GB) | GPU |", "|---|---|---|---|"]
    lines += [f"| `{n}` | {v['seconds_per_window']} | {v['peak_mem_gb']} | {v['gpu']} |" for n, v in c["cost"].items()]
    return lines + [""]


def cmd_table(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cities = [city_table(Path(r)) for r in args.roots]
    nears = [t for t in (near_table(Path(r)) for r in args.roots) if t]
    (out / "seriesgroup.json").write_text(json.dumps(cities + nears, indent=2))
    lines = ["# seriesgroup: MAE of frozen Chronos-2 by the group that each sensor is read with", "",
             "Test windows of fmroute at the stride of each root, h = 12, mean of 12 steps, raw unit, zero mask.", ""]
    for c in cities:
        lines += [f"## {c['dataset']}", "", "| Arm | Groups | Largest group | MAE | Peak memory (GB) | Seconds per window | GPU |", "|---|---|---|---|---|---|---|"]
        for name in [n for n in arm_names() if n in c["arms"]]:
            a = c["arms"][name]
            lines.append(f"| `{name}` | {a.get('groups', '')} | {a.get('largest', '')} | {a['mae']:.4f} | {a['peak_mem_gb']} | {a['seconds_per_window']} | {a['gpu']} |")
        lines += ["", "| k | Random: mean (min to max) | Range | Rule | MAE | Gain over random | Line A | 95 % interval, first draw minus rule | Rule minus joint | Rule minus alone |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k, row in c["sizes"].items():
            for rule in RULES:
                if rule not in row:
                    continue
                r = row[rule]
                lines.append(f"| {k} | {row['random_mean']:.4f} ({row['random_min']:.4f} to {row['random_max']:.4f}) | {row['random_range']:.4f} | {rule} | "
                             f"{r['mae']:.4f} | {r['gain_over_random']:+.4f} | {'pass' if r['passes_line_a'] else 'fail'} | "
                             f"{r['interval_first_draw_minus_rule'][0]:+.4f} to {r['interval_first_draw_minus_rule'][1]:+.4f} | "
                             f"{r.get('minus_joint', float('nan')):+.4f} | {r.get('minus_alone', float('nan')):+.4f} |")
        if "alone_minus_joint" in c:
            h = c["alone_minus_joint"]
            lines += ["", f"`alone` minus `joint`: {h['diff']:+.4f} (95 % interval over days {h['interval'][0]:+.4f} to {h['interval'][1]:+.4f}).", "",
                      "| Arm | Arm minus joint | 95 % interval over days |", "|---|---|---|"]
            lines += [f"| `{n}` | {c['minus_joint'][n]['diff']:+.4f} | {c['minus_joint'][n]['interval'][0]:+.4f} to {c['minus_joint'][n]['interval'][1]:+.4f} |"
                      for n in arm_names() if n in c["minus_joint"]]
        if "joint_mae_per_step" in c:
            s = c["joint_mae_per_step"]
            lines += ["", f"`joint`, MAE at steps 3, 6 and 12: {s[2]:.3f}, {s[5]:.3f}, {s[11]:.3f}."]
        lines.append("")
    for t in nears:
        lines += near_lines(t)
    (out / "SERIESGROUP.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("groups"); p.add_argument("--dataset", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("run"); p.add_argument("--dataset", required=True); p.add_argument("--root", required=True)
    p.add_argument("--arm", required=True, choices=arm_names() + near_names()); p.add_argument("--stride", type=int, default=8)
    p.add_argument("--timing", type=int, default=0, help="a cost run on this many windows; no error is stored")
    p.add_argument("--model", default="amazon/chronos-2"); p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=None)
    p = sub.add_parser("near"); p.add_argument("--dataset", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("table"); p.add_argument("--roots", nargs="+", required=True); p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"groups": cmd_groups, "near": cmd_near, "run": cmd_run, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
