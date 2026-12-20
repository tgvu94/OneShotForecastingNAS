"""fmyearly: a frozen foundation model in place of the yearly re-fit, on the yearly protocol of EvoXXLTraffic.

    python -m pilot.fmyearly prepare --district pems05            (no GPU; the six runs of the release, prepared and checked)
    python -m pilot.fmyearly check                                (a GPU; checks C, B and T of the plan)
    python -m pilot.fmyearly refit --label pems05-s47-Online-AN   (a GPU; the launcher of the release, unchanged)
    python -m pilot.fmyearly zero --district pems05               (a GPU; chronos-3-small, every year, every test origin)
    python -m pilot.fmyearly table --to results/fmyearly/compare/YEARLY_RECORD.md

Plan: Survey/experiments/fmyearly-plan.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

NAS_ROOT = Path(os.environ.get("NAS_ROOT", Path(__file__).resolve().parents[2]))
RELEASE = Path(os.environ.get("EVOXXL_RELEASE", NAS_ROOT / "EvoXXLTraffic"))
DATA_ROOT = Path(os.environ.get("NAS_DATA_ROOT", NAS_ROOT.parent / "all_datasets"))
CACHES = Path(os.environ.get("EVOXXL_CACHES", DATA_ROOT / "evoxxl" / "hf" / "caches"))
ROOT = Path("results/fmyearly")
YEARS = {"pems05": range(2005, 2026), "pems06": range(2005, 2026)}
METHODS, SEEDS = ("Online-AN", "Retrain"), (47, 48, 49)
MODEL, CONTEXT, H, LEADS = "chronos-3-small", 7 * 288, 12, (3, 6, 12)
MAX_SERIES = 1024                     # group attention is dense over the batch, so origins share a forward only while it stays small
CHECK_ORIGINS, BATCH_TOLERANCE, REFERENCE_TOLERANCE = 24, 1e-3, 1e-6
REPRO_TOLERANCE, YEAR_SHARE, ORACLE_ROOM = 0.02, 2 / 3, 0.01
PERIODS = {"full": lambda y: True, "before-2018": lambda y: y < 2018, "2018-2025": lambda y: y >= 2018, "2017": lambda y: y == 2017}


def release():
    if str(RELEASE) not in sys.path:
        sys.path.insert(0, str(RELEASE))
    from benchmark_v2 import data, identity, metrics
    return data, identity, metrics


def labels(district: str) -> list[str]:
    return [f"{district}-s{s}-{m}" for s in SEEDS for m in METHODS]


def run_dir(label: str) -> Path:
    return ROOT / f"{label.split('-')[0]}_h12" / "refit" / label


def tasks(district: str):
    """(year, data, cohorts) in the order of the stream; the cohorts of the release runner."""
    D, I, _ = release()
    previous, seen = None, set()
    for year in YEARS[district]:
        data = D.load_year(CACHES / district / str(year) / "data.npz")
        ids = data["sensor_ids"]
        change = I.transition([] if previous is None else previous, ids, seen)
        new = change["entered_current"] if previous is not None else np.array([], dtype=np.int64)
        yield year, data, {"all": np.arange(len(ids)), "new_to_previous": new}
        previous = ids.tolist()
        seen.update(previous)


class Score:
    """The release metric: pooled sums of the accepted targets of leads 1..h, per cohort."""

    def __init__(self, cohorts: dict):
        _, _, M = release()
        self.cohorts = cohorts
        self.acc = {c: {h: M.MetricAccumulator() for h in LEADS} for c in cohorts}

    def add(self, pred, target, observed):
        """Arrays [B, N, 12]."""
        for c, idx in self.cohorts.items():
            if len(idx):
                for h in LEADS:
                    self.acc[c][h].update(pred[:, idx, :h], target[:, idx, :h], observed[:, idx, :h])

    def result(self) -> dict:
        out = {}
        for c, by_lead in self.acc.items():
            prefixes = {str(h): a.result() for h, a in by_lead.items()}
            out[c] = {"prefixes": prefixes, "overall": prefixes[str(H)], "sensor_count": len(self.cohorts[c])}
        return {"cohorts": out}


def targets(data, origins):
    at = origins[:, None] + np.arange(1, H + 1)
    return data["y"][at].transpose(0, 2, 1), data["observed"][at].transpose(0, 2, 1)


def last_value(data, origins) -> np.ndarray:
    meta = data["metadata"]
    last = meta["scaler_mean"] + meta["scaler_std"] * data["x"][origins].astype(np.float64)
    return np.repeat(last[:, :, None], H, axis=2)


def contexts(raw, origins) -> np.ndarray:
    """[B, N, CONTEXT] from raw [T, N]."""
    at = origins[:, None] + np.arange(-CONTEXT + 1, 1)
    return raw[at].transpose(0, 2, 1)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seasonal(raw, data, origins) -> dict:
    """Training-free references from the same 7 days of context; a missing value falls back to the last value."""
    lead = origins[:, None] + np.arange(1, H + 1)
    last = last_value(data, origins)
    days = np.stack([raw[lead - 288 * d].transpose(0, 2, 1) for d in range(1, 8)])
    base = np.stack([raw[origins - 288 * d][:, :, None] for d in range(1, 8)])
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        out = {"week": days[6], "daymean": np.nanmean(days, axis=0), "delta": last + np.nanmean(days - base, axis=0)}
    return {k: np.where(np.isnan(v), last, v) for k, v in out.items()}


def model():
    from pilot import fmshort
    return fmshort.build(MODEL, True, device())


def forecast(net, data, origins, per_forward: int) -> tuple[np.ndarray, int]:
    """[B, N, 12] point forecasts, and the count of series with no accepted value in their context (they get the last value)."""
    import torch
    n = data["x"].shape[1]
    out, empty = np.empty((len(origins), n, H), dtype=np.float32), 0
    raw = np.where(data["observed"], data["y"], np.nan).astype(np.float32)
    net.eval()
    dev = device()
    with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        for i in range(0, len(origins), per_forward):
            o = origins[i:i + per_forward]
            ctx = contexts(raw, o)
            blank = np.isnan(ctx).all(axis=2)
            x = torch.from_numpy(np.where(blank[:, :, None], 0.0, ctx).reshape(-1, CONTEXT)).to(dev)
            groups = torch.arange(len(o), device=dev).repeat_interleave(n)
            pred = net.point(x, groups).float().cpu().numpy().reshape(len(o), n, H)
            out[i:i + len(o)] = np.where(blank[:, :, None], last_value(data, o), pred)
            empty += int(blank.sum())
    return out, empty


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def per_forward_of(n: int, batched: bool = True) -> int:
    return max(1, MAX_SERIES // n) if batched else 1


# ------------------------------------------------------------------------------------------------------------- commands
def cmd_prepare(args) -> int:
    """The six runs of a district, through prepare_run.py of the release, then its check without a GPU."""
    for label in labels(args.district):
        where = run_dir(label)
        if not where.exists():
            subprocess.run([sys.executable, str(RELEASE / "benchmark_release/prepare_run.py"), "--label", label,
                            "--data-root", str(CACHES), "--output", str(where)], check=True)
        subprocess.run([sys.executable, str(RELEASE / "benchmark_release/formal_run_relocated.py"), "--manifest",
                        str(where / "manifest.json"), "--check-only"], check=True)
    return 0


def cmd_refit(args) -> int:
    where = run_dir(args.label)
    done = where / "results" / f"{args.label}_receipt.json"
    if done.exists() and json.loads(done.read_text()).get("status") == "passed":
        print("done already", args.label)
        return 0
    if (where / "results" / args.label).exists():
        raise SystemExit(f"{where / 'results' / args.label} holds a run that did not pass; move it away before a new run")
    return subprocess.run([sys.executable, str(RELEASE / "benchmark_release/formal_run_relocated.py"), "--manifest",
                           str(where / "manifest.json")]).returncode


def cmd_check(args) -> int:
    """C: the last value through our scorer against the release script.  B: several origins per forward against one.  T: seconds."""
    out = ROOT / "compare" / "check.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for district in YEARS:
        if f"C {district}" not in res:
            ours = {}
            for year, data, cohorts in tasks(district):
                origins = release()[0].split_origins(data, "test")
                score = Score(cohorts)
                score.add(last_value(data, origins), *targets(data, origins))
                ours[year] = {c: {int(h): p["MAE"] for h, p in v["prefixes"].items()} for c, v in score.result()["cohorts"].items()}
            path = ROOT / "compare" / f"release_last_value_{district}.csv"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, str(RELEASE / "benchmark_release/training_free_references.py"), str(CACHES),
                                district, str(YEARS[district][0]), str(YEARS[district][-1]), str(path)], check=True,
                               stdout=subprocess.DEVNULL)
            gap, cells = 0.0, 0
            for r in csv.DictReader(path.open()):
                if r["predictor"] == "last":
                    mine = ours[int(r["year"])]["all" if r["cohort"] == "all" else "new_to_previous"][int(r["horizon"])]
                    gap, cells = max(gap, abs(mine / float(r["MAE"]) - 1)), cells + 1
            published = {}
            for r in csv.DictReader((RELEASE / "benchmark_release/results/training_free_references.csv").open()):
                if r["district"] == district.upper() and r["reference"] == "last_value":
                    vals = [ours[y][r["cohort"]][int(r["horizon"])] for y in ours]
                    vals = [v for v in vals if v is not None]
                    published[f'{r["cohort"]} {r["horizon"]}'] = {"ours": statistics.mean(vals), "published": float(r["MAE"]), "years": len(vals)}
                    gap = max(gap, abs(statistics.mean(vals) / float(r["MAE"]) - 1))
            res[f"C {district}"] = {"largest relative gap": gap, "cells": cells, "published equal-year": published,
                                    "pass": gap < REFERENCE_TOLERANCE}
            print("C", district, res[f"C {district}"], flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1))
    net = model()
    for district in YEARS:
        if f"B {district}" in res:
            continue
        stream = list(tasks(district))
        sizes = [d["x"].shape[1] for _, d, _ in stream]
        large = stream[int(np.argmax(sizes))]
        small = min((s for s in stream if 8 * s[1]["x"].shape[1] <= MAX_SERIES), key=lambda s: abs(s[1]["x"].shape[1] - 100))
        timing = {}
        for tag, (year, data, cohorts) in (("largest", large), ("batched", small)):
            test = release()[0].split_origins(data, "test")
            origins = test[np.linspace(0, len(test) - 1, CHECK_ORIGINS).astype(int)]
            maes = {}
            for batched in (False, True):
                sync()
                t0 = time.time()
                pred, _ = forecast(net, data, origins, per_forward_of(data["x"].shape[1], batched))
                sync()
                score = Score(cohorts)
                score.add(pred, *targets(data, origins))
                maes[batched] = score.result()["cohorts"]["all"]["overall"]["MAE"]
                timing[f"{tag} {year} n{data['x'].shape[1]} {'batched' if batched else 'single'} seconds per origin"] = (time.time() - t0) / len(origins)
            timing[f"{tag} relative MAE gap"] = abs(maes[True] / maes[False] - 1)
        n_series = sum(len(release()[0].split_origins(d, "test")) * d["x"].shape[1] for _, d, _ in stream)
        rate = large[1]["x"].shape[1] / timing[f"largest {large[0]} n{large[1]['x'].shape[1]} single seconds per origin"]
        res[f"B {district}"] = {**timing, "pass": timing["batched relative MAE gap"] < BATCH_TOLERANCE,
                                "series to forecast": n_series, "hours at the rate of the largest year": n_series / rate / 3600}
        print("B and T", district, json.dumps(res[f"B {district}"]), flush=True)
        out.write_text(json.dumps(res, indent=1))
    return 0


def cmd_zero(args) -> int:
    """chronos-3-small on every test origin of every year; a finished year is kept."""
    check = json.loads((ROOT / "compare" / "check.json").read_text())
    batched = bool(check.get(f"B {args.district}", {}).get("pass"))
    path = ROOT / f"{args.district}_h12" / "zero" / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text())["years"] if path.exists() else []
    done = {r["year"] for r in rows}
    net = None
    for year, data, cohorts in tasks(args.district):
        if year in done:
            continue
        net = net or model()
        t0, origins = time.time(), release()[0].split_origins(data, "test")
        pred, empty = forecast(net, data, origins, per_forward_of(data["x"].shape[1], batched))
        score = Score(cohorts)
        score.add(pred, *targets(data, origins))
        rows.append({"year": year, "sensors": int(data["x"].shape[1]), "origins": int(len(origins)), "series with no context": empty,
                     "batched": batched, "seconds": time.time() - t0, "metrics": score.result()})
        path.write_text(json.dumps({"method": MODEL, "context steps": CONTEXT, "years": rows}, indent=1))
        print(args.district, year, f"n {data['x'].shape[1]}", f"MAE {score.result()['cohorts']['all']['overall']['MAE']:.3f}",
              f"{time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_seasonal(args) -> int:
    path = ROOT / f"{args.district}_h12" / "seasonal" / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    for year, data, cohorts in tasks(args.district):
        origins = release()[0].split_origins(data, "test")
        raw = np.where(data["observed"], data["y"], np.nan).astype(np.float64)
        target = targets(data, origins)
        for name, pred in seasonal(raw, data, origins).items():
            score = Score(cohorts)
            score.add(pred, *target)
            rows.setdefault(name, []).append({"year": year, "sensors": int(data["x"].shape[1]), "seconds": 0.0, "metrics": score.result()})
        print(args.district, year, flush=True)
    path.write_text(json.dumps({"context steps": CONTEXT, "methods": rows}, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------------------- the table
def yearly(rows) -> dict:
    """{cohort: {year: MAE}} from rows of the release format; a year with no accepted target is left out."""
    out = {}
    for r in rows:
        for c, v in r["metrics"]["cohorts"].items():
            if c in ("all", "new_to_previous") and v["prefixes"][str(H)]["MAE"] is not None:
                out.setdefault(c, {})[r["year"]] = v["prefixes"][str(H)]["MAE"]
    return out


def equal_year(by_year: dict, period: str):
    vals = [v for y, v in by_year.items() if PERIODS[period](y)]
    return statistics.mean(vals) if vals else None


def read_arms(district: str) -> dict:
    """{arm: {"seeds": {seed: {cohort: {year: MAE}}}, "seconds": [...]}}; an arm with a missing seed is left out."""
    arms = {}
    for m in METHODS:
        seeds, seconds = {}, []
        for s in SEEDS:
            label = f"{district}-s{s}-{m}"
            receipt = run_dir(label) / "results" / f"{label}_receipt.json"
            if not receipt.exists() or json.loads(receipt.read_text()).get("status") != "passed":
                continue
            rows = json.loads((run_dir(label) / "results" / label / "results.json").read_text())["years"]
            seeds[s], seconds = yearly(rows), seconds + [sum(r["seconds"] for r in rows)]
        if len(seeds) == len(SEEDS):
            arms[m] = {"seeds": seeds, "seconds": seconds}
    extra = ROOT / f"{district}_h12" / "seasonal" / "results.json"
    if extra.exists():
        for name, rows in json.loads(extra.read_text())["methods"].items():
            arms[f"SN-{name}"] = {"seeds": {0: yearly(rows)}, "seconds": [0.0]}
    zero = ROOT / f"{district}_h12" / "zero" / "results.json"
    if zero.exists():
        rows = json.loads(zero.read_text())["years"]
        if len(rows) == len(YEARS[district]):
            arms["Z3"] = {"seeds": {0: yearly(rows)}, "seconds": [sum(r["seconds"] for r in rows)],
                          "no context": sum(r["series with no context"] for r in rows)}
    return arms


def summary(arm: dict, cohort: str, period: str):
    vals = [equal_year(v.get(cohort, {}), period) for v in arm["seeds"].values()]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def seed_mean_by_year(arm: dict, cohort: str) -> dict:
    years = set.intersection(*(set(v.get(cohort, {})) for v in arm["seeds"].values()))
    return {y: statistics.mean(v[cohort][y] for v in arm["seeds"].values()) for y in years}


def release_mean(district: str, method: str, cohort: str, period: str):
    for r in csv.DictReader((RELEASE / "benchmark_release/results/summary.csv").open()):
        if (r["district"], r["method"], r["variant"], r["cohort"], r["horizon"], r["metric"], r["period"]) == \
                (district.upper(), method, "main", cohort, str(H), "MAE", period):
            return float(r["mean"])
    return None


def cmd_table(args) -> int:
    lines, record = [
        "# fmyearly: the frozen model against the yearly re-fit",
        "",
        "Plan: Survey/experiments/fmyearly-plan.md. The equal-year MAE of the release (12 leads pooled, accepted targets). OAN: Online-AN; RT: Retrain;",
        f"both with the released code, the mean of seeds {SEEDS[0]} to {SEEDS[-1]} (sample SD in brackets). Z3: {MODEL}, no training, "
        f"{CONTEXT // 288} days of context.",
        ""], {}
    for district in YEARS:
        arms, rec = read_arms(district), {}
        lines += [f"## {district.upper()}", "", "| Arm | Cohort | " + " | ".join(PERIODS) + " | Release, full |", "|---|---|" + "---|" * (len(PERIODS) + 1)]
        for name, arm in arms.items():
            for cohort in ("all", "new_to_previous"):
                cells = []
                for period in PERIODS:
                    m, sd = summary(arm, cohort, period)
                    rec[f"{name} {cohort} {period}"] = m
                    cells.append("" if m is None else f"{m:.3f}" + (f" ({sd:.3f})" if sd is not None else ""))
                ref = release_mean(district, name, cohort, "full") if name in METHODS else None
                lines.append(f"| {name} | {cohort} | " + " | ".join(cells) + f" | {'' if ref is None else f'{ref:.3f}'} |")
        lines.append("")
        verdicts = {}
        for m in METHODS:
            if m in arms:
                ours, ref = rec[f"{m} all full"], release_mean(district, m, "all", "full")
                verdicts[f"R {m}"] = {"ours": ours, "release": ref, "gap": ours / ref - 1, "pass": abs(ours / ref - 1) <= REPRO_TOLERANCE}
        if "Z3" in arms and "Online-AN" in arms:
            z, oan = arms["Z3"]["seeds"][0]["all"], seed_mean_by_year(arms["Online-AN"], "all")
            years = sorted(set(z) & set(oan))
            share = sum(z[y] <= oan[y] for y in years) / len(years)
            sd = summary(arms["Online-AN"], "all", "full")[1]
            verdicts["H"] = {"Z3": rec["Z3 all full"], "OAN": rec["Online-AN all full"], "H1": rec["Z3 all full"] <= rec["Online-AN all full"],
                             "years at or below": f"{sum(z[y] <= oan[y] for y in years)} of {len(years)}", "H2": share >= YEAR_SHARE,
                             "gap in seed SD of OAN": (rec["Z3 all full"] - rec["Online-AN all full"]) / sd if sd else None}
            verdicts["N"] = {"Z3": rec["Z3 new_to_previous full"], "OAN": rec["Online-AN new_to_previous full"],
                             "pass": rec["Z3 new_to_previous full"] <= rec["Online-AN new_to_previous full"]}
            verdicts["L"] = {"Z3": rec["Z3 all 2018-2025"], "OAN": rec["Online-AN all 2018-2025"],
                             "same state": (rec["Z3 all 2018-2025"] <= rec["Online-AN all 2018-2025"]) == verdicts["H"]["H1"]}
            oracle = statistics.mean(min(z[y], oan[y]) for y in years)
            verdicts["O"] = {"room": 1 - oracle / statistics.mean(z[y] for y in years)}
            others = {"RT": "Retrain", **{n: n for n in arms if n.startswith("SN-")}}
            cols = {k: seed_mean_by_year(arms[v], "all") for k, v in others.items() if v in arms}
            per_year = ["| Year | Sensors | Z3 | OAN | " + " | ".join(cols) + " |", "|---|---|---|---|" + "---|" * len(cols)]
            sensors = {r["year"]: r["sensors"] for r in json.loads((ROOT / f"{district}_h12" / "zero" / "results.json").read_text())["years"]}
            for y in years:
                per_year.append(f"| {y} | {sensors[y]} | {z[y]:.3f} | {oan[y]:.3f} | " + " | ".join(f"{c.get(y, float('nan')):.3f}" for c in cols.values()) + " |")
            lines += per_year + [""]
        cost = {name: {"seconds per stream": statistics.mean(a["seconds"]), **({"series with no context": a["no context"]} if "no context" in a else {})}
                for name, a in arms.items()}
        lines += ["Lines and cost:", "", "```", json.dumps({"lines": verdicts, "cost": cost}, indent=1), "```", ""]
        record[district] = {"summary": rec, "lines": verdicts, "cost": cost}
    if len(record) == len(YEARS) and all("H" in r["lines"] for r in record.values()):
        h1 = [r["lines"]["H"]["H1"] for r in record.values()]
        h2 = [r["lines"]["H"]["H2"] for r in record.values()]
        state = "pass" if all(h1) and all(h2) else "weak pass" if all(h1) and any(h2) else "fail"
        record["H"] = state
        lines += [f"**Line H: {state}.**", ""]
    Path(args.to).parent.mkdir(parents=True, exist_ok=True)
    Path(args.to).write_text("\n".join(lines))
    Path(args.to).with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("\n".join(lines))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").add_argument("--district", choices=list(YEARS), required=True)
    sub.add_parser("check")
    sub.add_parser("refit").add_argument("--label", required=True)
    sub.add_parser("zero").add_argument("--district", choices=list(YEARS), required=True)
    sub.add_parser("seasonal").add_argument("--district", choices=list(YEARS), required=True)
    sub.add_parser("table").add_argument("--to", default=str(ROOT / "compare" / "YEARLY_RECORD.md"))
    args = p.parse_args()
    return {"prepare": cmd_prepare, "check": cmd_check, "refit": cmd_refit, "zero": cmd_zero, "seasonal": cmd_seasonal, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
