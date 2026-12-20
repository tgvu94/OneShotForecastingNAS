"""fmyearly, Sections 10 and 11: STID re-fit each year with the protocol of Online-AN, with 12, 288 or 2,016 input steps;
with --history each epoch also passes over all windows of the earlier years.

    python -m pilot.fmyearly_stid check                                              (a GPU; K1 and the seconds per epoch)
    python -m pilot.fmyearly_stid stream --district pems05 --length 2016 --seed 47 [--history]   (a GPU; resumes at the next year)
    python -m pilot.fmyearly_stid table [--history]

Plan: Survey/experiments/fmyearly-plan.md, Sections 10 and 11.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from pilot import fmyearly as fy

LENGTHS = (12, 288, 2016)
H, TOD, DIM = fy.H, 288, 32
LR, WEIGHT_DECAY, BATCH, EPOCHS, PATIENCE, EVAL_BATCH = 2e-3, 1e-4, 32, 100, 5, 64
CHECK_TOLERANCE = 1e-6


def stid(n: int, length: int):
    import torch
    from torch import nn

    class STID(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Parameter(torch.empty(n, DIM)); nn.init.xavier_uniform_(self.node)
            self.tod = nn.Parameter(torch.empty(TOD, DIM)); nn.init.xavier_uniform_(self.tod)
            self.dow = nn.Parameter(torch.empty(7, DIM)); nn.init.xavier_uniform_(self.dow)
            self.series = nn.Linear(3 * length, DIM)
            hidden = 4 * DIM
            self.layers = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.15), nn.Linear(hidden, hidden))
                                        for _ in range(3))
            self.regression = nn.Linear(hidden, H)

        def forward(self, x, tod, dow, rows=None):          # x [B, L, N]; tod, dow [B, L]; rows: the node rows of the N sensors
            B, L, N = x.shape
            node = self.node if rows is None else self.node[rows]
            chan = torch.stack([x, (tod.float() / TOD)[..., None].expand(B, L, N), (dow.float() / 7)[..., None].expand(B, L, N)], -1)
            h = self.series(chan.permute(0, 2, 1, 3).reshape(B, N, L * 3))
            h = torch.cat([h, node[None].expand(B, N, -1), self.tod[tod[:, -1]][:, None].expand(B, N, -1),
                           self.dow[dow[:, -1]][:, None].expand(B, N, -1)], -1)
            for layer in self.layers:
                h = h + layer(h)
            return self.regression(h)                       # [B, N, 12], normalised

    return STID()


class Year:
    """One task of the release on the device: the forward-filled input x, the raw target y, its mask, the clock."""

    def __init__(self, data, dev):
        import torch
        self.dev, self.rows = dev, None
        self.mean, self.std = float(data["metadata"]["scaler_mean"]), float(data["metadata"]["scaler_std"])
        self.x = torch.from_numpy(np.ascontiguousarray(data["x"], dtype=np.float32)).to(dev)
        self.y = torch.from_numpy(np.ascontiguousarray(data["y"], dtype=np.float32)).to(dev)
        self.m = torch.from_numpy(np.ascontiguousarray(data["observed"])).to(dev)
        ts = data["timestamps"].astype(np.int64)
        self.tod = torch.from_numpy((ts // 300) % TOD).to(dev)
        self.dow = torch.from_numpy((ts // 86400 + 3) % 7).to(dev)

    def batch(self, origins, length: int):
        import torch
        o = torch.as_tensor(origins, device=self.dev)
        back = o[:, None] + torch.arange(-length + 1, 1, device=self.dev)
        ahead = o[:, None] + torch.arange(1, H + 1, device=self.dev)
        return self.x[back], self.tod[back], self.dow[back], self.y[ahead].transpose(1, 2), self.m[ahead].transpose(1, 2)

    def forecast(self, net, x, tod, dow):
        return net(x, tod, dow, self.rows) * self.std + self.mean


def validation_mae(net, year: Year, origins, length: int):
    """The release metric on the GPU: pooled over all origins, all sensors and the 12 leads, accepted targets only."""
    import torch
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(origins), EVAL_BATCH):
            x, tod, dow, y, m = year.batch(origins[i:i + EVAL_BATCH], length)
            p = year.forecast(net, x, tod, dow)
            total += float((p.double() - y.double()).abs()[m].sum())
            count += int(m.sum())
    return total / count if count else None


def forecast(net, year: Year, origins, length: int) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(origins), EVAL_BATCH):
            x, tod, dow, _, _ = year.batch(origins[i:i + EVAL_BATCH], length)
            out.append(year.forecast(net, x, tod, dow).cpu().numpy())
    return np.concatenate(out)


def train_year(net, year: Year, train, val, length: int, rng, earlier=()):
    """earlier: Year objects of the earlier years, with their rows and origins; a batch holds windows of one year."""
    import torch
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, best_state, stale, history = float("inf"), None, 0, []
    for _ in range(EPOCHS):
        net.train()
        order = rng.permutation(train)
        batches = [(year, order[i:i + BATCH]) for i in range(0, len(order), BATCH)]
        if earlier:
            for past in earlier:
                o = rng.permutation(past.origins)
                batches += [(past, o[i:i + BATCH]) for i in range(0, len(o), BATCH)]
            batches = [batches[k] for k in rng.permutation(len(batches))]
        for task, o in batches:
            x, tod, dow, y, m = task.batch(o, length)
            if not bool(m.any()):
                continue
            loss = (task.forecast(net, x, tod, dow) - y).abs()[m].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        score = validation_mae(net, year, val, length)
        history.append(score)
        if score is not None and score < best:
            best, best_state, stale = score, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    if best_state is None:
        raise ValueError("no accepted validation target in the year")
    net.load_state_dict(best_state)
    return best, history


def origins_of(data, length: int):
    D = fy.release()[0]
    train = D.split_origins(data, "train")
    return train[train >= length - 1], D.split_origins(data, "val"), D.split_origins(data, "test")


def start_state(saved, ids: list):
    """The weights of the year before; the node row of each sensor from the bank, or the mean row of the year before."""
    import torch
    prev = saved["model"]
    fill = prev["node"].mean(0)
    state = {k: v for k, v in prev.items() if k != "node"}
    state["node"] = torch.stack([saved["bank"].get(i, fill) for i in ids])
    return state


def grown_state(saved, n: int):
    """The weights of the year before; the table grows by the sensors first seen, each with the mean row of the sensors of the year before."""
    import torch
    state = dict(saved["model"])
    pos = {i: k for k, i in enumerate(saved["known"])}
    fill = state["node"][[pos[i] for i in saved["previous"]]].mean(0)
    state["node"] = torch.cat([state["node"], fill.expand(n - len(saved["known"]), -1)])
    return state


def earlier_task(data, ids: list, known: list, length: int, dev) -> Year:
    import torch
    task = Year(data, dev)
    pos = {i: k for k, i in enumerate(known)}
    task.rows = torch.as_tensor([pos[i] for i in ids], device=dev)
    task.origins = np.arange(length - 1, data["x"].shape[0] - H)
    return task


def stream_dir(district: str, length: int, seed: int, history: bool = False) -> Path:
    return fy.ROOT / f"{district}_h12" / ("stid_history" if history else "stid") / f"in{length}_s{seed}"


def cmd_stream(args) -> int:
    import torch
    dev = fy.device()
    out = stream_dir(args.district, args.length, args.seed, args.history)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    rows = json.loads(path.read_text())["years"] if path.exists() else []
    saved = torch.load(out / f"state_{rows[-1]['year']}.pt", map_location="cpu", weights_only=True) if rows else None
    done, new, past = {r["year"] for r in rows}, 0, []
    for year, data, cohorts in fy.tasks(args.district):
        ids = data["sensor_ids"].tolist()
        if year in done:
            if args.history:
                past.append(earlier_task(data, ids, saved["known"], args.length, dev))
            continue
        if args.years is not None and new >= args.years:
            break
        t0 = time.time()
        torch.manual_seed(args.seed * 10000 + year)
        rng = np.random.default_rng(args.seed * 10000 + year)
        if args.history:
            known = list(saved["known"]) if saved is not None else []
            seen = set(known)
            known += [i for i in ids if i not in seen]
            net = stid(len(known), args.length)
            if saved is not None:
                net.load_state_dict(grown_state(saved, len(known)))
        else:
            net = stid(len(ids), args.length)
            if saved is not None:
                net.load_state_dict(start_state(saved, ids))
        net = net.to(dev)
        task = Year(data, dev)
        if args.history:
            pos = {i: k for k, i in enumerate(known)}
            task.rows = torch.as_tensor([pos[i] for i in ids], device=dev)
        train, val, test = origins_of(data, args.length)
        best, history = train_year(net, task, train, val, args.length, rng, past)
        trained = time.time() - t0
        pred = forecast(net, task, test, args.length)
        score = fy.Score(cohorts)
        score.add(pred, *fy.targets(data, test))
        model = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if args.history:
            saved = {"year": year, "model": model, "known": known, "previous": ids}
        else:
            bank = dict(saved["bank"]) if saved is not None else {}
            bank.update({i: model["node"][j].clone() for j, i in enumerate(ids)})
            saved = {"year": year, "model": model, "bank": bank}
        torch.save(saved, out / f"state_{year}.pt")
        rows.append({"year": year, "sensors": len(ids), "origins": {"train": len(train), "val": len(val), "test": len(test)},
                     "epochs": len(history), "best_epoch": int(np.nanargmin([np.inf if v is None else v for v in history])) + 1,
                     "validation_MAE": best, "history": history, "train_seconds": trained, "seconds": time.time() - t0,
                     "earlier years": len(past), "earlier windows": int(sum(len(p.origins) for p in past)), "metrics": score.result()})
        method = "STID, protocol of Online-AN" + (", all windows of the earlier years in each epoch" if args.history else "")
        path.write_text(json.dumps({"method": method, "input steps": args.length, "seed": args.seed, "years": rows}, indent=1))
        for old in out.glob("state_*.pt"):
            if old.name != f"state_{year}.pt":
                old.unlink()
        if args.history:
            past.append(earlier_task(data, ids, known, args.length, dev))
        new += 1
        print(args.district, "history" if args.history else "", f"in{args.length}", f"s{args.seed}", year, f"n {len(ids)}", f"epochs {len(history)}",
              f"val {best:.3f}", f"test {score.result()['cohorts']['all']['overall']['MAE']:.3f}", f"{time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_check(args) -> int:
    """K1 at the largest year of each district, with an untrained STID; and the seconds of one epoch at each input length."""
    import torch
    dev = fy.device()
    out = fy.ROOT / "compare" / "stid_check.json"
    res = {}
    for district in fy.YEARS:
        stream = list(fy.tasks(district))
        year, data, cohorts = stream[int(np.argmax([d["x"].shape[1] for _, d, _ in stream]))]
        task = Year(data, dev)
        for length in LENGTHS:
            torch.manual_seed(0)
            net = stid(data["x"].shape[1], length).to(dev).eval()
            train, val, _ = origins_of(data, length)
            ours = validation_mae(net, task, val, length)
            score = fy.Score({"all": cohorts["all"]})
            score.add(forecast(net, task, val, length), *fy.targets(data, val))
            theirs = score.result()["cohorts"]["all"]["overall"]["MAE"]
            fy.sync()
            t0 = time.time()
            opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            net.train()
            order = np.random.default_rng(0).permutation(train)
            for i in range(0, len(order), BATCH):
                x, tod, dow, y, m = task.batch(order[i:i + BATCH], length)
                if not bool(m.any()):
                    continue
                loss = (task.forecast(net, x, tod, dow) - y).abs()[m].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            fy.sync()
            res[f"{district} {year} n{data['x'].shape[1]} in{length}"] = {
                "K1 relative gap": abs(ours / theirs - 1), "K1 pass": abs(ours / theirs - 1) < CHECK_TOLERANCE,
                "seconds of one epoch": time.time() - t0, "train origins": len(train)}
            print(district, year, length, json.dumps(res[f"{district} {year} n{data['x'].shape[1]} in{length}"]), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return 0 if all(v["K1 pass"] for v in res.values()) else 1


# ------------------------------------------------------------------------------------------------------------- the table
def read_stid(district: str, history: bool = False) -> dict:
    """{arm: {"seeds": {seed: {cohort: {year: MAE}}}, "val": {seed: {year: MAE}}, "seconds": [...], "last": [...]}}; only complete arms."""
    arms = {}
    for length in LENGTHS:
        seeds, val, seconds, last = {}, {}, [], []
        for s in fy.SEEDS:
            path = stream_dir(district, length, s, history) / "results.json"
            if not path.exists():
                continue
            rows = json.loads(path.read_text())["years"]
            if len(rows) != len(fy.YEARS[district]):
                continue
            seeds[s], val[s] = fy.yearly(rows), {r["year"]: r["validation_MAE"] for r in rows}
            seconds.append(sum(r["seconds"] for r in rows))
            last.append(rows[-1]["seconds"])
        if len(seeds) == len(fy.SEEDS):
            arms[f"{'SH' if history else 'SO'}{length}"] = {"seeds": seeds, "val": val, "seconds": seconds, "last": last}
    return arms


def cmd_table(args) -> int:
    lines, record = [
        "# fmyearly, Section 10: the frozen model against the yearly re-fit with a long input",
        "",
        "Plan: Survey/experiments/fmyearly-plan.md, Section 10. The equal-year MAE of the release (12 leads pooled, accepted targets).",
        f"SO<L>: STID with L input steps, the protocol of Online-AN, the mean of seeds {fy.SEEDS[0]} to {fy.SEEDS[-1]} (sample SD in brackets).",
        f"OAN: Online-AN of the release, our runs. Z3: {fy.MODEL}, no training, {fy.CONTEXT // 288} days of context.",
        ""], {}
    for district in fy.YEARS:
        base, stid_arms = fy.read_arms(district), read_stid(district)
        arms = {**{k: base[k] for k in ("Z3", "Online-AN") if k in base}, **stid_arms}
        rec, lines_d = {}, {}
        lines += [f"## {district.upper()}", "", "| Arm | Cohort | " + " | ".join(fy.PERIODS) + " | Validation, full |", "|---|---|" + "---|" * (len(fy.PERIODS) + 1)]
        val_mean = {}
        for name, arm in stid_arms.items():
            val_mean[name] = statistics.mean(fy.equal_year(v, "full") for v in arm["val"].values())
        for name, arm in arms.items():
            for cohort in ("all", "new_to_previous"):
                cells = []
                for period in fy.PERIODS:
                    m, sd = fy.summary(arm, cohort, period)
                    rec[f"{name} {cohort} {period}"] = m
                    rec[f"{name} {cohort} {period} SD"] = sd
                    cells.append("" if m is None else f"{m:.3f}" + (f" ({sd:.3f})" if sd is not None else ""))
                v = f"{val_mean[name]:.3f}" if name in val_mean and cohort == "all" else ""
                lines.append(f"| {name} | {cohort} | " + " | ".join(cells) + f" | {v} |")
        lines.append("")
        if len(stid_arms) == len(LENGTHS) and "Z3" in arms and "Online-AN" in arms:
            chosen = min(val_mean, key=val_mean.get)
            z, s = arms["Z3"]["seeds"][0]["all"], fy.seed_mean_by_year(arms[chosen], "all")
            years = sorted(set(z) & set(s))
            below = sum(z[y] <= s[y] for y in years)
            zf, sf, of = rec["Z3 all full"], rec[f"{chosen} all full"], rec["Online-AN all full"]
            sd = rec[f"{chosen} all full SD"]
            lines_d["S*"] = {"arm": chosen, "validation equal-year MAE": val_mean}
            lines_d["G"] = {"Z3": zf, "S*": sf, "G1": zf <= sf, "years at or below": f"{below} of {len(years)}", "G2": below / len(years) >= fy.YEAR_SHARE,
                            "gap in seed SD of S*": (zf - sf) / sd if sd else None, "relative gap": zf / sf - 1}
            lines_d["D"] = {"share of the gap of line H": (of - sf) / (of - zf), "SO12 minus OAN": rec["SO12 all full"] - of}
            lines_d["N2"] = {"Z3": rec["Z3 new_to_previous full"], "S*": rec[f"{chosen} new_to_previous full"],
                             "Z3 at or below": rec["Z3 new_to_previous full"] <= rec[f"{chosen} new_to_previous full"]}
            lines_d["L2"] = {"Z3": rec["Z3 all 2018-2025"], "S*": rec[f"{chosen} all 2018-2025"],
                             "same state": (rec["Z3 all 2018-2025"] <= rec[f"{chosen} all 2018-2025"]) == (zf <= sf)}
            oracle = statistics.mean(min(z[y], s[y]) for y in years)
            lines_d["O2"] = {"room": 1 - oracle / statistics.mean(z[y] for y in years), "years where S* is below Z3": [y for y in years if s[y] < z[y]]}
            lines_d["lowest test MAE, no line"] = min(stid_arms, key=lambda a: rec[f"{a} all full"])
            cols = {"OAN": fy.seed_mean_by_year(arms["Online-AN"], "all"), **{a: fy.seed_mean_by_year(stid_arms[a], "all") for a in stid_arms}}
            sensors = {r["year"]: r["sensors"] for r in json.loads((fy.ROOT / f"{district}_h12" / "zero" / "results.json").read_text())["years"]}
            lines += ["| Year | Sensors | Z3 | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
            for y in years:
                lines.append(f"| {y} | {sensors[y]} | {z[y]:.3f} | " + " | ".join(f"{c[y]:.3f}" for c in cols.values()) + " |")
            lines.append("")
        cost = {name: {"seconds per stream": statistics.mean(a["seconds"])} for name, a in arms.items()}
        lines += ["Lines and cost:", "", "```", json.dumps({"lines": lines_d, "cost": cost}, indent=1), "```", ""]
        record[district] = {"summary": rec, "lines": lines_d, "cost": cost}
    if all("G" in r["lines"] for r in record.values()):
        g1 = [r["lines"]["G"]["G1"] for r in record.values()]
        g2 = [r["lines"]["G"]["G2"] for r in record.values()]
        state = "pass" if all(g1) and all(g2) else "weak pass" if all(g1) and any(g2) else "fail"
        record["G"] = state
        lines += [f"**Line G: {state}.**", ""]
    Path(args.to).parent.mkdir(parents=True, exist_ok=True)
    Path(args.to).write_text("\n".join(lines))
    Path(args.to).with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("\n".join(lines))
    return 0


def relative(a, b):
    return None if a is None or b is None else a / b - 1


def cmd_history_table(args) -> int:
    """Section 11: the lines GH, P, DH, N3, L3 and the oracle O3."""
    lines, record = [
        "# fmyearly, Section 11: the frozen model against the yearly re-fit of STID that also trains on the earlier years",
        "",
        "Plan: Survey/experiments/fmyearly-plan.md, Section 11. The equal-year MAE of the release (12 leads pooled, accepted targets).",
        f"SH<L>: STID with L input steps, the protocol of Online-AN, each epoch also over all windows of the earlier years; SO<L>: the same",
        f"without the earlier years (Section 10). Mean of seeds {fy.SEEDS[0]} to {fy.SEEDS[-1]} (sample SD in brackets). Z3: {fy.MODEL}, no training.",
        ""], {}
    for district in fy.YEARS:
        base, plain, past = fy.read_arms(district), read_stid(district), read_stid(district, history=True)
        arms = {**{k: base[k] for k in ("Z3", "Online-AN") if k in base}, **plain, **past}
        rec, out = {}, {}
        val_mean = {name: statistics.mean(fy.equal_year(v, "full") for v in a["val"].values()) for name, a in {**plain, **past}.items()}
        lines += [f"## {district.upper()}", "", "| Arm | Cohort | " + " | ".join(fy.PERIODS) + " | Validation, full |", "|---|---|" + "---|" * (len(fy.PERIODS) + 1)]
        for name, arm in arms.items():
            for cohort in ("all", "new_to_previous"):
                cells = []
                for period in fy.PERIODS:
                    m, sd = fy.summary(arm, cohort, period)
                    rec[f"{name} {cohort} {period}"], rec[f"{name} {cohort} {period} SD"] = m, sd
                    cells.append("" if m is None else f"{m:.3f}" + (f" ({sd:.3f})" if sd is not None else ""))
                v = f"{val_mean[name]:.3f}" if name in val_mean and cohort == "all" else ""
                lines.append(f"| {name} | {cohort} | " + " | ".join(cells) + f" | {v} |")
        lines.append("")
        if len(past) == len(LENGTHS) and len(plain) == len(LENGTHS) and "Z3" in arms:
            chosen = min(past, key=lambda a: val_mean[a])
            before = min(plain, key=lambda a: val_mean[a])
            z, s = arms["Z3"]["seeds"][0]["all"], fy.seed_mean_by_year(arms[chosen], "all")
            years = sorted(set(z) & set(s))
            below = sum(z[y] <= s[y] for y in years)
            zf, sf, sd = rec["Z3 all full"], rec[f"{chosen} all full"], rec[f"{chosen} all full SD"]
            out["S*_H"] = {"arm": chosen, "validation equal-year MAE": {a: val_mean[a] for a in past}}
            out["GH"] = {"Z3": zf, "S*_H": sf, "GH1": zf <= sf, "years at or below": f"{below} of {len(years)}", "GH2": below / len(years) >= fy.YEAR_SHARE,
                         "gap in seed SD of S*_H": (zf - sf) / sd if sd else None, "relative gap": relative(zf, sf)}
            out["P"] = {"S* of Section 10": before, **{f"{a} against {b} {period}": relative(rec[f"{a} all {period}"], rec[f"{b} all {period}"])
                        for a, b in [(chosen, before)] + [(f"SH{L}", f"SO{L}") for L in LENGTHS] for period in ("full", "2018-2025")}}
            out["DH"] = {f"SH{L} against SH12 {period}": relative(rec[f"SH{L} all {period}"], rec[f"SH12 all {period}"])
                         for L in LENGTHS[1:] for period in ("full", "2018-2025")}
            out["N3"] = {"Z3": rec["Z3 new_to_previous full"], "S*_H": rec[f"{chosen} new_to_previous full"],
                         "Z3 at or below": rec["Z3 new_to_previous full"] <= rec[f"{chosen} new_to_previous full"]}
            out["L3"] = {"Z3": rec["Z3 all 2018-2025"], "S*_H": rec[f"{chosen} all 2018-2025"],
                         "same state": (rec["Z3 all 2018-2025"] <= rec[f"{chosen} all 2018-2025"]) == (zf <= sf)}
            oracle = statistics.mean(min(z[y], s[y]) for y in years)
            out["O3"] = {"room": 1 - oracle / statistics.mean(z[y] for y in years), "years where S*_H is below Z3": [y for y in years if s[y] < z[y]]}
            out["lowest test MAE, no line"] = min(past, key=lambda a: rec[f"{a} all full"])
            cols = {"SO12": fy.seed_mean_by_year(plain["SO12"], "all"), **{a: fy.seed_mean_by_year(past[a], "all") for a in past}}
            sensors = {r["year"]: r["sensors"] for r in json.loads((fy.ROOT / f"{district}_h12" / "zero" / "results.json").read_text())["years"]}
            lines += ["| Year | Sensors | Z3 | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
            for y in years:
                lines.append(f"| {y} | {sensors[y]} | {z[y]:.3f} | " + " | ".join(f"{c[y]:.3f}" for c in cols.values()) + " |")
            lines.append("")
        cost = {name: {"seconds per stream": statistics.mean(a["seconds"]), **({"seconds of the last year": statistics.mean(a["last"])} if "last" in a else {})}
                for name, a in arms.items()}
        lines += ["Lines and cost:", "", "```", json.dumps({"lines": out, "cost": cost}, indent=1), "```", ""]
        record[district] = {"summary": rec, "lines": out, "cost": cost}
    if all("GH" in r["lines"] for r in record.values()):
        g1 = [r["lines"]["GH"]["GH1"] for r in record.values()]
        g2 = [r["lines"]["GH"]["GH2"] for r in record.values()]
        state = "pass" if all(g1) and all(g2) else "weak pass" if all(g1) and any(g2) else "fail"
        record["GH"] = state
        lines += [f"**Line GH: {state}.**", ""]
    Path(args.to).parent.mkdir(parents=True, exist_ok=True)
    Path(args.to).write_text("\n".join(lines))
    Path(args.to).with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("\n".join(lines))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("stream")
    s.add_argument("--district", choices=list(fy.YEARS), required=True)
    s.add_argument("--length", type=int, choices=LENGTHS, required=True)
    s.add_argument("--seed", type=int, choices=fy.SEEDS, required=True)
    s.add_argument("--years", type=int, help="at most this many new years, then stop")
    s.add_argument("--history", action="store_true", help="each epoch also passes over all windows of the earlier years")
    t = sub.add_parser("table")
    t.add_argument("--history", action="store_true")
    t.add_argument("--to")
    args = p.parse_args()
    if args.cmd == "table":
        args.to = args.to or str(fy.ROOT / "compare" / ("HISTORY_RECORD.md" if args.history else "LONG_INPUT_RECORD.md"))
        return (cmd_history_table if args.history else cmd_table)(args)
    return {"check": cmd_check, "stream": cmd_stream}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
