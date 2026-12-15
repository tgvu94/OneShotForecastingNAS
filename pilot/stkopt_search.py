"""The search of STKOpt [hong2025stkopt]: HYPERBAND over the knowledge space with the KDE generator (pilot.stkopt_space), each
evaluation one training of STMeta in a subprocess (pilot.stkopt_eval).  Survey/experiments/stkopt-plan.md, Sections 3.2 and 4.

  python -m pilot.stkopt_search run  --root results/stkopt/metrla_h1 --city metrla --arm scratch [--seed 0]
         [--brackets 4,3] [--seconds-cap 30000] [--stop-after 27000] [--prior DIR ...] [--dry]
  python -m pilot.stkopt_search best --root results/stkopt/metrla_h1 --arm scratch

Resume: every evaluation writes <root>/search/<arm>/evals/<tag>.json; the driver replays the schedule from the start and skips a
tag that has a file.  The configurations of a bracket are drawn at its start from a generator seeded by (arm, seed, bracket,
slot), with the observations of the earlier brackets only, so a replay draws the same configurations; the driver checks this.
--stop-after ends the job cleanly before the 8 h limit, and --hard-limit stops before a training that is expected to pass it; the next job continues.  --seconds-cap ends the search when the summed
seconds of its evaluations pass the cap (the arm W of plan Section 4).  --prior names the eval folders of other cities (arm W).
--transfer meta reads one prior folder with the task kernel of meta-learning TPE (control A of plan Section 8): the first N_INIT slots
of the first bracket are the best configurations of the source (Algorithm 2 of [watanabe2023metatpe]).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

from pilot import stkopt_space as sp

N_INIT = 5


def read_evals(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def prior_pairs(folders, gen):
    """(cfg, rank) pairs from the searches of other cities: per city, the evaluations at the largest budget with enough
    observations, ranked by validation RMSE inside the city."""
    pairs = []
    for folder in folders or []:
        obs = [(e["cfg"], e["val_rmse"], e["epochs"]) for e in read_evals(folder)]
        budget, rows = gen.model_budget(obs)
        if rows is None:
            continue
        rows.sort(key=lambda r: r[1])
        n = len(rows)
        pairs += [(sp.canonical(c), i / max(n - 1, 1)) for i, (c, _) in enumerate(rows)]
    return pairs


def evaluate(root, arm, tag, city, cfg, epochs, seed, dry):
    out = os.path.join(root, "search", arm, "evals", tag + ".json")
    if os.path.exists(out):
        with open(out) as f:
            res = json.load(f)
        if sp.key(res["cfg"]) != sp.key(cfg):
            raise SystemExit(f"replay mismatch at {tag}: stored {res['cfg']} drawn {cfg}")
        return res, False
    if dry:
        return None, True
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [sys.executable, "-m", "pilot.stkopt_eval", "one", "--city", city, "--cfg", json.dumps(cfg), "--epochs", str(epochs),
           "--seed", str(seed), "--out", out]
    log = os.path.join(root, "search", arm, "logs", tag + ".log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(out):
        raise SystemExit(f"evaluation failed: {tag} (log {log})")
    with open(out) as f:
        res = json.load(f)
    res["tag"] = tag
    with open(out, "w") as f:
        json.dump(res, f)
    return res, True


def run(a):
    gen = sp.MetaTPEGenerator() if a.transfer == "meta" else sp.KDEGenerator()
    prior = prior_pairs(a.prior, gen)
    init = []
    if a.transfer == "meta":
        if len(a.prior or []) != 1 or not prior:
            raise SystemExit("--transfer meta needs one --prior folder with records")
        gen.set_source(prior, sp.rng_for(a.arm, a.seed, "source"))
        seen = set()
        for c, _ in sorted(prior, key=lambda p: p[1]):
            if sp.key(c) not in seen and len(init) < N_INIT:
                seen.add(sp.key(c)); init.append(c)
    brackets = [int(x) for x in a.brackets.split(",")] if a.brackets else None
    sched = sp.schedule(brackets=brackets)
    observations = []          # (cfg, val_rmse, epochs) of finished evaluations, in schedule order
    spent, t0, n_new, n_todo = 0.0, time.time(), 0, 0
    rate = [0.0, 0]            # seconds and epochs of all evaluations, for the expected time of the next training
    for b, (s, n_s, rungs) in enumerate(sched):
        obs_at_start = list(observations)
        configs, sims = [], []
        for j in range(n_s):
            if b == 0 and j < len(init):
                configs.append((j, init[j], "warm-start"))
                continue
            rng = sp.rng_for(a.arm, a.seed, s, j)
            cfg, how = gen.sample(obs_at_start, rng, prior=prior)
            configs.append((j, cfg, how))
            if how == "meta" and gen.last_similarity is not None:
                sims.append(gen.last_similarity)
        if sims:
            print(json.dumps(dict(bracket=s, similarity_min=round(min(sims), 4), similarity_max=round(max(sims), 4))), flush=True)
        alive = configs
        for i, (n_i, r_i) in enumerate(rungs):
            results = []
            for j, cfg, how in alive[:n_i]:
                if a.seconds_cap and spent >= a.seconds_cap:
                    print(json.dumps(dict(stop="seconds cap", spent=round(spent))))
                    return
                elapsed = time.time() - t0
                expect = 1.2 * r_i * rate[0] / rate[1] if rate[1] else 0.0     # seconds of this training at the mean rate so far
                if a.stop_after and (elapsed > a.stop_after or elapsed + expect > a.hard_limit):
                    print(json.dumps(dict(stop="job time", new=n_new, elapsed=round(elapsed), expect=round(expect))))
                    return
                tag = f"s{s}_i{i}_j{j:03d}"
                res, new = evaluate(a.root, a.arm, tag, a.city, cfg, r_i, a.seed, a.dry)
                if res is None:
                    n_todo += 1
                    results.append((j, cfg, how, float("inf")))
                    continue
                n_new += int(new)
                spent += res["seconds"]
                rate[0] += res["seconds"]; rate[1] += max(res.get("epochs_run") or r_i, 1)
                observations.append((cfg, res["val_rmse"], r_i))
                results.append((j, cfg, how, res["val_rmse"]))
                if new:
                    print(json.dumps(dict(tag=tag, how=how, epochs=r_i, run=res["epochs_run"], val=round(res["val_rmse"], 4),
                                          test=round(res["test_rmse"], 4), sec=res["seconds"], spent_h=round(spent / 3600, 2))), flush=True)
            results.sort(key=lambda r: r[3])
            keep = n_i // 3 if i + 1 < len(rungs) else 0
            alive = [(j, cfg, how) for j, cfg, how, _ in results[:max(keep, 1)]]
    print(json.dumps(dict(done=True, new=n_new, todo=n_todo, spent_h=round(spent / 3600, 2), epochs=sp.total_epochs(sched))))


def best(a):
    ev = read_evals(os.path.join(a.root, "search", a.arm, "evals"))
    if not ev:
        raise SystemExit("no evaluations")
    top = max(e["epochs"] for e in ev)
    rows = sorted((e for e in ev if e["epochs"] == top), key=lambda e: e["val_rmse"])
    spent = sum(e["seconds"] for e in ev)
    print(json.dumps(dict(arm=a.arm, evaluations=len(ev), budget=top, gpu_hours=round(spent / 3600, 2), best=rows[0]["cfg"],
                          val_rmse=rows[0]["val_rmse"], test_rmse=rows[0]["test_rmse"], tag=rows[0].get("tag"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "best"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--city")
    ap.add_argument("--arm", default="scratch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--brackets", default=None)
    ap.add_argument("--seconds-cap", type=float, default=None)
    ap.add_argument("--stop-after", type=float, default=None)
    ap.add_argument("--hard-limit", type=float, default=28200,
                    help="with --stop-after: do not start a training that is expected to end after this many seconds of job time")
    ap.add_argument("--prior", nargs="*", default=None)
    ap.add_argument("--transfer", choices=["warm", "meta"], default="warm")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    run(a) if a.mode == "run" else best(a)


if __name__ == "__main__":
    main()
