"""The bar of a dataset of Survey/experiments/streetcities-plan.md on the test windows of BasicTS: the hand designs of pilot/streetcities.sbatch,
zero-shot Chronos-2 of pilot/streetcities_chronos.py, the historical average and the last input value.  Writes <root>/bar/bar.json and BAR.md."""
import argparse, json, os, re
from pathlib import Path

import numpy as np

HORIZON = 12
STEPS = (3, 6, 12)
MODELS = ("STID", "STAEformer", "GWNet")


def read(d, key, w, n):
    return np.memmap(d / "test_results" / f"{key}.npy", dtype=np.float32, mode="r", shape=(w, HORIZON, n, 1))[..., 0]


# The save function of this BasicTS commit writes a last partial batch over a block of earlier windows; the last windows stay at zero.
def moved(d, target):
    w, _, n = target.shape
    stored = read(d, "targets", w, n)
    bad = np.where(np.abs(stored - target).max(axis=(1, 2)) > 1e-2)[0]
    block, tail = bad[:len(bad) // 2], bad[len(bad) // 2:]
    if len(bad) and (tail[0] != w - len(tail) or np.abs(stored[block] - target[tail]).max() > 1e-2):
        raise SystemExit(f"{d}: the stored targets differ from the data file at {len(bad)} windows")
    return block, tail


def scores(forecast, target, masked, shown):
    err = np.abs(forecast - target)
    return {"masked_mae": float(err[masked].mean()), "masked_mae_at_steps_3_6_12": [float(err[:, h - 1][masked[:, h - 1]].mean()) for h in STEPS],
            "mae_at_present_steps": float(err[shown].mean())}


def passes(d):
    tot, count = {"train": 0.0, "val": 0.0, "test": 0.0}, {"train": 0, "val": 0, "test": 0}
    for f in sorted(d.glob("training_log_*.log")):
        for m in re.finditer(r"Result <(train|val|test)>: \[(?:train|val|test)/time: ([0-9.]+) \(s\)", f.read_text(errors="ignore")):
            tot[m.group(1)] += float(m.group(2))
            count[m.group(1)] += 1
    return {"seconds": tot, "passes": count}


def spread(values):
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="folder name under BasicTS/datasets, in any case")
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", default="full")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=None, help="default: <root>/bar")
    args = ap.parse_args()

    basicts = Path(os.environ["NAS_ROOT"]) / "BasicTS"
    data = args.dataset.upper()
    folder = basicts / "datasets" / data
    desc = json.loads((folder / "desc.json").read_text())
    n_t, n, c = desc["shape"]
    flow = np.asarray(np.memmap(folder / "data.dat", dtype="float32", mode="r", shape=(n_t, n, c))[:, :, 0])
    present = np.load(folder / "present.npy") if (folder / "present.npy").exists() else flow != 0
    ratio = desc["regular_settings"]["TRAIN_VAL_TEST_RATIO"]
    test = n_t - int(n_t * ratio[2])
    train = test - int(n_t * ratio[1])
    first = np.arange(test + HORIZON, n_t - HORIZON + 1)
    at = first[:, None] + np.arange(HORIZON)[None]
    target = flow[at].astype(np.float64)
    masked, shown, w = target != 0, present[at], len(first)

    frozen = sorted((Path(args.root) / "frozen").glob("chronos2_ctx*/score.json"), key=lambda f: json.loads(f.read_text())["context_steps"])
    rows = [np.load(f.with_name("rows_test.npy")) for f in frozen]
    assert all(np.array_equal(r, rows[0]) for r in rows), "the stored forecasts of Chronos-2 are on different windows"
    pick = (rows[0] if rows else first[::4]) - first[0]

    runs = {}
    for model in MODELS:
        for s in args.seeds:
            done = [d for d in (basicts / "checkpoints" / "streetcities" / data / f"{model}_{args.name}_s{s}").glob("*/")
                    if list(d.glob(f"*_{args.epochs}.pt")) and (d / "test_metrics.json").exists()]
            assert len(done) < 2, f"{model} seed {s}: more than one complete run"
            if done:
                runs[model, s] = (done[0], *moved(done[0], target))
    lost = np.unique(np.concatenate([np.empty(0, dtype=int)] + [block for _, block, _ in runs.values()]))
    every, common = np.setdiff1d(np.arange(w), lost), np.setdiff1d(pick, lost)
    on = lambda f, idx: scores(f[idx], target[idx], masked[idx], shown[idx])          # noqa: E731

    week = 7 * 1440 // desc["frequency (minutes)"]
    slot = np.arange(n_t) % week
    total, count = np.zeros((week, n)), np.zeros((week, n))
    np.add.at(total, slot[:train], np.where(present[:train], flow[:train], 0.0))
    np.add.at(count, slot[:train], present[:train])
    plain = {"historical average of the training part": (total / np.maximum(count, 1))[slot[at]],
             "last input value": np.repeat(flow[first - 1][:, None].astype(np.float64), HORIZON, axis=1)}
    table = [{"row": k, "every": on(f, every), "common": on(f, common)} for k, f in plain.items()]
    del plain
    for f in frozen:
        s = json.loads(f.read_text())
        forecast = np.load(f.with_name("forecast_test.npy")).astype(np.float64)[np.isin(pick, common)]
        table.append({"row": f"zero-shot Chronos-2, context of {s['context_steps']} steps", "common": scores(forecast, target[common], masked[common], shown[common]),
                      "masked_mae_of_the_run": s["masked_mae"], "seconds": s["seconds"]})
    for model in MODELS:
        per = []
        for s in [s for s in args.seeds if (model, s) in runs]:
            d, block, tail = runs[model, s]
            p = np.array(read(d, "predictions", w, n), dtype=np.float64)
            p[tail] = p[block]
            m = json.loads((d / "test_metrics.json").read_text())
            per.append({"seed": s, "run": d.name, "test_mae_of_basicts": m["overall"]["MAE"], "at_steps_3_6_12_of_basicts": [m[f"horizon_{h}"]["MAE"] for h in STEPS],
                        "every": on(p, every), "common": on(p, common), **passes(d)})
        if per:
            table.append({"row": model, "seeds": per})

    show = lambda m, sd=None: f"{m:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")          # noqa: E731
    steps = lambda v: ", ".join(f"{x:.2f}" for x in v)                                         # noqa: E731
    L = [f"# The bar of {data}", "",
         f"{n} nodes; {w} test windows of BasicTS; {len(pick)} windows of Chronos-2; {len(lost)} windows with no stored forecast of a hand design, so "
         f"{len(every)} and {len(common)} windows stay. The masked MAE drops a target of zero. A spread is the standard deviation over the seeds.", "",
         "| Row | Seeds | Test MAE of BasicTS | Masked MAE, all windows | Masked MAE, windows of Chronos-2 | At steps 3, 6, 12, windows of Chronos-2 "
         "| MAE at present steps, windows of Chronos-2 | Hours of the training passes of one run | Hours of all passes of one run |", "|---|---|---|---|---|---|---|---|---|"]
    hand = {}
    for r in table:
        if "seeds" in r:
            k = r["seeds"]
            hand[r["row"]] = spread([s["test_mae_of_basicts"] for s in k]) + (len(k),)
            hours = [np.mean([s["seconds"]["train"] for s in k]) / 3600, np.mean([sum(s["seconds"].values()) for s in k]) / 3600]
            L.append(f"| {r['row']} | {len(k)} | {show(*hand[r['row']][:2])} | {show(*spread([s['every']['masked_mae'] for s in k]))} "
                     f"| {show(*spread([s['common']['masked_mae'] for s in k]))} | {steps(np.mean([s['common']['masked_mae_at_steps_3_6_12'] for s in k], axis=0))} "
                     f"| {show(np.mean([s['common']['mae_at_present_steps'] for s in k]))} | {hours[0]:.2f} | {hours[1]:.2f} |")
        else:
            L.append(f"| {r['row']} | | | {show(r['every']['masked_mae']) if 'every' in r else ''} | {show(r['common']['masked_mae'])} "
                     f"| {steps(r['common']['masked_mae_at_steps_3_6_12'])} | {show(r['common']['mae_at_present_steps'])} | | |")
    absent = [f"{m} seed {s}" for m in MODELS for s in args.seeds if (m, s) not in runs]
    bar = None
    if absent or len(args.seeds) < 2:
        L += ["", "The bar is not read. Runs that are not complete: " + (", ".join(absent) or "none") + "."]
    else:
        best = min(hand, key=lambda k: hand[k][0])
        bar = [best]
        L += ["", f"The hand design with the lowest test MAE of BasicTS is {best}."]
        for k, (m, sd, _) in hand.items():
            if k != best:
                line = 2 * max(sd, hand[best][1])
                bar += [k] if m - hand[best][0] <= line else []
                L.append(f"- {k}: {m - hand[best][0]:+.3f} against 2 standard deviations of {line:.3f}; it {'does not differ' if k in bar else 'differs'}.")
        L.append(f"The bar: {', '.join(bar)}.")
    out = Path(args.out or Path(args.root) / "bar")
    out.mkdir(parents=True, exist_ok=True)
    (out / "bar.json").write_text(json.dumps({"dataset": data, "nodes": n, "test_windows": w, "windows_of_chronos2": len(pick), "windows_lost": lost.tolist(),
                                              "rows": table, "bar": bar}, indent=2))
    (out / "BAR.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
