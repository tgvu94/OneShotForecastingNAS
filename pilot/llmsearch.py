"""The readings of Survey/experiments/llmsearch-plan.md: the choice of the input embedding and line H of the headroom gate."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from pilot.genotype import load_archs
from pilot.paths import Root

ROOTS = {"embed": "results/llmsearch_embed/pems08_h12", "headroom": "results/llmsearch/pems08_h12"}
SEEDS = (0, 1, 2)


def done_runs(root: Root) -> dict:
    out = {}
    for m in sorted(root.train.glob("*/seed*/metrics.json")):
        rec = json.load(open(m))
        if rec.get("status") == "done":
            out[m.parts[-3], int(m.parts[-2][4:])] = rec
    return out


def need(runs: dict, archs: list[dict], seeds) -> None:
    missing = [(r["arch_id"], s) for r in archs for s in seeds if (r["arch_id"], s) not in runs]
    if missing:
        sys.exit(f"refusing: {len(missing)} runs are not finished, first {missing[:3]}")


def save(root: Root, name: str, lines: list[str], record: dict, runs: dict) -> None:
    record["fork_commits"] = sorted({r["fork_commit"][:7] for r in runs.values()})
    record["gpu_hours"] = round(sum(r["train_seconds"] for r in runs.values()) / 3600, 2)
    lines += ["", f"Runs: {len(runs)}, {record['gpu_hours']} GPU-hours of training on {sorted({r['gpu'] for r in runs.values()})}; "
                  f"fork commits {record['fork_commits']}."]
    out = root.dir.parent / "compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    (out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / name}.md and .json")


def embed(root: Root) -> bool:
    runs, archs = done_runs(root), load_archs(root.archs_jsonl)
    need(runs, archs, (0,))
    rows = {}
    for r in archs:
        rows.setdefault(",".join(r["genotype"]["cells"]), {})[r["genotype"]["embed"]] = runs[r["arch_id"], 0]
    kinds = ("autost", "lookup")
    mean = {k: {q: statistics.mean(v[k][q] for v in rows.values()) for q in ("val_mae", "test_mae", "train_seconds")} for k in kinds}
    choice = "lookup" if mean["lookup"]["val_mae"] < mean["autost"]["val_mae"] else "autost"
    lines = [f"# The input embedding of the ISTS search space at {root.label}: {choice}", "",
             f"Root `{root.dir}`, seed 0, {len(rows)} architectures. MAE in the unit of the normalised data. "
             "Rule: `lookup` only if its mean validation MAE is lower than that of `autost`.", "",
             "| Cells | val autost | val lookup | test autost | test lookup | seconds autost | seconds lookup |", "|---|---|---|---|---|---|---|"]
    for cells, v in rows.items():
        lines.append(f"| {cells} | " + " | ".join(f"{v[k][q]:.4f}" for q in ("val_mae", "test_mae") for k in kinds)
                     + " | " + " | ".join(f"{v[k]['train_seconds']:.0f}" for k in kinds) + " |")
    lines.append("| **mean** | " + " | ".join(f"{mean[k][q]:.4f}" for q in ("val_mae", "test_mae") for k in kinds)
                 + " | " + " | ".join(f"{mean[k]['train_seconds']:.0f}" for k in kinds) + " |")
    save(root, "EMBED_CHOICE", lines, {"choice": choice, "mean": mean,
                                       "runs": {c: {k: {q: v[k][q] for q in ("val_mae", "test_mae", "train_seconds", "epochs_run")} for k in kinds}
                                                for c, v in rows.items()}}, runs)
    return True


def futility(root: Root, runs: dict, space: list[str], hand: list[str]) -> bool:
    def mean(a, key):
        return statistics.mean(runs[a, s][key] for s in SEEDS)

    sigma = statistics.mean(statistics.variance(runs[a, s]["test_mae"] for s in SEEDS) for a in space[:5]) ** 0.5
    bar = min(hand, key=lambda a: mean(a, "val_mae"))
    ranked = sorted(space, key=lambda a: runs[a, 0]["test_mae"])
    gap = runs[ranked[0], 0]["test_mae"] - mean(bar, "test_mae")
    stop = gap > 3 * sigma
    across = statistics.stdev(runs[a, 0]["test_mae"] for a in space)
    lines = [f"# Line H at {root.label}: {'FAIL at the stop for futility' if stop else 'not read, the second stage is needed'}", "",
             f"Root `{root.dir}`: seed 0 for {len(space)} architectures of the ISTS search space; seeds 0 to 2 for the first 5 of them and for "
             f"{len(hand)} hand designs. MAE in the unit of the normalised data. sigma_seed is the pooled standard deviation of the test MAE "
             "over the 3 seeds of the first 5 architectures. The stop: the lowest test MAE of seed 0 among the architectures is above the mean "
             "test MAE of the better hand design by more than 3 sigma_seed.", "",
             f"- sigma_seed = {sigma:.5f}",
             f"- lowest test MAE of seed 0: `{ranked[0]}`, {runs[ranked[0], 0]['test_mae']:.5f}",
             f"- better hand design `{bar}`: {mean(bar, 'test_mae'):.5f} (3 seeds)",
             f"- gap {gap:.5f} against 3 sigma_seed = {3 * sigma:.5f}: {'stop' if stop else 'no stop'}",
             f"- test MAE of seed 0 over the architectures: lowest {runs[ranked[0], 0]['test_mae']:.5f}, median "
             f"{statistics.median(runs[a, 0]['test_mae'] for a in space):.5f}, highest {runs[ranked[-1], 0]['test_mae']:.5f}, "
             f"standard deviation {across:.5f}", "",
             "| Rank at seed 0 (test) | Record | val seed 0 | test seed 0 | seconds | params |", "|---|---|---|---|---|---|"]
    for i, a in enumerate(ranked + sorted(hand, key=lambda a: mean(a, "val_mae"))):
        lines.append(f"| {i + 1 if a in space else 'hand'} | `{a}` | {runs[a, 0]['val_mae']:.5f} | {runs[a, 0]['test_mae']:.5f} "
                     f"| {runs[a, 0]['train_seconds']:.0f} | {runs[a, 0]['params']} |")
    save(root, "HEADROOM", lines, {"line_h": False if stop else None, "stop_for_futility": stop, "sigma_seed": sigma, "lowest": ranked[0],
                                   "bar": bar, "gap": gap, "sd_across_architectures_seed0": across,
                                   "records": {a: {"val": [runs[a, s]["val_mae"] for s in SEEDS if (a, s) in runs],
                                                   "test": [runs[a, s]["test_mae"] for s in SEEDS if (a, s) in runs],
                                                   "seconds": [runs[a, s]["train_seconds"] for s in SEEDS if (a, s) in runs]} for a in space + hand}}, runs)
    return not stop


def headroom(root: Root) -> bool:
    runs, archs = done_runs(root), load_archs(root.archs_jsonl)
    space = [r["arch_id"] for r in archs if r["genotype"].get("space") == "ists_v1"]
    hand = [r["arch_id"] for r in archs if r["genotype"].get("hand_model")]
    need(runs, archs, (0,))
    need(runs, [r for r in archs if r["arch_id"] in hand + space[:5]], SEEDS)
    if any((a, s) not in runs for a in space for s in SEEDS):
        return futility(root, runs, space, hand)

    def mean(a, key, seeds=SEEDS):
        return statistics.mean(runs[a, s][key] for s in seeds)

    def spread(a):
        return statistics.stdev(runs[a, s]["test_mae"] for s in SEEDS)

    ranked = sorted(space, key=lambda a: runs[a, 0]["val_mae"])
    best, median = ranked[0], ranked[(len(ranked) - 1) // 2]
    sigma = statistics.mean(spread(a) ** 2 for a in space) ** 0.5
    bar = min(hand, key=lambda a: mean(a, "val_mae"))
    gap_median = mean(median, "test_mae", (1, 2)) - mean(best, "test_mae", (1, 2))
    gap_bar = mean(best, "test_mae", (1, 2)) - mean(bar, "test_mae")
    part_median, part_bar = gap_median > 2 * sigma, gap_bar <= sigma
    ok = part_median and part_bar
    rotation = {}
    for s in SEEDS:
        order = sorted(space, key=lambda a: runs[a, s]["val_mae"])
        rest = tuple(t for t in SEEDS if t != s)
        rotation[s] = {"best": order[0], "best_test": mean(order[0], "test_mae", rest),
                       "median_test": mean(order[(len(order) - 1) // 2], "test_mae", rest)}
    lines = [f"# Line H at {root.label}: {'PASS' if ok else 'FAIL'}", "",
             f"Root `{root.dir}`: {len(space)} architectures of the ISTS search space and {len(hand)} hand designs, seeds 0 to 2. "
             "MAE in the unit of the normalised data. The best and the median architecture are chosen on the validation MAE of seed 0; "
             "their error is the mean test MAE of seeds 1 and 2. sigma_seed is the pooled standard deviation of the test MAE over the 3 seeds "
             "of the architectures of the space.", "",
             f"- sigma_seed = {sigma:.5f}",
             f"- best `{best}`: {mean(best, 'test_mae', (1, 2)):.5f}; median `{median}`: {mean(median, 'test_mae', (1, 2)):.5f}; "
             f"gap {gap_median:.5f} against 2 sigma_seed = {2 * sigma:.5f}: {'pass' if part_median else 'fail'}",
             f"- better hand design `{bar}`: {mean(bar, 'test_mae'):.5f} (3 seeds); the best is worse by {gap_bar:.5f} "
             f"against 1 sigma_seed = {sigma:.5f}: {'pass' if part_bar else 'fail'}",
             "- with each seed as the seed of the choice and the two other seeds for the error (best, median): "
             + "; ".join(f"seed {s}: {v['best_test']:.5f}, {v['median_test']:.5f}" for s, v in rotation.items()), "",
             "| Rank at seed 0 | Record | val seed 0 | test, mean of 3 | test, sd of 3 | seconds, mean | params |", "|---|---|---|---|---|---|---|"]
    for i, a in enumerate(ranked + sorted(hand, key=lambda a: mean(a, "val_mae"))):
        lines.append(f"| {i + 1 if a in space else 'hand'} | `{a}` | {runs[a, 0]['val_mae']:.5f} | {mean(a, 'test_mae'):.5f} | {spread(a):.5f} "
                     f"| {mean(a, 'train_seconds'):.0f} | {runs[a, 0]['params']} |")
    save(root, "HEADROOM", lines, {"line_h": ok, "part_median": part_median, "part_bar": part_bar, "sigma_seed": sigma, "best": best,
                                   "median": median, "bar": bar, "gap_median": gap_median, "gap_bar": gap_bar, "rotation": rotation,
                                   "records": {a: {"val": [runs[a, s]["val_mae"] for s in SEEDS], "test": [runs[a, s]["test_mae"] for s in SEEDS],
                                                   "seconds": [runs[a, s]["train_seconds"] for s in SEEDS]} for a in space + hand}}, runs)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=sorted(ROOTS))
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    ok = {"embed": embed, "headroom": headroom}[args.step](Root(args.root or ROOTS[args.step]))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
