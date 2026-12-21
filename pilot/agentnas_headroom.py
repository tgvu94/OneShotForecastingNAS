"""Line H for AgentNAS at a city (Survey/experiments/llmsearch-plan.md, Section 8.2).

    python -m pilot.agentnas_headroom results/agentnas/pems08_in12_out12 pems08

Part 1: the lowest validation error of the proxy trainings of the LLM refinement against their median, in units of the
seed spread of a proxy training.  Part 2: the architecture that the run chooses against the hand designs, with seeds
that the run did not use (pilot/agentnas_train.py).  It writes HEADROOM.md in the root and names the trainings that the
line still needs.
"""
import json
import statistics
import sys
from pathlib import Path

PUBLISHED = {"pems08": {"stid": 14.20, "staeformer": 13.46}}
SEEDS = (0, 1, 2)
FINALS = 8


def seeds_of(root, model, fraction, key):
    values = []
    for seed in SEEDS:
        path = Path(root) / "seeds" / f"{model}_f{fraction:g}_s{seed}" / "result.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["status"] == "success" and key in record:
                values.append(record[key])
    return values


def pooled(groups):
    return (sum(statistics.variance(g) for g in groups) / len(groups)) ** 0.5


def refinement(root):
    for path in sorted((Path(root) / "run").glob("*/state.json")):
        state = json.loads(path.read_text())
        if "planner_state" in state:
            return state
    return {}


def run_of(root):
    state = refinement(root)
    evaluations = [e for e in state.get("planner_state", {}).get("evaluations", []) if e["status"] == "success"]
    trained = state.get("val_final_results", [])
    finals = [r for r in trained if r["status"] == "success"]
    top = [e["arch_id"] for e in sorted(evaluations, key=lambda e: e["metric"])[:FINALS]]
    complete = bool(finals) and {r["arch_id"] for r in trained} >= set(top)
    chosen = min(finals, key=lambda r: r["val_final_metric"])["arch_id"] if complete else None
    return state, evaluations, trained, finals, chosen


def table(root, city):
    state, evaluations, trained, finals, chosen = run_of(root)
    lines = [f"# Line H for AgentNAS under `{root}`", "",
             "MAE in the unit of the task, lower is better.  A seed spread is a pooled standard deviation over seeds "
             + ", ".join(map(str, SEEDS)) + ".", ""]
    todo = []

    lines += ["## Part 1: the spread of the search", ""]
    part1 = "pending"
    if evaluations:
        proxy = [e["metric"] for e in evaluations]
        best, median = min(proxy), statistics.median(proxy)
        first = [e["arch_id"] for e in evaluations[:5]]
        groups = {a: seeds_of(root, a, 0.3, "valid") for a in first}
        lines += [f"Successful evaluations: {len(proxy)}.  Lowest validation MAE of a proxy training: {best:.4f}.  Median: {median:.4f}.", "",
                  "| Architecture | Proxy training of the run | " + " | ".join(f"Seed {s}" for s in SEEDS) + " |", "|---|---|---|---|---|"]
        for e in evaluations[:5]:
            cells = [f"{v:.4f}" for v in groups[e["arch_id"]]] + ["pending"] * (len(SEEDS) - len(groups[e["arch_id"]]))
            lines.append(f"| {e['arch_id']} | {e['metric']:.4f} | " + " | ".join(cells) + " |")
        if all(len(g) == len(SEEDS) for g in groups.values()) and len(groups) == 5:
            sigma = pooled(list(groups.values()))
            if trained:
                part1 = "passes" if median - best > 2 * sigma else "fails"
            lines += ["", f"σ_proxy = {sigma:.4f}.  Median minus lowest = {median - best:.4f} = {(median - best) / sigma:.1f} σ_proxy.  "
                      + (f"**Part 1 {part1}** (the line is 2 σ_proxy)." if part1 != "pending" else "The loop of the run is not closed, so part 1 is not read.")]
        else:
            todo.append("FRACTION=0.3 MODELS=\"" + " ".join(first) + "\"")
    else:
        lines.append("The run has no successful evaluation yet.")

    lines += ["", "## Part 2: the chosen architecture against the hand designs", ""]
    part2 = "pending"
    rows = {m: seeds_of(root, m, 1, "test") for m in (["stid", "staeformer"] + ([chosen] if chosen else []))}
    published = PUBLISHED.get(city, {})
    lines += ["| Model | " + " | ".join(f"Seed {s}" for s in SEEDS) + " | Mean test MAE | Published | Difference |", "|---|---|---|---|---|---|---|"]
    for model, values in rows.items():
        cells = [f"{v:.3f}" for v in values] + ["pending"] * (len(SEEDS) - len(values))
        mean = statistics.mean(values) if len(values) == len(SEEDS) else None
        reference = published.get(model)
        difference = f"{100 * (mean / reference - 1):+.1f} %" if mean is not None and reference else ""
        lines.append(f"| {model} | " + " | ".join(cells)
                     + f" | {'pending' if mean is None else format(mean, '.3f')} | {reference or ''} | {difference} |")
    if chosen is None:
        lines += ["", "The run did not choose an architecture yet (the full trainings on the train part are not complete)."]
    elif all(len(v) == len(SEEDS) for v in rows.values()):
        sigma = pooled(list(rows.values()))
        means = {m: statistics.mean(v) for m, v in rows.items()}
        hand = min(("stid", "staeformer"), key=means.get)
        gap = means[chosen] - means[hand]
        part2 = "passes" if gap <= sigma else "fails"
        lines += ["", f"The run chooses {chosen}.  σ_seed = {sigma:.4f}.  {chosen} minus {hand} = {gap:+.4f} = {gap / sigma:+.1f} σ_seed.  "
                      f"**Part 2 {part2}** (the line is +1 σ_seed)."]
    else:
        missing = [m for m, v in rows.items() if len(v) < len(SEEDS)]
        todo.append("FRACTION=1 MODELS=\"" + " ".join(missing) + "\"")

    if finals:
        tests = {r["arch_id"]: r["test_metric"] for r in state.get("test_final_results", []) if r["status"] == "success"}
        lines += ["", "## The final trainings of the run (seed of the run; not a gate)", "",
                  "| Architecture | Proxy validation MAE | Validation MAE of the full training | Test MAE, train and validation parts, last weights |", "|---|---|---|---|"]
        for r in sorted(finals, key=lambda r: r["val_final_metric"]):
            test = f"{tests[r['arch_id']]:.3f}" if r["arch_id"] in tests else "not run"
            lines.append(f"| {r['arch_id']} | {r['proxy_metric']:.4f} | {r['val_final_metric']:.4f} | {test} |")

    verdict = "passes" if (part1, part2) == ("passes", "passes") else "fails" if "fails" in (part1, part2) and "pending" not in (part1, part2) else "is not read yet"
    lines += ["", "## Line H", "", f"Part 1 {part1}, part 2 {part2}.  **Line H {verdict}.**"]
    if todo:
        lines += ["", "Trainings that the line still needs (STEP=train of pilot/agentnas.sbatch): " + "; ".join(todo) + "."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = table(sys.argv[1].rstrip("/"), sys.argv[2])
    (Path(sys.argv[1]) / "HEADROOM.md").write_text(text)
    print(text)
