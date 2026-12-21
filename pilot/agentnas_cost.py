"""The LLM cost and the training cost of an AgentNAS run (Survey/experiments/llmsearch-plan.md).

    python -m pilot.agentnas_cost results/agentnas/<setting>

It reads the logs of the upstream tree under <root>/run and writes <root>/COST.md.  PRICE is in dollars for one
million tokens (input, output), from the price list of the provider.  The GPU-seconds are those that the upstream
harness measures: the time on the GPU, with no data load and no start of the process.  The time of a job is in its log.
"""
import json
import sys
from pathlib import Path

PRICE = {
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
STEPS = {"1": "LLM refinement", "1_5_modularize": "stage modules", "2": "slot synthesis", "3": "evolution"}


def dollars(model, input_tokens, output_tokens):
    price_in, price_out = PRICE[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def step_of(folder):
    return STEPS.get(folder.name.rsplit("phase", 1)[-1], folder.name)


def read(root):
    run, llm, trainings, models, rejected = Path(root) / "run", {}, {}, set(), 0
    for log in sorted(run.rglob("llm_logs/*.json")):
        d = json.loads(log.read_text())
        row = llm.setdefault((step_of(log.parent.parent), d["agent"]), [0, 0, 0, 0.0])
        row[0] += 1
        row[1] += d["input_tokens"]
        row[2] += d["output_tokens"]
        row[3] += dollars(d["model"], d["input_tokens"], d["output_tokens"])
        models.add(d["model"])
    for result in sorted(run.glob("*/*/*/results.json")):
        d = json.loads(result.read_text())
        kind = {"models": "proxy"}.get(result.parent.parent.name, result.parent.parent.name)
        row = trainings.setdefault((step_of(result.parents[2]), kind, d["status"]), [0, 0.0])
        row[0] += 1
        row[1] += float(d.get("wall_time_s") or 0.0)
    for log in sorted(run.rglob("evaluations.jsonl")):
        rejected += sum(json.loads(line)["status"] == "rejected" for line in log.read_text().splitlines())
    return llm, trainings, sorted(models), rejected


def table(root):
    llm, trainings, models, rejected = read(root)
    lines = [f"# Cost of the AgentNAS run under `{root}`", "",
             "Prices in dollars for one million tokens (input, output): "
             + ", ".join(f"`{m}` {PRICE[m]}" for m in models) + ".", "",
             "| Step | Agent | Calls | Input tokens | Output tokens | Dollars |", "|---|---|---|---|---|---|"]
    for (step, agent), (calls, tin, tout, cost) in sorted(llm.items()):
        lines.append(f"| {step} | {agent} | {calls} | {tin} | {tout} | {cost:.2f} |")
    total = [sum(r[i] for r in llm.values()) for i in range(4)]
    lines += [f"| all | all | {total[0]} | {total[1]} | {total[2]} | {total[3]:.2f} |", "",
              "| Step | Kind of training | Status | Trainings | GPU-seconds | GPU-hours |", "|---|---|---|---|---|---|"]
    for (step, kind, status), (count, seconds) in sorted(trainings.items()):
        lines.append(f"| {step} | {kind} | {status} | {count} | {seconds:.0f} | {seconds / 3600:.2f} |")
    seconds = sum(r[1] for r in trainings.values())
    lines.append(f"| all | all | all | {sum(r[0] for r in trainings.values())} | {seconds:.0f} | {seconds / 3600:.2f} |")
    lines += ["", f"Proposals with no valid code after the retries of the code writer: {rejected}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = table(sys.argv[1].rstrip("/"))
    (Path(sys.argv[1]) / "COST.md").write_text(text)
    print(text)
