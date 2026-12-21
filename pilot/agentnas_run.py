"""Starts a command of AgentNAS for pilot/agentnas.sbatch (Survey/experiments/llmsearch-plan.md).

    python -m pilot.agentnas_run check <run folder>
    python -m pilot.agentnas_run cli <arguments of the agentnas command>
    python -m pilot.agentnas_run full <path of scripts/run_production.py> <its arguments>

The API key is the line ANTHROPIC_API_KEY=... of the file at descriptor $AGENTNAS_KEY_FD.  The LLM calls stop when
the calls of this process cost more than $AGENTNAS_MAX_DOLLARS.  With $AGENTNAS_NO_TEST_FINAL, no step
runs its trainings on the train and validation parts: no decision of the pipeline uses them.
"""
import importlib
import os
import pkgutil
import runpy
import socket
import sys
from pathlib import Path

from pilot.agentnas_cost import PRICE, dollars


def take_key():
    with os.fdopen(int(os.environ.pop("AGENTNAS_KEY_FD"))) as f:
        for line in f:
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "ANTHROPIC_API_KEY":
                return value.strip().strip("'\"")
    raise SystemExit("the key file has no ANTHROPIC_API_KEY line")


def check(run_dir):
    import torch

    home = sorted(p.name for p in Path.home().iterdir())
    print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    print("home folder", home)
    print("key in the environment", "ANTHROPIC_API_KEY" in os.environ)
    (Path(run_dir) / "write_probe").write_text("ok")
    (Path(run_dir) / "write_probe").unlink()
    try:
        (Path(__file__).parent / "write_probe").write_text("no")
        writable = True
    except OSError:
        writable = False
    print("fork writable", writable)
    socket.create_connection(("api.anthropic.com", 443), 10).close()
    print("network ok")
    if not torch.cuda.is_available() or writable or "ANTHROPIC_API_KEY" in os.environ or (Path.home() / ".ssh").exists():
        raise SystemExit("failed: the sandbox check")


def main():
    kind, args = sys.argv[1], sys.argv[2:]
    if kind == "check":
        return check(args[0])
    key, cap, spent = take_key(), float(os.environ["AGENTNAS_MAX_DOLLARS"]), [0.0]

    import anthropic
    from agentnas.llm.client import LLMClient

    make_client = anthropic.Anthropic
    # the upstream children that run code from the LLM copy os.environ, so the key goes to the client object only
    anthropic.Anthropic = lambda *a, **k: make_client(*a, **{**k, "api_key": key})
    chat = LLMClient.chat

    def capped_chat(self, *a, **k):
        if self.model not in PRICE:
            raise SystemExit(f"stop: no price for {self.model} in pilot/agentnas_cost.py")
        if spent[0] >= cap:
            raise SystemExit(f"stop: the LLM calls of this job cost {spent[0]:.2f} dollars, the cap is {cap:.2f}")
        response = chat(self, *a, **k)
        spent[0] += dollars(self.model, response.input_tokens, response.output_tokens)
        return response

    LLMClient.chat = capped_chat
    if os.environ.get("AGENTNAS_NO_TEST_FINAL"):
        import agentnas.phases

        def train_part_only(train):
            def run(*a, **k):
                if k["mode"] == "final":
                    return {"metric": float("inf"), "status": "skipped", "params": 0, "flops": 0, "peak_vram_mb": 0,
                            "wall_time_s": 0, "epochs_completed": 0, "error_message": "outside the budget of the plan"}
                return train(*a, **k)
            return run

        for info in pkgutil.iter_modules(agentnas.phases.__path__):
            module = importlib.import_module(f"agentnas.phases.{info.name}")
            if "_run_training_subprocess" in vars(module):
                module._run_training_subprocess = train_part_only(module._run_training_subprocess)
    try:
        if kind == "cli":
            from agentnas.cli import main as cli

            cli.main(args=args, prog_name="agentnas", standalone_mode=False)
        else:
            sys.argv = args
            runpy.run_path(args[0], run_name="__main__")
    finally:
        print(f"llm dollars of this job: {spent[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
