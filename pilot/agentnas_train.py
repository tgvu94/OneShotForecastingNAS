"""One training of an architecture under the training harness of AgentNAS, with the protocol of the published hand designs.

    python -m pilot.agentnas_train --model stid --task pems08 --data-root <root>/data --seed 0 --out <root>/seeds
    python -m pilot.agentnas_train --model arch_012 --run <root>/run --fraction 0.3 ...

The training uses the train part, keeps the weights of the lowest validation error and tests them once.  The pipeline of
AgentNAS reports its test error after a training on the train and validation parts with the last weights, so its numbers
and those of a hand design do not compare without this runner.  A model is a hand design of BasicTS (the architecture
and the recipe of its config at $NAS_ROOT/BasicTS) or an architecture of an AgentNAS run (model.py and config.json);
`chosen` is the architecture with the lowest validation error among the full trainings of the run.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HAND_DESIGNS = {
    "stid": {
        "folder": "STID", "name": "STID",
        "args": {"num_nodes": None, "input_len": 12, "input_dim": 3, "embed_dim": 32, "output_len": 12, "num_layer": 3,
                 "if_node": True, "node_dim": 32, "if_T_i_D": True, "if_D_i_W": True, "temp_dim_tid": 32,
                 "temp_dim_diw": 32, "time_of_day_size": 288, "day_of_week_size": 7},
        "recipe": {"optimizer": "adam", "lr": 0.002, "weight_decay": 0.0001, "scheduler": "multistep",
                   "scheduler_params": {"milestones": [1, 50, 80], "gamma": 0.5}, "batch_size": 64, "epochs": 100,
                   "grad_clip": 5.0},
    },
    "staeformer": {
        "folder": "STAEformer", "name": "STAEformer",
        "args": {"num_nodes": None, "in_steps": 12, "out_steps": 12, "steps_per_day": 288, "input_dim": 3,
                 "output_dim": 1, "input_embedding_dim": 24, "tod_embedding_dim": 24, "dow_embedding_dim": 24,
                 "spatial_embedding_dim": 0, "adaptive_embedding_dim": 80, "feed_forward_dim": 256, "num_heads": 4,
                 "num_layers": 3, "dropout": 0.1, "use_mixed_proj": True},
        "recipe": {"optimizer": "adam", "lr": 0.001, "weight_decay": 0.0003, "scheduler": "multistep",
                   "scheduler_params": {"milestones": [20, 25], "gamma": 0.1}, "batch_size": 16, "epochs": 100},
    },
}


class HandDesign(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        # the harness checks a model with a random normal tensor; the clock features of real data are inside [0, 1)
        x = torch.cat([x[..., :1], x[..., 1:].clamp(0, 0.999)], dim=-1)
        return self.net(x, None, 0, 0, self.training)[..., 0]


def hand_design(name, sensors):
    spec = HAND_DESIGNS[name]
    folder = Path(os.environ["NAS_ROOT"]) / "BasicTS" / "baselines" / spec["folder"] / "arch"
    package = importlib.util.spec_from_file_location(f"basicts_{name}", folder / "__init__.py",
                                                     submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(package)
    sys.modules[package.name] = module
    package.loader.exec_module(module)
    return HandDesign(getattr(module, spec["name"])(**{**spec["args"], "num_nodes": sensors})), spec["recipe"]


def with_multistep(build):
    def scheduler(optimizer, config):
        if config.scheduler == "multistep":
            return torch.optim.lr_scheduler.MultiStepLR(optimizer, **config.scheduler_params)
        return build(optimizer, config)
    return scheduler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--run")
    parser.add_argument("--task", required=True)
    parser.add_argument("--benchmark-file", default=str(Path(__file__).with_name("agentnas_traffic.py")))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.model == "chosen":
        from pilot.agentnas_headroom import run_of

        args.model = run_of(Path(args.run).parent)[-1]
        if args.model is None:
            sys.exit("failed: the run did not choose an architecture yet")

    out = Path(args.out) / f"{args.model}_f{args.fraction:g}_s{args.seed}"
    if (out / "result.json").exists():
        print(f"skip {out.name}")
        return
    out.mkdir(parents=True, exist_ok=True)

    from agentnas.benchmarks.registry import get_benchmark, load_benchmark_file
    from agentnas.training import harness
    from agentnas.training.config import TrainingConfig
    from agentnas.training.worker import load_model_from_file

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    load_benchmark_file(args.benchmark_file)
    benchmark = get_benchmark(args.task, data_root=args.data_root)
    if args.model in HAND_DESIGNS:
        model, recipe = hand_design(args.model, benchmark.input_shape()[1])
    else:
        folders = sorted(Path(args.run).glob(f"*/models/{args.model}"))
        if len(folders) != 1:
            sys.exit(f"failed: {len(folders)} folders for {args.model} under {args.run}")
        model = load_model_from_file(folders[0] / "model.py")
        recipe = json.loads((folders[0] / "config.json").read_text())

    harness._build_scheduler = with_multistep(harness._build_scheduler)
    device = torch.device("cuda:0")
    result = harness.train_search(model=model, config=TrainingConfig.from_dict(recipe), benchmark=benchmark, device=device,
                                  time_limit_s=3600 if args.fraction < 1 else 12000, save_dir=out, proxy_epoch_fraction=args.fraction)
    record = {"model": args.model, "seed": args.seed, "fraction": args.fraction, "status": result.status,
              "error": result.error_message, "valid": result.metric, "best_epoch": result.best_epoch,
              "epochs": result.epochs_completed, "gpu_seconds": result.wall_time_s, "params": result.params,
              "recipe": recipe}
    if result.status == "success" and (out / "best_checkpoint.pt").exists():
        model.load_state_dict(torch.load(out / "best_checkpoint.pt", map_location=device))
        with torch.no_grad():
            record["test"] = harness._evaluate(model, benchmark.get_final_loaders(64)[1], benchmark, device)
        (out / "best_checkpoint.pt").unlink()
    (out / "result.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "recipe"}))


if __name__ == "__main__":
    main()
