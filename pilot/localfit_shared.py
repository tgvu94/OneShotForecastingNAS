# One STID for several cities, for the fit of the embedding table at a new city (Survey/experiments/localfit-plan.md, Section 7.4).
# Every weight of STID is shared but the table of the sensors: each source city has its own table.  The table is the mean of one
# Gaussian per sensor (mean from U(-0.01, 0.01), sigma 0.2); the training reads a sample and adds BETA * KL to N(0, I) after 5
# epochs (the variational regulariser of [cini2023taming], Section 5.1).  Split, scaler (one mean and one deviation per city, from
# its training part), optimiser and schedule are those of the stock BasicTS config of STID.  One epoch reads every training window
# of every city once, in batches of one city.  The best epoch has the lowest mean of the validation MAE of the cities.
# Run inside $NAS_ROOT/BasicTS:
#   python $NAS_ROOT/OneShotForecastingNAS/pilot/localfit_shared.py --sources PEMS03 PEMS04 PEMS07 --seed 0 --out <folder>
# Output: <folder>/STID_best_val_MAE.pt and <folder>/STID_<epochs>.pt (the state dict of STID with no table: the base of
# pilot/basicts_stid_embedfit.py with EMBED_REG=shared), <folder>/tables.pt, <folder>/shared.json (validation and test MAE per city).
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

H = 12


def load_city(name, device):
    shape = tuple(json.load(open(f"datasets/{name}/desc.json"))["shape"])
    data = torch.from_numpy(np.array(np.memmap(f"datasets/{name}/data.dat", dtype="float32", mode="r", shape=shape)[:, :, :3]))
    n = shape[0]
    valid_len, test_len = int(n * 0.2), int(n * 0.2)
    train_len = n - valid_len - test_len
    raw = data[..., 0].clone()
    mean, std = float(raw[:train_len].mean()), float(raw[:train_len].std(unbiased=False))
    data[..., 0] = (raw - mean) / std
    parts = {"train": (0, train_len), "valid": (train_len, train_len + valid_len), "test": (train_len + valid_len, n)}
    starts = {k: torch.arange(a, b - 2 * H + 1) for k, (a, b) in parts.items()}
    return {"name": name, "x": data.to(device), "y": raw.to(device), "mean": mean, "std": std, "starts": starts, "nodes": shape[1]}


def batch(city, idx):
    off = torch.arange(H, device=idx.device)
    hist = city["x"][idx[:, None] + off[None]]
    fut = city["y"][idx[:, None] + H + off[None]]
    return hist, fut


def forward(model, city, emb, hist):
    model.__dict__["node_emb"] = emb                                   # a plain attribute: the table of the city of this batch
    out = model(history_data=hist, future_data=None, batch_seen=None, epoch=None, train=False)
    return out[..., 0] * city["std"] + city["mean"]


def masked_abs(pred, target):
    v = target != 0
    return (torch.abs(pred - target) * v).sum(), v.sum()


def evaluate(model, city, table, part, device):
    model.eval()
    s, c = 0.0, 0
    with torch.no_grad():
        st = city["starts"][part].to(device)
        for a in range(0, len(st), 256):
            hist, fut = batch(city, st[a:a + 256])
            e, v = masked_abs(forward(model, city, table, hist), fut)
            s, c = s + float(e), c + int(v)
    return s / c


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--max_batches", type=int, default=0, help="a smoke test: at most this count of training batches per epoch")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    sys.path = [os.getcwd()] + [q for q in sys.path if os.path.realpath(q or ".") != os.path.dirname(os.path.realpath(__file__))]
    from baselines.STID.arch import STID
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cities = [load_city(s, device) for s in args.sources]
    model = STID(num_nodes=1, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True, node_dim=32,
                 if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288, day_of_week_size=7)
    del model.node_emb
    model.to(device)
    tables = torch.nn.ParameterList([torch.nn.Parameter(torch.empty(c["nodes"], 32, device=device).uniform_(-0.01, 0.01)) for c in cities])
    log_vars = torch.nn.ParameterList([torch.nn.Parameter(torch.full((c["nodes"], 32), math.log(0.2), device=device)) for c in cities])
    weights = list(model.parameters()) + list(tables) + list(log_vars)
    optim = torch.optim.Adam(weights, lr=0.002, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=[1, 50, 80], gamma=0.5)
    os.makedirs(args.out, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    best, best_epoch, log = float("inf"), 0, []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        plan = []
        for k, c in enumerate(cities):
            perm = c["starts"]["train"][torch.randperm(len(c["starts"]["train"]), generator=gen)]
            plan += [(k, perm[a:a + 64]) for a in range(0, len(perm), 64)]
        order = torch.randperm(len(plan), generator=gen).tolist()[:args.max_batches or None]
        tot, cnt = 0.0, 0
        for j in order:
            k, idx = plan[j]
            c = cities[k]
            hist, fut = batch(c, idx.to(device))
            emb = tables[k] + torch.exp(log_vars[k] / 2) * torch.randn_like(tables[k])
            e, v = masked_abs(forward(model, c, emb, hist), fut)
            loss = e / v.clamp(min=1)
            if epoch > 5:
                kl = (-0.5 * torch.sum(1 + log_vars[k] - tables[k] ** 2 - log_vars[k].exp(), dim=-1)).mean()
                loss = loss + args.beta * kl
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 5.0)
            optim.step()
            tot, cnt = tot + float(e.detach()), cnt + int(v)
        sched.step()
        val = [evaluate(model, c, tables[k], "valid", device) for k, c in enumerate(cities)]
        score = float(np.mean(val))
        log.append({"epoch": epoch, "train_mae": tot / cnt, "valid_mae": val})
        state = {"model_state_dict": {k: x.detach().cpu() for k, x in model.state_dict().items()}}
        if score < best:
            best, best_epoch = score, epoch
            torch.save(state, os.path.join(args.out, "STID_best_val_MAE.pt"))
            torch.save({"tables": [t.detach().cpu() for t in tables], "log_vars": [t.detach().cpu() for t in log_vars], "sources": args.sources},
                       os.path.join(args.out, "tables.pt"))
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch} train {tot / cnt:.4f} valid {' '.join(f'{x:.4f}' for x in val)} elapsed {time.time() - t_start:.0f} s", flush=True)
    model.load_state_dict(torch.load(os.path.join(args.out, "STID_best_val_MAE.pt"), map_location=device)["model_state_dict"])
    best_tables = [t.to(device) for t in torch.load(os.path.join(args.out, "tables.pt"), map_location="cpu")["tables"]]
    info = {"sources": args.sources, "seed": args.seed, "beta": args.beta, "epochs": args.epochs, "best_epoch": best_epoch,
            "train_seconds": time.time() - t_start,
            "train_windows": {c["name"]: int(len(c["starts"]["train"])) for c in cities},
            "valid_mae": {c["name"]: evaluate(model, c, best_tables[k], "valid", device) for k, c in enumerate(cities)},
            "test_mae": {c["name"]: evaluate(model, c, best_tables[k], "test", device) for k, c in enumerate(cities)},
            "log": log}
    json.dump(info, open(os.path.join(args.out, "shared.json"), "w"), indent=2)
    print(json.dumps({k: x for k, x in info.items() if k != "log"}))
    torch.save(state, os.path.join(args.out, f"STID_{args.epochs}.pt"))          # the mark of a complete run
    return 0


if __name__ == "__main__":
    sys.exit(main())
