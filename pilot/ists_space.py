"""The search space of ISTS (Xue et al. 2025), which is that of AutoST (Li et al. 2022), behind the interface of pilot.hand_models.HandNet.
Neither paper has public code: Survey/experiments/llmsearch-plan.md lists the choices that their text does not give."""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pilot.adjacency import adj_pack
from pilot.hand_models import IN_STEPS, N_TOD, HandNet, MAEHead, clock_indices
from pilot.paths import Root

SPACE = "ists_v1"
OPS = ("STP", "STT", "TTS")
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
SIZES = {"hidden": 64, "attn_dim": 64, "heads": 8, "ffn": 64, "order": 2, "dropout": 0.1, "adaptive_dim": 10}


class LinearAttention(nn.Module):
    def __init__(self, dim: int, attn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = nn.Linear(dim, attn_dim), nn.Linear(dim, attn_dim), nn.Linear(dim, attn_dim)
        self.out = nn.Linear(attn_dim, dim)

    def _split(self, x):
        B, N, T, _ = x.shape
        return x.reshape(B, N, T, self.heads, -1).transpose(2, 3)

    def forward(self, x):                         # [B, N, T, D], attention along T
        B, N, T, _ = x.shape
        q, k, v = self._split(self.q(x)), self._split(self.k(x)), self._split(self.v(x))
        # half precision loses the ratio of the two sums when a kernel value underflows
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = F.elu(q.float()) + 1, F.elu(k.float()) + 1, v.float()
            num = torch.einsum("bnhtk,bnhkv->bnhtv", q, torch.einsum("bnhtk,bnhtv->bnhkv", k, v))
            den = torch.einsum("bnhtk,bnhk->bnht", q, k.sum(dim=3))
            z = num / (den.unsqueeze(-1) + 1e-6)
        return self.out(z.transpose(2, 3).reshape(B, N, T, -1))


class HighOrder(nn.Module):
    def __init__(self, dim: int, n_supports: int, order: int):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(n_supports * dim, dim) for _ in range(order))

    def forward(self, x, supports):               # x [B, N, T, D], supports [S, N, N]
        for layer in self.layers:
            x = layer(torch.einsum("snm,bmtd->bntsd", supports.to(x.dtype), x).flatten(-2))
        return x


class Cell(nn.Module):
    def __init__(self, op: str, n_supports: int, s: dict):
        super().__init__()
        d = s["hidden"]
        self.op = op
        self.temporal = LinearAttention(d, s["attn_dim"], s["heads"])
        self.spatial = HighOrder(d, n_supports, s["order"])
        self.merge = nn.Linear(2 * d, d) if op == "STP" else None
        self.ff = nn.Sequential(nn.Linear(d, s["ffn"]), nn.ReLU(), nn.Dropout(s["dropout"]), nn.Linear(s["ffn"], d))
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(s["dropout"])

    def forward(self, x, supports):
        if self.op == "STT":
            z = self.temporal(self.spatial(x, supports))
        elif self.op == "TTS":
            z = self.spatial(self.temporal(x), supports)
        else:
            z = self.merge(torch.cat([self.spatial(x, supports), self.temporal(x)], dim=-1))
        x = self.n1(x + self.drop(z))
        return self.n2(x + self.drop(self.ff(x)))


class ISTSBody(nn.Module):
    def __init__(self, cells, num_nodes: int, horizon: int, clock: str, adjacency: np.ndarray, s: dict = SIZES):
        super().__init__()
        assert len(cells) == len(EDGES) and all(c in OPS for c in cells), cells
        assert tuple(adjacency.shape) == (num_nodes, num_nodes), (adjacency.shape, num_nodes)
        d = s["hidden"]
        self.clock = clock
        self.value = nn.Linear(1, d)
        self.position = nn.Parameter(torch.empty(IN_STEPS, d)); nn.init.xavier_uniform_(self.position)
        self.node = nn.Parameter(torch.empty(num_nodes, d)); nn.init.xavier_uniform_(self.node)
        self.tod, self.dow = nn.Embedding(N_TOD[clock], d), nn.Embedding(7, d)
        pack = adj_pack(np.asarray(adjacency, dtype=np.float32))
        self.register_buffer("fixed", torch.stack([pack["gcn"], pack["p_fwd"], pack["p_bwd"]]))
        self.e1 = nn.Parameter(torch.randn(num_nodes, s["adaptive_dim"]))
        self.e2 = nn.Parameter(torch.randn(num_nodes, s["adaptive_dim"]))
        self.cells = nn.ModuleList(Cell(op, self.fixed.shape[0] + 1, s) for op in cells)
        self.drop = nn.Dropout(s["dropout"])
        self.hidden = nn.Linear(d, d)
        self.regression = nn.Linear(IN_STEPS * d, horizon)

    def forward(self, values, feat):              # values [B, L, N], feat [B, L, F]
        tod, dow = clock_indices(feat, self.clock)
        h = self.value(values.transpose(1, 2).unsqueeze(-1)) + self.position + self.node[:, None] + (self.tod(tod) + self.dow(dow))[:, None]
        supports = torch.cat([self.fixed, F.softmax(F.relu(self.e1 @ self.e2.T), dim=1)[None].to(self.fixed.dtype)])
        states = [self.drop(h)]
        for j in range(1, 4):
            states.append(sum(cell(states[i], supports) for (i, k), cell in zip(EDGES, self.cells) if k == j))
        h = F.relu(self.hidden(F.relu(sum(states[1:]))))
        return self.regression(h.flatten(-2)).transpose(1, 2)                                # [B, H, N]


class ISTSNet(HandNet):
    def __init__(self, g: dict, dims: dict, adjacency: np.ndarray):
        nn.Module.__init__(self)
        self.num_nodes = int(dims["d_output"])
        self.body = ISTSBody(g["cells"], self.num_nodes, int(dims["n_prediction_steps"]), g.get("clock", "true"), adjacency)
        self.head = MAEHead()


def arch_id(cells) -> str:
    return "ists_" + "".join(str(OPS.index(c)) for c in cells)


def record(cells) -> dict:
    return {"arch_id": arch_id(cells), "genotype": {"space": SPACE, "cells": list(cells), "clock": "true", "head": "mae",
                                                     "graph": {"order": SIZES["order"]}}}


def sample(n: int, seed: int) -> list[dict]:
    return [record(c) for c in random.Random(seed).sample(list(itertools.product(OPS, repeat=len(EDGES))), n)]


def _ok(flag, msg: str) -> bool:
    print(f"  {'ok  ' if flag else 'FAIL'} {msg}")
    return bool(flag)


def check() -> bool:
    n, horizon, batch = 9, 12, 2
    A = np.triu((np.random.default_rng(0).random((n, n)) < 0.3).astype(np.float32), 1)
    A = A + A.T
    dims = {"d_output": n, "n_prediction_steps": horizon}
    torch.manual_seed(0)
    x = torch.cat([torch.randn(batch, 96, n), torch.rand(batch, 96, 3) - 0.5], dim=-1)
    target = torch.randn(batch, horizon, n)
    drawn = sample(30, 0)
    ok = _ok(len({arch_id(c) for c in itertools.product(OPS, repeat=len(EDGES))}) == 729, "729 architectures with distinct ids")
    ok &= _ok(len({r["arch_id"] for r in drawn}) == 30 and drawn == sample(30, 0), "a sample of 30 has no repeat and is equal for an equal seed")
    params = {}
    for cells in [(op,) * len(EDGES) for op in OPS] + [tuple(r["genotype"]["cells"]) for r in drawn[:3]]:
        g, name = record(cells)["genotype"], arch_id(cells)
        torch.manual_seed(1)
        net = ISTSNet(g, dims, A)
        params[cells] = sum(p.numel() for p in net.parameters())
        y = net(x)
        net.get_training_loss(target, y).backward()
        dead = [k for k, p in net.named_parameters() if p.grad is None or not bool(torch.isfinite(p.grad).all()) or float(p.grad.abs().sum()) == 0]
        ok &= _ok(tuple(y.shape) == (batch, horizon, n) and bool(torch.isfinite(y).all()), f"{name}: output {tuple(y.shape)}, finite, {params[cells]} weights")
        ok &= _ok(not dead, f"{name}: every weight tensor has a finite gradient that is not zero {dead[:4]}")
        torch.manual_seed(1)
        empty = ISTSNet(g, dims, np.zeros_like(A)).eval()
        net.eval()
        with torch.no_grad():
            y0, early = net(x), x.clone()
            early[:, :-IN_STEPS] = 0
            ok &= _ok(bool(torch.equal(y0, net(early))), f"{name}: the output reads the last {IN_STEPS} steps only")
            ok &= _ok(float((y0 - empty(x)).abs().max()) > 1e-6, f"{name}: the output changes when the graph has no edge")
    pure = [params[(op,) * len(EDGES)] for op in OPS]
    ok &= _ok(pure[0] > pure[1] == pure[2], f"weights of the pure architectures: STP {pure[0]}, STT {pure[1]}, TTS {pure[2]}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "sample"])
    Root.add_args(ap)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.step == "check":
        ok = check()
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    out = Root.from_args(args).archs_jsonl
    if out.exists():
        sys.exit(f"refusing: {out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in sample(args.n, args.seed)))
    print(f"wrote {out}: {args.n} architectures, seed {args.seed}")


if __name__ == "__main__":
    main()
