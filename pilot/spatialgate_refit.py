"""spatialgate, a gate over (window, sensor) cells that is fit again during the test period, read as a composite.

    python -m pilot.spatialgate_refit --set sd     # reads <root>/train_dump/{stid,full}/seed{0,1,2}/forecast_{val,test}.npy

Step 1, the check: the gate of pilot.spatialgate_neural (form cell, 28 epochs, fit on every validation window) is read on the test
split in blocks of one week.  In a group of blocks the composite takes the 25 % of the cells of the group with the highest
predicted gain.  The measure is the gain kept in the first 2 weeks minus the gain kept in the later weeks.
Step 2 runs only when that difference is 0.10 or more (--force runs it in any case; no line reads a forced run).  For each block a
gate is fit for 30 epochs on the 4 weeks of windows that end 24 windows before the block.  A validation window gives the label of
each cell; a test window gives the label of a random 10 % of its cells (row sample), or of each cell (row all_labels, no cost
claim).  Row sample: the composite takes the full model in the sampled cells and in the cells with the highest predicted gain of
the other cells; its share is the total of the two.
Output: <root>/tables/refit_weeks.md and .csv (step 1), refit_cells.md and .csv (step 2), refit_log.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pilot.datasets import npz_path
from pilot.spatialgate_neural import BATCH, GAP, WEEK, Gate, kept, load_split
from pilot.spatialgate_time import BASE, SEEDS, SHARES, SLOTS, top_cells

STATIC_EPOCHS, REFIT_EPOCHS, FIT_WEEKS, SAMPLE, DRIFT = 28, 30, 4, 0.10, 0.10
TOTALS = (0.20, 0.35, 0.60)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="spatialgate: a gate that is fit again during the test period")
    ap.add_argument("--set", required=True, choices=["sd", "gla"])
    ap.add_argument("--force", action="store_true", help="run step 2 when step 1 does not meet its line")
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = f"largest{args.set}"
    root = BASE / f"{ds}_h12"
    raw = np.load(npz_path(ds))["data"][:, :, 0].astype(np.float64)
    n_train = int(len(raw) * 0.6)
    mu, sd = raw[:n_train].mean(0), np.where(raw[:n_train].std(0) == 0, 1.0, raw[:n_train].std(0))
    miss = (raw == 0).astype(np.float32)
    z = np.where(raw == 0, 0.0, (raw - mu) / sd)
    senders = np.load(root / "data" / f"{ds}_senders.npy")
    num, den = np.zeros_like(z), np.zeros_like(z)
    for k in range(senders.shape[1]):
        ok = (raw[:, np.maximum(senders[:, k], 0)] != 0) & (senders[:, k] >= 0)[None]
        num += np.where(ok, z[:, np.maximum(senders[:, k], 0)], 0)
        den += ok
    zn = num / np.maximum(den, 1)
    N = raw.shape[1]

    Sv, Cv, rows_v, shared_v, own_v = load_split(root, "val", raw, mu, sd, z, miss, zn)
    St, Ct, rows_t, shared_t, own_t = load_split(root, "test", raw, mu, sd, z, miss, zn)
    Wv, Wt = len(rows_v), len(rows_t)
    n_seed = len(SEEDS)
    gain = lambda S, C: sum(S["stid"][i] - S["full"][i] for i in range(n_seed)) / n_seed / np.maximum(C, 1)     # noqa: E731
    rows = np.concatenate([rows_v, rows_t])
    C = np.concatenate([Cv, Ct])
    T = {"shared": torch.as_tensor(np.concatenate([shared_v, shared_t]), device=dev),
         "own": [torch.as_tensor(np.concatenate([own_v[i], own_t[i]]), device=dev) for i in range(n_seed)],
         "slot": torch.as_tensor(rows % SLOTS, device=dev), "dow": torch.as_tensor(((rows // SLOTS) + 1) % 7, device=dev),
         "g": torch.as_tensor(np.concatenate([gain(Sv, Cv), gain(St, Ct)]), dtype=torch.float32, device=dev),
         "ok": torch.as_tensor(C > 0, device=dev)}
    d_in = T["shared"].shape[-1] + T["own"][0].shape[-1]
    print(f"{ds}: {Wv} validation windows, {Wt} test windows, rows between the splits {rows_t[0] - rows_v[-1]}, {N} sensors, device {dev}", flush=True)

    @torch.no_grad()
    def predict(gate, seed_i, windows):
        gate.eval()
        out = []
        for a in range(0, len(windows), 256):
            w = torch.as_tensor(windows[a:a + 256], device=dev)
            out.append(gate(torch.cat([T["shared"][w], T["own"][seed_i][w]], dim=-1), T["slot"][w], T["dow"][w]).float().cpu().numpy())
        return np.concatenate(out)

    def fit(gate_seed, windows, epochs, label):
        """label [W_all, N] bool: the cells whose gain is known to the fit."""
        torch.manual_seed(gate_seed)
        gen = torch.Generator().manual_seed(gate_seed)
        gate = Gate(N, d_in, False).to(dev)
        opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
        wt = torch.as_tensor(windows, device=dev)
        scale = T["g"][wt][label[wt]].std()
        loss_fn = nn.HuberLoss(delta=1.0)
        for _ in range(epochs):
            gate.train()
            order = torch.randperm(len(windows), generator=gen)
            for a in range(0, len(order), BATCH):
                w = wt[order[a:a + BATCH].to(dev)]
                i = int(torch.randint(n_seed, (1,), generator=gen))
                pred = gate(torch.cat([T["shared"][w], T["own"][i][w]], dim=-1), T["slot"][w], T["dow"][w])
                ok = label[w]
                loss = loss_fn(pred[ok], T["g"][w][ok] / scale)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return gate

    starts = list(range(0, Wt, WEEK))
    if Wt - starts[-1] < WEEK // 2:
        starts.pop()
    blocks = [np.arange(a, b) for a, b in zip(starts, starts[1:] + [Wt])]
    test_w = Wv + np.arange(Wt)
    (root / "tables").mkdir(exist_ok=True)
    t0 = time.time()

    # step 1: the gate of the validation split, per week of the test split
    rows1, static, diff = [], [], []
    for i, s in enumerate(SEEDS):
        pred = predict(fit(s, np.arange(Wv), STATIC_EPOCHS, T["ok"]), i, test_w)
        static.append(pred)
        Sb, Sf = St["stid"][i], St["full"][i]
        whole = kept(pred, Sb, Sf, Ct)[0.25]
        groups = {f"windows_{b[0]}_{b[-1]}": b for b in blocks}                  # one block is one week
        groups["first_2_weeks"], groups["later_weeks"] = np.concatenate(blocks[:2]), np.concatenate(blocks[2:])
        for name, w in groups.items():
            total = Ct[w].sum()
            k25 = kept(pred[w], Sb[w], Sf[w], Ct[w])[0.25][0]
            rows1.append({"group": name, "seed": s, "windows": len(w), "base": Sb[w].sum() / total, "full": Sf[w].sum() / total, "kept_025": k25})
        diff.append(rows1[-2]["kept_025"] - rows1[-1]["kept_025"])
        print(f"step 1 seed {s}: whole test split kept {whole[0]:.3f}, mae {whole[1]:.4f}; first 2 weeks minus later weeks {diff[-1]:+.3f} ({time.time() - t0:.0f} s)", flush=True)
    d1 = pd.DataFrame(rows1)
    d1.to_csv(root / "tables" / "refit_weeks.csv", index=False, float_format="%.6g")
    g1 = d1.groupby("group", sort=False).agg(windows=("windows", "first"), base=("base", "mean"), full=("full", "mean"), kept=("kept_025", "mean"),
                                             sd=("kept_025", "std")).reset_index()
    drift = float(np.mean(diff))
    run2 = drift >= DRIFT
    lines = ["| windows | count | base MAE | full MAE | gain kept at 0.25 | sd of 3 seeds |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.group} | {r.windows} | {r.base:.3f} | {r.full:.3f} | {r.kept:.3f} | {r.sd:.3f} |" for r in g1.itertuples()]
    (root / "tables" / "refit_weeks.md").write_text(
        f"# {ds}: the gate of the validation split, per week of the test split\n\nForm cell, {STATIC_EPOCHS} epochs, fit on every validation "
        f"window; in each group the composite takes the 25 % of its cells with the highest predicted gain; mean of 3 seeds.  First 2 weeks "
        f"minus later weeks: {drift:+.3f} (seeds {', '.join(f'{d:+.3f}' for d in diff)}); the line of step 2 is {DRIFT:.2f} or more: "
        f"{'met' if run2 else 'not met'}.\n\n" + "\n".join(lines) + "\n")
    print(g1.to_string(index=False), flush=True)
    print(f"step 1: first 2 weeks minus later weeks {drift:+.3f}; step 2 {'runs' if run2 else 'does not run by its line'}", flush=True)
    log = {"drift": drift, "drift_seeds": diff, "step2_by_line": bool(run2), "forced": bool(args.force and not run2), "blocks": [len(b) for b in blocks]}
    if not (run2 or args.force):
        log["seconds"] = time.time() - t0
        json.dump(log, open(root / "tables" / "refit_log.json", "w"), indent=1)
        return 0

    # step 2: a gate per block, fit on the 4 weeks before it
    rows2 = []
    for i, s in enumerate(SEEDS):
        sample = torch.zeros_like(T["ok"])
        sample[Wv:] = torch.as_tensor(np.random.default_rng(s).random((Wt, N)) < SAMPLE, device=dev)
        labels = {"sample": T["ok"] & sample, "all_labels": T["ok"].clone()}
        labels["sample"][:Wv] = T["ok"][:Wv]
        pred = {name: np.zeros((Wt, N), dtype=np.float32) for name in labels}
        for b in blocks:
            end = Wv + b[0] - GAP
            for name, lab in labels.items():
                pred[name][b] = predict(fit(s, np.arange(end - FIT_WEEKS * WEEK, end), REFIT_EPOCHS, lab), i, Wv + b)
        Sb, Sf = St["stid"][i], St["full"][i]
        valid, total = Ct > 0, Ct.sum()
        base, full = Sb.sum() / total, Sf.sum() / total
        samp = sample[Wv:].cpu().numpy()
        rows2.append({"score": "base", "share": 0.0, "seed": s, "mae": base, "gain_kept": 0.0})
        rows2.append({"score": "full", "share": 1.0, "seed": s, "mae": full, "gain_kept": 1.0})
        for share in TOTALS:                                                         # the sampled cells first, then the gate
            zc = top_cells(np.where(samp, np.inf, pred["sample"]), valid, share)
            mae = (Sf[zc].sum() + Sb[~zc].sum()) / total
            rows2.append({"score": "refit_sample", "share": share, "seed": s, "mae": mae, "gain_kept": (base - mae) / (base - full)})
        for name, sc in (("refit_all_labels", pred["all_labels"]), ("static", static[i])):
            for share, (kp, mae) in kept(sc, Sb, Sf, Ct).items():
                rows2.append({"score": name, "share": share, "seed": s, "mae": mae, "gain_kept": kp})
        zc = samp & valid
        mae = (Sf[zc].sum() + Sb[~zc].sum()) / total
        rows2.append({"score": "sample_only", "share": SAMPLE, "seed": s, "mae": mae, "gain_kept": (base - mae) / (base - full)})
        print(f"step 2 seed {s} done ({time.time() - t0:.0f} s)", flush=True)
    d2 = pd.DataFrame(rows2)
    d2.to_csv(root / "tables" / "refit_cells.csv", index=False, float_format="%.6g")
    g2 = d2.groupby(["score", "share"], sort=False).agg(mae=("mae", "mean"), sd=("mae", "std"), gain_kept=("gain_kept", "mean")).reset_index()
    full_mae, sigma = float(g2.loc[g2.score == "full", "mae"].iloc[0]), float(g2.loc[g2.score == "full", "sd"].iloc[0])
    g2["above_full_in_sigma"] = (g2["mae"] - full_mae) / sigma
    lines = ["| score | share of module calls | test MAE | sd of 3 seeds | gain kept | above the full model, in sigma_seed |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.score} | {r.share:.2f} | {r.mae:.3f} | {r.sd:.3f} | {r.gain_kept:.3f} | {r.above_full_in_sigma:.1f} |" for r in g2.itertuples()]
    (root / "tables" / "refit_cells.md").write_text(
        f"# {ds}: composite with a gate that is fit again for each week of the test split\n\nTest split; form cell, {REFIT_EPOCHS} epochs, "
        f"fit on the {FIT_WEEKS} weeks that end {GAP} windows before the block; sigma_seed of the full model {sigma:.3f}.  refit_sample: "
        f"labels of a random {SAMPLE:.0%} of the cells of a test window, and the share holds the sampled cells.  refit_all_labels: the "
        f"label of each cell (the module runs in each cell; no cost claim).  static: the gate of the validation split.  sample_only: the "
        f"sampled cells alone.{'  Step 1 did not meet its line; this run was forced and no line reads it.' if not run2 else ''}\n\n"
        + "\n".join(lines) + "\n")
    print(g2.to_string(index=False))
    log["seconds"] = time.time() - t0
    json.dump(log, open(root / "tables" / "refit_log.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
