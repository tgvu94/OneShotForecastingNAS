"""localfit: the bars of a fit at a new city with a few days of data (Survey/experiments/localfit-plan.md).

    cd $NAS_ROOT/BasicTS && python $NAS_ROOT/OneShotForecastingNAS/pilot/localfit.py stid --datasets PEMS04 PEMS08 \
        --days 1 3 7 14 28 --seeds 0 1 2 --out $NAS_ROOT/OneShotForecastingNAS/results/localfit
    python pilot/localfit.py chronos --dataset pems04 --forecast <forecast_test.npy> --out results/localfit/pems04_h12/chronos2_joint.json
    python pilot/localfit.py table --root results/localfit --out results/localfit/compare/BARS.md

One score for every row: the masked MAE in the raw unit over every valid target (a raw 0 is not valid) of the test part, the
last 20 % of the record, 12 steps in and 12 steps out.  This is the standard split of [cini2023taming] and the test part of BasicTS.
stid    STID of pilot/basicts_stid_budget.py (the first b days of the record; early stop on the last fifth of the budget):
        the checkpoint with the best early-stop MAE, on the test part.  No GPU is necessary.
chronos the stored forecast of pilot.fmroute chronos (zero-shot Chronos-2, joint group, context of one week).
embed   STID on the full training part and the fits of the embedding table alone on b days with these weights frozen
        (pilot/basicts_stid_embedfit.py; Section 7 of the plan), on the test part.
table   the published rows of the reference (R), Chronos-2 (C), STID on the full training part (T, from the stored runs of
        inputlength) and STID on b days, with lines A and B of the plan.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

H = 12
CITY = {"PEMS04": "pems04", "PEMS08": "pems08", "METR-LA": "metrla", "PEMS-BAY": "pemsbay"}
# [cini2023taming], Tables 10 and 12, "Testing on the standard split": the lowest of the six embedding rows per budget (mean, sd of 5 runs)
PUBLISHED = {"pems04": {"2 weeks": (19.70, 0.06), "1 week": (19.96, 0.11), "3 days": (20.62, 0.09), "1 day": (21.28, 0.06)},
             "pems08": {"2 weeks": (15.21, 0.03), "1 week": (15.27, 0.06), "3 days": (15.70, 0.06), "1 day": (16.19, 0.12)}}
# STID under the stock BasicTS config on the full training part, 12 input steps, 5 seeds (results/inputlength/compare/LENGTHS.md)
FULL = {"pems04": (18.4428, 0.0403), "pems08": (14.1999, 0.0214)}
TRAIN_SHARE = {"METR-LA": 0.7, "PEMS-BAY": 0.7}         # the training share of the BasicTS split; 0.6 at the PeMS flow sets
FULL_DAYS = {"pems04": "35.4", "pems08": "37.2"}        # 60 % of the record, in days


def cmd_stid(args) -> int:
    import torch
    sys.path = [os.getcwd()] + [p for p in sys.path if os.path.realpath(p or ".") != os.path.dirname(os.path.realpath(__file__))]
    from baselines.STID.arch import STID
    for ds in args.datasets:
        shape = tuple(json.load(open(f"datasets/{ds}/desc.json"))["shape"])
        data = np.memmap(f"datasets/{ds}/data.dat", dtype="float32", mode="r", shape=shape)
        n, N = shape[0], shape[1]
        test_len = int(n * 0.2)
        start = n - test_len
        d = os.path.join(args.out, f"{CITY[ds]}_h12", "stid")
        os.makedirs(d, exist_ok=True)
        w = test_len - 2 * H + 1
        y = np.asarray(data[start:, :, 0])[(np.arange(w)[:, None] + H + np.arange(H)[None])]
        v = y != 0
        for b in args.days:
            fit_rows = int(288 * b * 0.8)
            tr = np.asarray(data[:fit_rows, :, 0])
            mean, std = float(tr.mean()), float(tr.std())
            seg = torch.from_numpy(np.array(data[start:, :, :3]))
            seg[..., 0] = (seg[..., 0] - mean) / std
            for seed in args.seeds:
                folders = sorted(glob.glob(f"checkpoints/STID_budget/{ds}/days{b}_s{seed}/*/"))
                if not folders or not os.path.exists(os.path.join(folders[-1], "STID_best_val_MAE.pt")):
                    print(f"absent: {ds} days {b} seed {seed}")
                    continue
                state = torch.load(os.path.join(folders[-1], "STID_best_val_MAE.pt"), map_location="cpu")
                model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True,
                             node_dim=32, if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288,
                             day_of_week_size=7)
                model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
                model.eval()
                pred = np.empty((w, H, N), dtype=np.float32)
                with torch.no_grad():
                    for a in range(0, w, 256):
                        idx = torch.arange(a, min(a + 256, w))
                        hist = seg[idx[:, None] + torch.arange(H)[None]]
                        fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                        fut[..., 0] = 0.0                                       # the runner hands no label to the model
                        p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                        pred[a:a + len(idx)] = (p[..., 0] * std + mean).numpy()
                err = np.where(v, np.abs(pred.astype(np.float64) - y), 0.0)
                info = {"dataset": CITY[ds], "days": b, "seed": seed, "run": folders[-1], "test_windows": int(w),
                        "best_epoch": state.get("epoch") if isinstance(state, dict) else None,
                        "train_windows": int(max(fit_rows - 2 * H + 1, 0)), "rows_of_the_budget": 288 * b,
                        "mae": float(err.sum() / v.sum()),
                        "mae_steps_3_6_12": [float(err[:, h].sum() / v[:, h].sum()) for h in (2, 5, 11)]}
                json.dump(info, open(os.path.join(d, f"days{b}_seed{seed}.json"), "w"), indent=2)
                print(json.dumps(info))
    return 0


def cmd_chronos(args) -> int:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    from pilot.fmroute import HORIZON, WINDOW, load_raw, split_rows
    raw = load_raw(args.dataset)
    rows = split_rows(len(raw), WINDOW, HORIZON, "test")
    y = raw[rows[:, None] + np.arange(HORIZON)[None], :, 0].astype(np.float64)
    f = np.asarray(np.load(args.forecast, mmap_mode="r"), dtype=np.float64)
    assert f.shape == y.shape, (f.shape, y.shape)
    v = y != 0
    err = np.where(v, np.abs(f - y), 0.0)
    info = {"dataset": args.dataset, "forecast": args.forecast, "test_windows": int(len(rows)), "valid_share": float(v.mean()),
            "mae": float(err.sum() / v.sum()), "mae_steps_3_6_12": [float(err[:, h].sum() / v[:, h].sum()) for h in (2, 5, 11)]}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(info, open(args.out, "w"), indent=2)
    print(json.dumps(info))
    return 0


def cmd_embed(args) -> int:
    """The test MAE of STID on the full training part and of the fits of the embedding table alone (pilot/basicts_stid_embedfit.py)."""
    import torch
    sys.path = [os.getcwd()] + [p for p in sys.path if os.path.realpath(p or ".") != os.path.dirname(os.path.realpath(__file__))]
    from baselines.STID.arch import STID
    for ds in args.datasets:
        shape = tuple(json.load(open(f"datasets/{ds}/desc.json"))["shape"])
        data = np.memmap(f"datasets/{ds}/data.dat", dtype="float32", mode="r", shape=shape)
        n, N = shape[0], shape[1]
        test_len = int(n * 0.2)
        start = n - test_len
        d = os.path.join(args.out, f"{CITY[ds]}_h12", "embed")
        os.makedirs(d, exist_ok=True)
        w = test_len - 2 * H + 1
        y = np.asarray(data[start:, :, 0])[(np.arange(w)[:, None] + H + np.arange(H)[None])]
        v = y != 0
        tr = np.asarray(data[:int(n * TRAIN_SHARE.get(ds, 0.6)), :, 0])                      # the scaler of the frozen weights: the full training part
        mean, std = float(tr.mean()), float(tr.std())
        seg = torch.from_numpy(np.array(data[start:, :, :3]))
        seg[..., 0] = (seg[..., 0] - mean) / std
        for reg, seed, b in ((r, s_, b_) for r in args.regs for s_ in args.seeds for b_ in [0] + list(args.days)):
            if True:
                rt = "" if reg == "none" else f"_{reg}"
                tag = f"days{b}{rt}_s{seed}" if b else f"full{rt}_s{seed}"
                folders = sorted(glob.glob(f"checkpoints/STID_embedfit/{ds}/{tag}/*/"))
                if not folders or not os.path.exists(os.path.join(folders[-1], "STID_best_val_MAE.pt")):
                    print(f"absent: {ds} {tag}")
                    continue
                state = torch.load(os.path.join(folders[-1], "STID_best_val_MAE.pt"), map_location="cpu")
                model = STID(num_nodes=N, input_len=H, input_dim=3, embed_dim=32, output_len=H, num_layer=3, if_node=True,
                             node_dim=32, if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32, time_of_day_size=288,
                             day_of_week_size=7)
                state = state["model_state_dict"] if "model_state_dict" in state else state
                if "table" in state:                                    # a run with a regulariser: the table (the mean) is the embedding
                    state = {("node_emb" if k == "table" else k): x for k, x in state.items() if k not in ("log_var", "centroids", "scores")}
                if "node_emb" not in state:                             # shared weights of other cities: no table of this city
                    state = {**state, "node_emb": torch.zeros(N, 32)}
                def forecast_error(st):
                    model.load_state_dict(st)
                    model.eval()
                    pred = np.empty((w, H, N), dtype=np.float32)
                    with torch.no_grad():
                        for a in range(0, w, 256):
                            idx = torch.arange(a, min(a + 256, w))
                            hist = seg[idx[:, None] + torch.arange(H)[None]]
                            fut = seg[idx[:, None] + H + torch.arange(H)[None]].clone()
                            fut[..., 0] = 0.0
                            p = model(history_data=hist, future_data=fut, batch_seen=None, epoch=None, train=False)
                            pred[a:a + len(idx)] = (p[..., 0] * std + mean).numpy()
                    return np.where(v, np.abs(pred.astype(np.float64) - y), 0.0)
                zero = None
                if not b:                                               # control: the weights of the full training part with a table of zeros, no fit
                    zero = float(forecast_error({**state, "node_emb": torch.zeros_like(state["node_emb"])}).sum() / v.sum())
                err = forecast_error(state)
                fit_rows = int(288 * b * 0.8)
                info = {"dataset": CITY[ds], "days": b, "seed": seed, "reg": reg, "run": folders[-1], "test_windows": int(w),
                        "train_windows": int(max(fit_rows - 2 * H + 1, 0)) if b else None,
                        "fitted_weights": int(N * 32) if b else int(sum(x.numel() for x in model.parameters())),
                        "mae": float(err.sum() / v.sum()), "mae_zero_table": zero,
                        "mae_steps_3_6_12": [float(err[:, h].sum() / v[:, h].sum()) for h in (2, 5, 11)]}
                json.dump(info, open(os.path.join(d, f"{tag}.json"), "w"), indent=2)
                print(json.dumps(info))
    return 0


def cmd_table(args) -> int:
    lines = ["# localfit: the bars on the standard test split", "",
             "Masked MAE in the raw unit (flow), every valid target of the last 20 % of the record, 12 steps in and 12 out.",
             "R: the best published row of [cini2023taming] per budget (5 runs).  C: zero-shot Chronos-2, joint group, context of one week.",
             "T: STID on the full training part (5 seeds, stored runs of inputlength).  STID on b days: the first b days of the record,",
             "early stop on the last fifth of the budget; mean and standard deviation over the seeds.", ""]
    for city in sorted(PUBLISHED):
        root = os.path.join(args.root, f"{city}_h12")
        cfile = os.path.join(root, "chronos2_joint.json")
        c = json.load(open(cfile))["mae"] if os.path.exists(cfile) else None
        t, tsd = FULL[city]
        r, rsd = PUBLISHED[city]["2 weeks"]
        lines += [f"## {city}", "", "| Row | Days of training data at the city | Test MAE | Against T |", "|---|---|---|---|",
                  f"| T, STID on the full training part | {FULL_DAYS[city]}, and the validation part | {t:.3f} ± {tsd:.3f} | |"]
        if c is not None:
            lines.append(f"| C, Chronos-2, zero-shot | 0 | {c:.3f} | {100 * (c / t - 1):+.2f} % |")
        for k, (m, sd) in PUBLISHED[city].items():
            lines.append(f"| R, reference, published, {k} | {k}, and one week for validation | {m:.2f} ± {sd:.2f} | {100 * (m / t - 1):+.2f} % |")
        by = {}
        for f in sorted(glob.glob(os.path.join(root, "stid", "days*_seed*.json"))):
            j = json.load(open(f))
            by.setdefault(j["days"], []).append(j["mae"])
        for b in sorted(by):
            a = np.array(by[b])
            sd = a.std(ddof=1) if len(a) > 1 else 0.0
            lines.append(f"| STID on {b} days ({len(a)} seeds) | {b} | {a.mean():.3f} ± {sd:.3f} | {100 * (a.mean() / t - 1):+.2f} % |")
        em = {}
        for f in sorted(glob.glob(os.path.join(root, "embed", "*.json"))):
            j = json.load(open(f))
            em.setdefault((j.get("reg", "none"), j["days"]), []).append(j["mae"])
        o_read = {}
        m_read = "stop"
        for reg, b in sorted(em):
            a = np.array(em[(reg, b)])
            sd = a.std(ddof=1) if len(a) > 1 else 0.0
            name = {"none": "no regulariser", "var": "variational regulariser", "varlow": "variational regulariser with 0.01 KL", "clu": "clustering regulariser",
                    "shared": "variational regulariser with 0.01 KL"}[reg]
            row = f"Oracle, {name}: the embedding table alone on {b} days" if b else f"Frozen weights of the oracle, {name}: STID on the full training part"
            if reg == "shared":
                row = (f"Shared weights of other cities, {name}: the embedding table alone on {b} days" if b
                       else f"Shared weights of other cities, {name}: a table of zeros, no fit")
            lines.append(f"| {row} ({len(a)} seeds) | {b if (b or reg == 'shared') else FULL_DAYS[city]} | {a.mean():.3f} ± {sd:.3f} | {100 * (a.mean() / t - 1):+.2f} % |")
            if reg == "shared" and 0 < b <= 14 and c is not None and a.mean() < c - 2 * sd and b in by and a.mean() < np.mean(by[b]):
                m_read = "pass"
            if 0 < b <= 14 and c is not None and a.mean() < c - 2 * sd:
                o_read[reg] = "case"
            elif b == 14 and c is not None:
                o_read.setdefault(reg, "no case")
        lines.append("")
        if "shared" in o_read:
            del o_read["shared"]
            lines += [f"Line M at {city}: the fit on shared weights of other cities at 14 days or less against C ({c:.3f}) and against STID on the same days: **{m_read}**.", ""]
        for reg in sorted(o_read):
            lines += [f"Line O at {city}, regulariser {reg}: the oracle at 14 days or less against C ({c:.3f}): **{o_read[reg]}**.", ""]
        if c is not None:
            a_read = "room" if r < c - 2 * rsd else ("behind the frozen model" if c < r - 2 * rsd else "level")
            b_read = "room" if c > 1.02 * t else "no room"
            lines += [f"Line A at {city}: R at 2 weeks is {r:.2f}, C is {c:.3f}: **{a_read}**.",
                      f"Line B at {city}: C is {100 * (c / t - 1):+.2f} % against T: **{b_read}**.", ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(lines))
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stid")
    p.add_argument("--datasets", nargs="+", required=True, choices=sorted(CITY))
    p.add_argument("--days", nargs="+", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out", required=True)
    p = sub.add_parser("embed")
    p.add_argument("--datasets", nargs="+", required=True, choices=sorted(CITY))
    p.add_argument("--days", nargs="+", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--regs", nargs="+", default=["none"], choices=["none", "var", "varlow", "clu", "shared"])
    p.add_argument("--out", required=True)
    p = sub.add_parser("chronos")
    p.add_argument("--dataset", required=True)
    p.add_argument("--forecast", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("table")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"stid": cmd_stid, "embed": cmd_embed, "chronos": cmd_chronos, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
