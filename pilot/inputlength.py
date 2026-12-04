"""STID with a longer input under BasicTS: the score of one run and the table (Survey/experiments/inputlength-plan.md).

Run from $NAS_ROOT/BasicTS with ~/basicts-venv (the config baselines/STID/input_length.py must be there):
  python <repo>/pilot/inputlength.py score --dataset PEMS04 --input-len 288 --seed 0 --ckpt <best checkpoint> --out <json>
  python <repo>/pilot/inputlength.py score ... --stock      the stored 12-step run of the stock config (no overlap): the check
  python <repo>/pilot/inputlength.py table --root <repo>/results/inputlength

score: the masked MAE of the best checkpoint on the test targets of the 12-step setting (the windows whose targets start at
step train+valid+12 or later; with overlap=True the first 11 test windows are before that and are dropped), over the horizon
and at steps 3, 6 and 12, and the same on the validation part.  It stores no forecast.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np


def _mae(pred, target, null_val):
    import torch
    mask = (~torch.isclose(target, torch.full_like(target, null_val), atol=5e-5, rtol=0.0)).double()
    return float((torch.abs(pred - target).double() * mask).sum() / mask.sum())


def score(a):
    import torch
    sys.path.insert(0, os.getcwd())
    from basicts.data import TimeSeriesForecastingDataset
    from basicts.scaler import ZScoreScaler
    from basicts.utils import get_regular_settings, load_dataset_desc
    import importlib.util                                           # pilot/ holds a module named baselines, so load by path
    feats = [0, 1, 2]
    if a.model == "stid":
        spec = importlib.util.spec_from_file_location("stid_arch", "baselines/STID/arch/__init__.py",
                                                      submodule_search_locations=["baselines/STID/arch"])
        mod = importlib.util.module_from_spec(spec); sys.modules["stid_arch"] = mod; spec.loader.exec_module(mod)
        STID = mod.STID
    rs = get_regular_settings(a.dataset)
    n = load_dataset_desc(a.dataset)["shape"][1]
    out_len, ratio, null = rs["OUTPUT_LEN"], rs["TRAIN_VAL_TEST_RATIO"], rs["NULL_VAL"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.model == "stid":
        model = STID(num_nodes=n, input_len=a.input_len, input_dim=3, embed_dim=32, output_len=out_len, num_layer=3,
                     if_node=True, node_dim=32, if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32,
                     time_of_day_size=288, day_of_week_size=7).to(dev)
    else:                                                           # stdmae | spatial | nopre: the model of baselines/STDMAE/long_history.py
        import importlib, types
        os.environ.update(STD_DATASET=a.dataset, STD_SEED=str(a.seed), STD_ARM=a.model)
        pkg = types.ModuleType("stdmae_pkg"); pkg.__path__ = ["baselines/STDMAE"]; sys.modules["stdmae_pkg"] = pkg
        cfg = importlib.import_module("stdmae_pkg.long_history")
        a.input_len, feats = cfg.INPUT_LEN, cfg.CFG.MODEL.FORWARD_FEATURES
        model = cfg.CFG.MODEL.ARCH(**cfg.CFG.MODEL.PARAM).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model_state_dict"])
    model.eval()
    sc = ZScoreScaler(a.dataset, ratio[0], rs["NORM_EACH_CHANNEL"], rs["RESCALE"])
    res = {"dataset": a.dataset, "model": a.model, "input_len": a.input_len, "seed": a.seed, "ckpt": a.ckpt}
    for mode in ("valid", "test"):
        ds = TimeSeriesForecastingDataset(a.dataset, ratio, mode, a.input_len, out_len, overlap=not a.stock)
        drop = 0 if (a.stock or mode == "valid") else 11
        preds, tgts = [], []
        with torch.no_grad():
            for i in range(drop, len(ds), a.batch):
                idx = range(i, min(i + a.batch, len(ds)))
                x = torch.tensor(np.stack([ds[j]["inputs"] for j in idx])).to(dev)
                y = torch.tensor(np.stack([ds[j]["target"] for j in idx]))[..., :1]
                x = sc.transform(x)[..., feats]
                p = model(history_data=x, future_data=None, batch_seen=None, epoch=None, train=False)
                preds.append(sc.inverse_transform(p).cpu())
                tgts.append(y)
        p, t = torch.cat(preds), torch.cat(tgts)
        res[mode] = {"windows": len(p), "MAE": _mae(p, t, null),
                     **{f"MAE_h{h}": _mae(p[:, h - 1], t[:, h - 1], null) for h in (3, 6, 12)}}
    tr = TimeSeriesForecastingDataset(a.dataset, ratio, "train", a.input_len, out_len, overlap=not a.stock)
    res["train_windows"] = len(tr)
    print("score", json.dumps(res))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


def table(a):
    rows = {}
    for f in sorted(glob.glob(os.path.join(a.root, "*_out12", "*", "s*.json"))):
        r = json.load(open(f))
        rows.setdefault((r["dataset"], r.get("model", "stid"), r["input_len"]), []).append(r)
    lines = ["| City | Model | Input steps | Seeds | Training windows | Validation MAE | Test MAE | h3 | h6 | h12 | Seconds per run | Seconds to the best epoch |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def ms(v):
        return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"

    for (d, m, L), rs in sorted(rows.items()):
        sec = [r["seconds"] for r in rs if "seconds" in r]
        best = [r["seconds_to_best"] for r in rs if "seconds_to_best" in r]
        cells = [d, m, str(L), str(len(rs)), str(rs[0]["train_windows"]), ms([r["valid"]["MAE"] for r in rs]),
                 ms([r["test"]["MAE"] for r in rs])]
        cells += [f"{np.mean([r['test'][k] for r in rs]):.3f}" for k in ("MAE_h3", "MAE_h6", "MAE_h12")]
        cells += [f"{np.mean(sec):.0f}" if sec else "", f"{np.mean(best):.0f}" if best else ""]
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    os.makedirs(os.path.join(a.root, "compare"), exist_ok=True)
    open(os.path.join(a.root, "compare", "LENGTHS.md"), "w").write(text)


def cost(a):
    """Add the seconds of the run to its json: the sum over the epochs of the training log, and the sum up to the best epoch."""
    r = json.load(open(a.out))
    tr, va = {}, {}
    for log in sorted(glob.glob(os.path.join(os.path.dirname(a.ckpt), "training_log_*.log"))):
        ep = None
        for line in open(log):
            m = re.search(r"Epoch (\d+) / \d+", line)
            if m:
                ep = int(m.group(1))
            m = re.search(r"Result <(train|val)>: \[.*?(train|val)/time: ([\d.]+) \(s\)", line)
            if m and ep is not None:
                (tr if m.group(1) == "train" else va)[ep] = float(m.group(3))
            m = re.search(r"val/MAE: ([\d.]+)", line)
            if m and ep is not None:
                r.setdefault("_val", {})[ep] = float(m.group(1))
    val = r.pop("_val", {})
    if tr and val:
        best = min(val, key=val.get)
        r["best_epoch"] = best
        r["seconds"] = sum(tr.values()) + sum(va.values())
        r["seconds_to_best"] = sum(v for e, v in tr.items() if e <= best) + sum(v for e, v in va.items() if e <= best)
    json.dump(r, open(a.out, "w"), indent=1)
    print("cost", {k: r.get(k) for k in ("best_epoch", "seconds", "seconds_to_best")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "table", "cost"])
    ap.add_argument("--dataset"); ap.add_argument("--input-len", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt"); ap.add_argument("--out"); ap.add_argument("--root"); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stock", action="store_true"); ap.add_argument("--model", default="stid", choices=["stid", "stdmae", "spatial", "nopre"])
    a = ap.parse_args()
    {"score": score, "table": table, "cost": cost}[a.cmd](a)
