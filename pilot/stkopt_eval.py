"""One training of STMeta (UCTB, the toolbox of the authors of STKOpt) for one knowledge configuration, inside the TensorFlow 1
container (Survey/experiments/stkopt-plan.md, Section 3.2).

  python -m pilot.stkopt_eval one    --city metrla --cfg '<json>' --epochs 37 --seed 0 --out f.json [--fit-part train]
  python -m pilot.stkopt_eval uctb   --city metrla --seed 0 --out f.json [--fit-part full]     # R1: the default knowledge of UCTB
  python -m pilot.stkopt_eval export --city metrla --out f.npz                               # the arrays of the split, for STID

Protocol (the paper, Appendix A): the series are averaged to 60-minute slots (UCTB MergeIndex 12, MergeWay average), test 20 %
(UCTB split), one step ahead, RMSE and MAE on the raw scale.  STMeta: UCTB Experiments/STMeta/STMeta_v1.model.yml (GCLSTM, gal
merges), lr 1e-5 and the early stop of the UCTB data files (t-test, length 400, p 0.1); batch size 64 (METR-LA, PEMS-BAY) and
16 (LargeST-SD) as in Appendix A.3.4.

Validation.  The search reads the RMSE on a held-out part of the train split: the last V train samples, V fixed per city so that
every configuration is scored on the same slots (V = 10 % of the train slots after four weeks of history).  --fit-part train
fits on the train samples before that part (UCTB keeps its own internal 10 % for its early stop and its checkpoint);
--fit-part full fits on the whole train split, as UCTB Experiments/STMeta/STMeta_Obj.py does (its validation RMSE then reads
training data, so it is reported and never used to choose).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import types

import numpy as np

CITIES = {   # UCTB dataset and city names; data files <dataset>_<city>.pkl in $STKOPT_DATA
    "metrla": dict(dataset="METR", city="LA", batch=64, thr_dist=5500, thr_corr=0.73),
    "pemsbay": dict(dataset="PEMS", city="BAY", batch=64, thr_dist=5500, thr_corr=0.63),
    "largestsd": dict(dataset="LargeST", city="SD", batch=16, thr_dist=5500, thr_corr=0.63, merge=4),   # 15-minute source file
}
UCTB_DEFAULT = dict(lc=6, ld=7, lw=4)      # closeness_len, period_len, trend_len of the UCTB data files of METR-LA and PEMS-BAY
STMETA_V1 = dict(st_method="GCLSTM", temporal_merge="gal", graph_merge="gal", gcn_k=1, gcn_layers=1, gclstm_layers=1,
                 num_hidden_units=64, num_dense_units=32, graph_merge_gal_units=64, graph_merge_gal_num_heads=2,
                 temporal_merge_gal_units=64, temporal_merge_gal_num_heads=2)
LR, EARLY_LEN, EARLY_P = 1e-5, 400, 0.1
HISTORY_MAX = 4 * 7 * 24                   # four weeks of hourly slots: the longest history of the search space


def uctb_import():
    """Import the parts of UCTB that STMeta needs without UCTB/__init__.py and UCTB/model/__init__.py, which import every model
    of the toolbox (mxnet, torch, xgboost ...).  STMeta.py imports keras and does not use it."""
    if not hasattr(np, "_core"):            # LargeST_SD.pkl is written by numpy 2 (pilot.stkopt_data); the container has numpy 1
        import numpy.core.multiarray, numpy.core.numeric
        for name in ("", ".multiarray", ".numeric"):
            sys.modules.setdefault("numpy._core" + name, sys.modules["numpy.core" + name])
    root = os.path.join(os.environ["STKOPT_UCTB"], "UCTB")
    for name, sub in (("UCTB", ""), ("UCTB.model", "model"), ("UCTB.train", "train")):   # train/__init__ imports torch
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(root, sub) if sub else root]
        sys.modules[name] = m
    sys.modules.setdefault("keras", types.ModuleType("keras"))
    from UCTB.dataset import NodeTrafficLoader
    from UCTB.model.STMeta import STMeta
    from UCTB.preprocess.GraphGenerator import GraphGenerator
    from UCTB.preprocess.time_utils import is_work_day_america
    return NodeTrafficLoader, STMeta, GraphGenerator, is_work_day_america


def load(city, lc, ld, lw, workday="america"):
    NodeTrafficLoader, _, _, workday_america = uctb_import()
    if workday == "china":                  # the parser that UCTB Experiments/STMeta/STMeta_Obj.py uses for every non-bike dataset
        from UCTB.preprocess.time_utils import is_work_day_china as workday_parser
    else:
        workday_parser = workday_america
    c = CITIES[city]
    return NodeTrafficLoader(dataset=c["dataset"], city=c["city"], data_range="all", train_data_length="all", test_ratio=0.2,
                             closeness_len=int(lc), period_len=int(ld), trend_len=int(lw), normalize=True, with_tpe=False,
                             workday_parser=workday_parser, data_dir=os.environ["STKOPT_DATA"], MergeIndex=c.get("merge", 12), MergeWay="average")


def n_val(loader):
    return int(0.1 * (len(loader.train_data) - HISTORY_MAX))


def lat_lng(loader):
    return np.array([[float(x) for x in e[2:4]] for e in loader.dataset.node_station_info])[loader.traffic_data_index]


def haversine_matrix(ll):
    lat, lng = np.radians(ll[:, 0])[:, None], np.radians(ll[:, 1])[:, None]
    a = np.sin((lat - lat.T) / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lng - lng.T) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def share_mask(score, eps, largest):
    """Edges of the eps share of the off-diagonal pairs with the largest (or smallest) score."""
    n = len(score)
    off = ~np.eye(n, dtype=bool)
    vals = score[off]
    k = max(1, int(round(eps * vals.size)))
    cut = np.sort(vals)[::-1][k - 1] if largest else np.sort(vals)[k - 1]
    return ((score >= cut) if largest else (score <= cut)) & off


def knowledge_graphs(loader, cfg):
    """Appendix A.3.1: the distance graph (Gaussian kernel, weighted, or binarized) and the correlation graph (|Pearson| on the
    last 30 days of the train split, as UCTB GraphGenerator; weighted, or binarized at the eps share)."""
    _, _, GraphGenerator, _ = uctb_import()
    graphs = []
    if cfg["use_dist"]:
        dist = haversine_matrix(lat_lng(loader))
        mask = share_mask(dist, cfg["eps_dist"], largest=False)
        if cfg["type_dist"] == "weighted":
            sigma = dist[~np.eye(len(dist), dtype=bool)].std()
            graphs.append(np.where(mask, np.exp(-(dist / sigma) ** 2), 0.0))
        else:
            graphs.append(mask.astype(np.float64))
    if cfg["use_corr"]:
        recent = loader.train_data[-30 * int(loader.daily_slots):]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.nan_to_num(np.corrcoef(recent.T)))
        np.fill_diagonal(corr, 0.0)
        if cfg["type_corr"] == "weighted":
            graphs.append(corr)
        else:
            graphs.append(share_mask(corr, cfg["eps_corr"], largest=True).astype(np.float64))
    return np.array([GraphGenerator.adjacent_to_laplacian(g.copy()) for g in graphs], dtype=np.float32)


def uctb_graphs(loader, city):
    _, _, GraphGenerator, _ = uctb_import()
    c = CITIES[city]
    return GraphGenerator(graph="Distance-Correlation", data_loader=loader, threshold_distance=c["thr_dist"],
                          threshold_correlation=c["thr_corr"]).LM


def split(loader, fit_part):
    v = n_val(loader)
    fields = ("closeness", "period", "trend", "y", "ef")
    tr = {f: getattr(loader, "train_" + f) for f in fields}
    val = {f: a[-v:] for f, a in tr.items()}
    fit = tr if fit_part == "full" else {f: a[:-v] for f, a in tr.items()}
    return fit, val


def train_eval(loader, LM, city, epochs, seed, fit_part="train", batch=None, curve=None):
    import tensorflow as tf
    _, STMeta, _, _ = uctb_import()
    np.random.seed(seed)
    import random
    random.seed(seed)
    fit, val = split(loader, fit_part)
    batch = int(batch or CITIES[city]["batch"])
    work = tempfile.mkdtemp(prefix="stmeta_", dir=os.environ.get("SLURM_TMPDIR") or None)
    t0 = time.time()
    try:
        model = STMeta(num_node=loader.station_number, num_graph=LM.shape[0], external_dim=loader.external_dim,
                       closeness_len=loader.closeness_len, period_len=loader.period_len, trend_len=loader.trend_len,
                       input_dim=1, lr=LR, code_version="run", model_dir=work, gpu_device=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                       **STMETA_V1)
        with model._graph.as_default():
            tf.set_random_seed(seed)
        model.build()
        seq = lambda d: max(len(d["closeness"]), len(d["period"]), len(d["trend"]))
        hist = model.fit(closeness_feature=fit["closeness"], period_feature=fit["period"], trend_feature=fit["trend"],
                         laplace_matrix=LM, target=fit["y"], external_feature=fit["ef"], sequence_length=seq(fit),
                         output_names=("loss",), evaluate_loss_name="loss", op_names=("train_op",),
                         batch_size=batch, max_epoch=int(epochs), validate_ratio=0.1,
                         early_stop_method="t-test", early_stop_length=EARLY_LEN, early_stop_patience=EARLY_P,
                         verbose=bool(curve), save_model=True, return_outputs=True)
        t_fit = time.time() - t0
        if curve:                             # train and validation loss per epoch (UCTB fills the log only when verbose)
            with open(curve, "w") as f:
                json.dump([{k: float(v) for k, v in e.items()} for e in hist or []], f)
        model.load("run")

        def pred(d, n):
            return model.predict(closeness_feature=d["closeness"], period_feature=d["period"], trend_feature=d["trend"],
                                 laplace_matrix=LM, target=d["y"], external_feature=d["ef"], output_names=("prediction",),
                                 sequence_length=n, cache_volume=batch)["prediction"]
        test = dict(closeness=loader.test_closeness, period=loader.test_period, trend=loader.test_trend, y=loader.test_y, ef=loader.test_ef)
        inv = loader.normalizer.inverse_transform
        out = {}
        for name, d, n in (("val", val, seq(val)), ("test", test, loader.test_sequence_len)):
            p, y = inv(pred(d, n)), inv(d["y"])
            out[name + "_rmse"] = float(np.sqrt(np.mean((p - y) ** 2)))
            out[name + "_mae"] = float(np.mean(np.abs(p - y)))
            m = y > 0
            out[name + "_rmse_masked"] = float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))
            out[name + "_mae_masked"] = float(np.mean(np.abs(p[m] - y[m])))
        out.update(epochs_run=len(hist or []), fit_seconds=round(t_fit, 1), seconds=round(time.time() - t0, 1),
                   n_fit=int(seq(fit)), n_val=int(seq(val)), n_test=int(loader.test_sequence_len), nodes=int(loader.station_number),
                   trainable_vars=int(model.trainable_vars), batch=batch)
        model._session.close()
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["one", "uctb", "export"])
    ap.add_argument("--city", required=True, choices=sorted(CITIES))
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-part", choices=["train", "full"], default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=None, help="batch size; default the batch of CITIES")
    ap.add_argument("--workday", choices=["america", "china"], default="america")
    ap.add_argument("--curve", default=None, help="json file for the loss of each epoch")
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "export":
        ld = load(a.city, 12, 0, 0)
        inv = ld.normalizer.inverse_transform
        np.savez_compressed(a.out, train=inv(ld.train_data), test=inv(ld.test_data),
                            n_test_targets=int(ld.test_sequence_len), n_val=n_val(ld), time_start=str(ld.dataset.time_range[0]),
                            n_train_slots=len(ld.train_data), daily_slots=int(ld.daily_slots), nodes=int(ld.station_number))
        print(json.dumps(dict(out=a.out, nodes=int(ld.station_number), train_slots=len(ld.train_data), test_targets=int(ld.test_sequence_len))))
        return
    if a.mode == "uctb":
        cfg = dict(UCTB_DEFAULT, graph="uctb Distance-Correlation")
        ld = load(a.city, workday=a.workday, **UCTB_DEFAULT)
        LM = uctb_graphs(ld, a.city)
    else:
        cfg = json.loads(a.cfg)
        ld = load(a.city, cfg["lc"], cfg["ld"], cfg["lw"], workday=a.workday)
        LM = knowledge_graphs(ld, cfg)
    t_data = time.time() - t0
    res = train_eval(ld, LM, a.city, a.epochs, a.seed, a.fit_part, a.batch, a.curve)
    res.update(city=a.city, cfg=cfg, epochs=a.epochs, seed=a.seed, fit_part=a.fit_part, workday=a.workday, data_seconds=round(t_data, 1),
               num_graph=int(LM.shape[0]), job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
