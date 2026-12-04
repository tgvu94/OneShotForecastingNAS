"""Dataset files in the format that the released loader of FlexST reads (utils/dataloader.py of the upstream repository).

    python -m pilot.flexst_data --names PEMS03 PEMS04 PEMS07 PEMS08 sd

Files, under $NAS_ROOT/FlexST/data:
  data/pems0<k>.dat (pems03.dat one level up, as the loader asks)   raw float32, [T, N, 1], row-major: the flow channel
  adj_mx/pems0<k>.json                                              {"shape": [T, N, 1], "adj_mx": N x N}
  sd/sd.npz (key data, [T, N]) and sd/sd_rn_adj.npy                 the 716 sensors of district 11 of LargeST, year 2020,
                                                                    5-minute steps; the loader takes the first half of the year

Sources:
  PEMS0<k>   $NAS_DATA_ROOT/PEMS/PEMS0<k>.npz, channel 0.  Adjacency: adj_PEMS0<k>.pkl for 04, 07, 08; for PEMS03 the pairs of
             PEMS03_distances.csv in the sensor order of PEMS03.txt.  The loader keeps only "not zero" and adds the diagonal.
  sd         $NAS_DATA_ROOT/flexst/ca_his_raw_2020.h5, ca_meta.csv, ca_rn_adj.npy (pilot/flexst_setup.sh), with the rules of
             data/generate_ca_data.py of OpenCity.  An absent value becomes 0, as in the released files of LargeST; the
             loader has no rule for an absent value.
The files of the paper are not released, so the adjacency and the rule for an absent value of the paper are not known.
"""
import argparse, json, os, pickle
from pathlib import Path

import numpy as np


def pems(name, src, up):
    data = np.load(src / "PEMS" / f"{name}.npz")["data"][:, :, :1].astype(np.float32)
    n = data.shape[1]
    if name == "PEMS03":
        ids = [s.strip() for s in open(src / "PEMS" / "PEMS03.txt") if s.strip()]
        pos = {s: i for i, s in enumerate(ids)}
        adj = np.zeros((n, n), dtype=np.float32)
        for line in open(src / "PEMS" / "PEMS03_distances.csv").read().split()[1:]:
            a, b, _ = line.split(",")
            adj[pos[a], pos[b]] = 1.0; adj[pos[b], pos[a]] = 1.0
    else:
        adj = np.asarray(pickle.load(open(src / "PEMS" / f"adj_{name}.pkl", "rb")), dtype=np.float32)
    assert adj.shape == (n, n)
    low = name.lower()
    dat = up / "data" / ("pems03.dat" if name == "PEMS03" else f"data/{low}.dat")
    dat.parent.mkdir(parents=True, exist_ok=True); (up / "data" / "adj_mx").mkdir(parents=True, exist_ok=True)
    data.tofile(dat)
    json.dump({"shape": list(data.shape), "adj_mx": (adj != 0).astype(int).tolist()}, open(up / "data" / "adj_mx" / f"{low}.json", "w"))
    print(name, data.shape, "edges", int((adj != 0).sum()), "zeros", float((data == 0).mean()))


def sd(src, up):
    import pandas as pd
    d = src / "flexst"
    meta = pd.read_csv(d / "ca_meta.csv"); meta = meta[meta.District == 11].reset_index(drop=True)
    adj = np.load(d / "ca_rn_adj.npy")[meta.ID2.values][:, meta.ID2.values]
    his = pd.read_hdf(d / "ca_his_raw_2020.h5")[meta.ID.astype(str).values.tolist()]
    data = his.values.astype(np.float32)
    absent = float(np.isnan(data).mean()); data = np.nan_to_num(data, nan=0.0)
    out = up / "data" / "sd"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sd.npz", data=data); np.save(out / "sd_rn_adj.npy", adj)
    print("sd", data.shape, "first row", his.index[0], "last row", his.index[-1], "absent", absent, "edges", int((adj != 0).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["PEMS03", "PEMS04", "PEMS07", "PEMS08", "sd"])
    a = ap.parse_args()
    src = Path(os.environ["NAS_DATA_ROOT"]); up = Path(os.environ["NAS_ROOT"]) / "FlexST"
    for name in a.names:
        sd(src, up) if name == "sd" else pems(name, src, up)
