"""The LargeST-SD file of Survey/experiments/stkopt-plan.md in the format of the UCTB loader (<dataset>_<city>.pkl = LargeST_SD.pkl):
the year 2019 of the LargeST release (his.npz of the LargeST code, 15-minute flow, 716 sensors, channel 0) and the coordinates of
ca_meta.csv (District 11, in file order, as the LargeST code builds the SD set).  The paper uses LargeST-SD with 716 nodes and the
year 2019 (Appendix A.1, Table 3).  TimeFitness 15; pilot.stkopt_eval merges 4 slots into one hour.

  python -m pilot.stkopt_data --out $NAS_DATA_ROOT/UCTB/LargeST_SD.pkl
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

YEAR = 2019


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.environ["NAS_DATA_ROOT"]
    z = np.load(os.path.join(root, "largest_sd/%d/his.npz" % YEAR))
    data = (z["data"][..., 0] * z["std"] + z["mean"]).astype(np.float32)      # the LargeST code stores the z-scored series
    meta = pd.read_csv(os.path.join(root, "LargeST/ca_meta.csv"))
    meta = meta[meta.District == 11].reset_index(drop=True)
    assert len(meta) == data.shape[1] == 716, (len(meta), data.shape)
    data = np.nan_to_num(data, nan=0.0)
    info = [[str(i), str(r.ID), float(r.Lat), float(r.Lng), f"sensor_{i}"] for i, r in meta.iterrows()]
    d = {"TimeRange": ["%d-01-01" % YEAR, "%d-01-01" % (YEAR + 1)], "TimeFitness": 15,
         "Node": {"TrafficNode": data, "TrafficMonthlyInteraction": np.array([]), "StationInfo": info, "POI": []},
         "Grid": {"TrafficGrid": [], "GridLatLng": [], "POI": []}, "ExternalFeature": {"Weather": []}, "contribute_data": {}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(d, f, protocol=4)
    print(a.out, data.shape, float(data.mean()), float((data == 0).mean()))


if __name__ == "__main__":
    main()
