"""LargeST CA in the form of the FaST release (Survey/experiments/largecost-plan.md).

    python -m pilot.largecost_data --from-flow F.npz --tree $NAS_ROOT/FaST/main-master

F.npz is the file of `python -m pilot.sensorsample_data --export-flow`.  The output follows DataPipeline/ of the release
(commit c94a627): datasets/CA/his.npz with the key `data` of shape (frames, sensors, 3) = flow, (frame % 96) / 96,
((frame // 96) % 7) / 7, and datasets/CA/<in>_<out>/idx_{train,val,test}.npy with the split 0.6 / 0.2 / 0.2 of the
windows in time order.  The release stores float64 compressed; this file stores float32 not compressed, which the dataset class
of the release reads the same way (it casts each window to float32).
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-flow", required=True)
    ap.add_argument("--tree", required=True, help="the folder main-master of the FaST release")
    ap.add_argument("--settings", nargs="+", default=["96_672", "96_48"], help="input_output pairs")
    a = ap.parse_args()
    z = np.load(a.from_flow)
    flow = z[z.files[0]].astype(np.float32)                      # (frames, sensors)
    T, N = flow.shape
    idx = np.arange(T)
    data = np.empty((T, N, 3), dtype=np.float32)
    data[..., 0] = flow
    data[..., 1] = ((idx % 96) / 96.0)[:, None]
    data[..., 2] = (((idx // 96) % 7) / 7.0)[:, None]
    out = Path(a.tree) / "datasets" / "CA"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "his.npz", data=data)
    for s in a.settings:
        i, o = (int(v) for v in s.split("_"))
        ind = np.arange(i + o - 1, T)
        n = len(ind); tr = int(0.6 * n); va = tr + int(0.2 * n)
        (out / s).mkdir(exist_ok=True)
        np.save(out / s / "idx_train.npy", ind[:tr]); np.save(out / s / "idx_val.npy", ind[tr:va]); np.save(out / s / "idx_test.npy", ind[va:])
        print("setting", s, "windows", tr, va - tr, n - va)
    print("his.npz", data.shape, "flow sha1", hashlib.sha1(flow.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
