"""Launcher of main.py of the PatchSTG release (run from the tree of the release; the files of the release stay unchanged).

It changes two things and nothing in the model or in the training:
1. main.py parses --config alone first and refuses every other argument; here that first parse keeps the unknown arguments.
2. With GPU_METRICS=1, the metric function of lib/utils.py runs on the GPU with the same formula (mask of the zero labels,
   MAE, RMSE, MAPE; sums in float64).  The release computes 13 metrics per validation pass in NumPy on one core, which takes
   about 3 times the time of a training pass at LargeST CA.  The first call also runs the function of the release and prints
   "metriccheck" with the two results.
"""
import argparse, os, runpy, sys

here = os.path.dirname(os.path.abspath(__file__))        # a module of pilot/ must not hide a module of the release
sys.path[:] = [os.getcwd()] + [q for q in sys.path if os.path.abspath(q or os.getcwd()) != here]
argparse.ArgumentParser.parse_args = lambda s, *a, **k: s.parse_known_args(*a, **k)[0]

if os.environ.get("GPU_METRICS"):
    import torch
    import lib.utils as U
    release_metric, state = U.metric, {"checked": False}

    def metric(pred, label):
        dev = torch.device("cuda:0")
        p, l = torch.from_numpy(pred).to(dev), torch.from_numpy(label).to(dev)
        mask = (l != 0).float()
        mask /= mask.sum(dtype=torch.float64) / mask.numel()
        ae = (p - l).abs()
        mean = lambda x: torch.nan_to_num(x).sum(dtype=torch.float64) / x.numel()
        out = (mean(ae * mask).item(), mean(ae.square() * mask).sqrt().item(), mean(ae / l * mask).item())
        del p, l, mask, ae
        if not state["checked"]:
            state["checked"] = True
            print("metriccheck gpu", out, "release", tuple(float(v) for v in release_metric(pred, label)), flush=True)
        return out

    U.metric = metric

runpy.run_path("main.py", run_name="__main__")
