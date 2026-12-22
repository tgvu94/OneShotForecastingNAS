"""Zero-shot Chronos-2 on the test windows of BasicTS at a dataset of Survey/experiments/streetcities-plan.md, every node of the city as a variate of one item."""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch

HORIZON = 12


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="folder name under BasicTS/datasets")
    ap.add_argument("--context-steps", type=int, required=True)
    ap.add_argument("--stride", type=int, default=4, help="every stride-th test window")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-windows", type=int, default=None)
    args = ap.parse_args()
    from chronos import Chronos2Pipeline

    folder = Path(os.environ["NAS_ROOT"]) / "BasicTS" / "datasets" / args.dataset
    n_t, n, c = json.loads((folder / "desc.json").read_text())["shape"]
    flow = np.asarray(np.memmap(folder / "data.dat", dtype="float32", mode="r", shape=(n_t, n, c))[:, :, 0])
    present = np.load(folder / "present.npy") if (folder / "present.npy").exists() else flow != 0
    series = np.where(present, flow, np.nan).astype(np.float32)
    test = n_t - int(n_t * 0.2)
    rows = np.arange(test + HORIZON, n_t - HORIZON + 1, args.stride)            # the first target row of a test window of BasicTS
    if args.limit_windows:
        rows = rows[:args.limit_windows]
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map=args.device)
    chunk = max(1, 2048 // n)
    forecast = np.empty((len(rows), HORIZON, n), dtype=np.float32)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for a in range(0, len(rows), chunk):
        x = np.stack([series[r - args.context_steps:r].T for r in rows[a:a + chunk]])
        q, _ = pipe.predict_quantiles(x, prediction_length=HORIZON, quantile_levels=[0.5], batch_size=n)
        forecast[a:a + chunk] = torch.stack([t.float().cpu() for t in q]).numpy()[..., 0].transpose(0, 2, 1)
        if a % (50 * chunk) == 0:
            print(f"windows {a} of {len(rows)}; {(time.time() - t0) / min(a + chunk, len(rows)):.3f} s per window", flush=True)
    seconds = time.time() - t0
    at = rows[:, None] + np.arange(HORIZON)[None]
    err = np.abs(forecast.astype(np.float64) - flow[at])
    masked, shown = flow[at] != 0, present[at]
    score = {"dataset": args.dataset, "model": args.model, "context_steps": args.context_steps, "stride": args.stride, "windows": len(rows), "nodes": n,
             "seconds": round(seconds, 1), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if args.device.startswith("cuda") else None,
             "masked_mae": float(err[masked].mean()), "masked_mae_at_steps_3_6_12": [float(err[:, h][masked[:, h]].mean()) for h in (2, 5, 11)],
             "mae_at_present_steps": float(err[shown].mean()), "share_of_zero_targets_at_present_steps": float((flow[at][shown] == 0).mean()),
             "first_target_rows": [int(rows[0]), int(rows[-1])], "torch": torch.__version__}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "forecast_test.npy", forecast)
    np.save(out / "rows_test.npy", rows)
    (out / "score.json").write_text(json.dumps(score, indent=2))
    print(json.dumps(score))


if __name__ == "__main__":
    main()
