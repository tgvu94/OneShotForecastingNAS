"""One fit of CompactST on the few-shot data of several source cities together, read at a target city with no fit there.

The control of the merged model (Survey/experiments/mergepool-plan.md): the merged model is the mean of one fit for each
source city; this file makes one fit on the same data of the same cities.  The fit is the released loop of
pilot.compactst_run with the released loader for several datasets: the training part of each source is the first
share * 0.7 of its windows, and the early stop reads the released validation parts of the sources.  The test parts of the
sources are not built.  The target gives no window to the fit; its released validation and test parts are read after it.

  python -m pilot.weightmerge_joint --up $NAS_ROOT/CompactST --city sd --sources gba ca_d3 ... --seeds 0 --out <root>/joint
"""
import argparse, contextlib, io, json, sys, time
from pathlib import Path

import numpy as np

from pilot.compactst_data import CITIES
from pilot.compactst_run import build, evaluate, load_upstream, make_args


def source_parts(fs):
    """Replaces the split of the released loader: the training and the validation part as released, and no test part."""
    import torch
    mod = sys.modules[fs.load_data.__module__]
    released = mod.unify_data_format

    def parts(name, data, args):
        assert args.use_revin, "the joint fit needs a model with no scaler of the training part"
        L, H = args.in_steps, args.out_steps
        nw = data.shape[0] - L - H + 1

        def part(lo, hi, shuffle):
            i = np.arange(lo, hi)[:, None]
            x, y = np.array(data[i + np.arange(L)]), np.array(data[i + L + np.arange(H)])[..., [0]]
            return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.FloatTensor(x), torch.FloatTensor(y)),
                                               batch_size=args.batch_size, shuffle=shuffle)
        return part(0, int(nw * args.train_ratio), True), part(int(nw * 0.7), int(nw * 0.8), False), [], None
    mod.unify_data_format = parts
    return lambda: setattr(mod, "unify_data_format", released)


def run_one(fs, up, city, sources, form, share, seed, max_epochs, out_file):
    import torch
    import torch.nn as nn
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fs.set_seed(seed)
    args = make_args(fs, up, sources[0], share, max_epochs, device)
    args.dataset_list = [CITIES[c][0] for c in sources]
    for c in sources:
        with open(Path(args.dataset_path) / "adj_mx" / f"{CITIES[c][0]}.json") as f:
            head = f.read(200)
        args.node_dict[CITIES[c][0]] = json.loads(head[head.index("["):head.index("]") + 1])[1]
        args.time_dict[CITIES[c][0]] = CITIES[c][1]
    fs.args = args
    t0 = time.time()
    restore = source_parts(fs)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            train, val, _, scalers, adjs = fs.load_data(args.dataset_list, args)
    finally:
        restore()
    t_data = time.time() - t0
    wrapper, frozen = build(fs, args, form, "pretrained", up)
    wrapper = wrapper.to(device)
    n_train = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    rec = {"city": city, "sources": list(sources), "form": form, "init": "joint", "share": share, "seed": seed,
           "train_batches": len(train), "trained_weights": n_train, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "data_seconds": t_data}
    loss = [fs.MaskedMAELoss(), nn.HuberLoss()]
    optimizer = torch.optim.Adam([p for p in wrapper.parameters() if p.requires_grad], lr=args.lr,
                                 weight_decay=args.weight_decay, eps=args.eps)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.lr_decay_rate)
    tr = fs.trainer(args, wrapper, train, val, [], [], scalers, scalers, adjs, adjs, loss, optimizer, scheduler)
    val_curve, released_eval = [], tr.eval_model

    def eval_model(epoch):
        v = released_eval(epoch)
        val_curve.append(float(v))
        print(f"epoch {epoch + 1} val_loss {v:.6f} elapsed {time.time() - t1:.0f} s", flush=True)
        return v
    tr.eval_model = eval_model
    tr.test_model = lambda: None
    t1 = time.time()
    tr.train_multi_epoch()
    if device.type == "cuda":
        torch.cuda.synchronize()
    rec.update(fit_seconds=time.time() - t1, epochs_run=len(val_curve), best_epoch=int(np.argmin(val_curve)) + 1, val_loss_curve=val_curve)
    torch.save({k: v.detach().cpu() for k, v in wrapper.pre_trained_model.state_dict().items()}, out_file.with_suffix(".pt"))
    del tr, train, val
    t2 = time.time()
    targs = make_args(fs, up, city, share, max_epochs, device)
    targs.use_prompt, targs.use_spatial = args.use_prompt, args.use_spatial
    fs.args = targs
    with contextlib.redirect_stdout(io.StringIO()):
        _, tval, ttest, _, tadj = fs.load_data(targs.dataset_list, targs)
    rec["val"] = evaluate(fs, wrapper, tval, tadj, targs)
    rec["test"] = evaluate(fs, wrapper, ttest, tadj, targs)
    rec["eval_seconds"] = time.time() - t2
    if device.type == "cuda":
        rec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1)); tmp.replace(out_file)
    print(f"done {out_file.name}: epochs {rec['epochs_run']} best {rec['best_epoch']} fit {rec['fit_seconds']:.0f} s "
          f"val MAE {rec['val']['mae']:.4f} test MAE {rec['test']['mae']:.4f} trained weights {n_train}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True, help="the upstream tree (pilot/compactst_setup.sh)")
    ap.add_argument("--city", required=True, choices=sorted(CITIES), help="the target; it gives no window to the fit")
    ap.add_argument("--sources", nargs="+", required=True, choices=sorted(CITIES))
    ap.add_argument("--form", default="C4", choices=("C4",), help="the form with no weight for each sensor")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--share", type=float, default=0.05)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    assert args.city not in args.sources, "the target is a source"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fs, up = load_upstream(args.up)
    for seed in args.seeds:
        f = out / f"{args.form}_joint_share{args.share:g}_seed{seed}.json"
        if f.exists():
            print(f"skip {f.name}"); continue
        run_one(fs, up, args.city, args.sources, args.form, args.share, seed, args.max_epochs, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
