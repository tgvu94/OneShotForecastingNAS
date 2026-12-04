"""Rules that select or weight the fitted models of other cities from the first days of a target city, by inference only
(Survey/experiments/mergepool-plan.md).  No weight of the model trains.  The pool is every other city of --cities, of
both kinds; no rule gets the kind of a city.

For a target and a seed of the source fits, the file <out>/rule_seed<seed>.json holds, each with its test error:
  uniform        the average of every source;   kind  the average of the sources of the same kind (the kind is given by hand)
  oracle         a greedy selection on the released validation part of the target (headroom, not a method)
and for each budget of b days (the windows that start in the first b days of the record):
  best_single    the source with the lowest error on the b days
  greedy         order the sources by their error on the b days; a source enters the average when the error of the
                 average on the b days falls
  coef           one coefficient for each task vector, fitted on the b days by gradient steps (Adam, learning rate
                 --coef-lr, --coef-epochs passes, start at the uniform average, Huber loss); the model weights stay fixed

  python -m pilot.weightmerge_rule --up $NAS_ROOT/CompactST --target sd --cities shenzhen chengdu sd gba ca_d3 ... \
      --weights results/weightmerge --seed 0 --days 1 2 --out results/weightmerge/sd_in96_out48/rule
"""
import argparse, contextlib, io, json, time
from pathlib import Path

import numpy as np

from pilot.compactst_data import CITIES
from pilot.compactst_run import build, evaluate, load_upstream, make_args
from pilot.weightmerge_run import SPEED


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True); ap.add_argument("--target", required=True, choices=sorted(CITIES))
    ap.add_argument("--cities", nargs="+", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--share", type=float, default=0.05)
    ap.add_argument("--days", nargs="+", type=float, default=[1, 2])
    ap.add_argument("--coef-lr", type=float, default=0.01); ap.add_argument("--coef-epochs", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve(); wroot = Path(a.weights).resolve()
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"rule_seed{a.seed}.json"
    if f.exists():
        print(f"skip {f.name}"); return 0
    fs, up = load_upstream(a.up)
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = make_args(fs, up, a.target, a.share, None, device); fs.args = args
    assert args.use_revin, "the rules need a model with no scaler of the training part"
    with contextlib.redirect_stdout(io.StringIO()):
        _, val_loader, test_loader, _, adj_dict = fs.load_data(args.dataset_list, args)
    name, spd = CITIES[a.target]
    with open(Path(args.dataset_path) / "adj_mx" / f"{name}.json") as h:
        head = h.read(200)
    shape = tuple(json.loads(head[head.index("["):head.index("]") + 1]))
    data = np.memmap(Path(args.dataset_path) / "data" / f"{name}.dat", dtype="float32", mode="r", shape=shape)
    L, H = args.in_steps, args.out_steps

    def first_days(days):
        i = np.arange(int(round(days * spd)))[:, None]
        x, y = torch.FloatTensor(np.array(data[i + np.arange(L)])), torch.FloatTensor(np.array(data[i + L + np.arange(H)])[..., [0]])
        return torch.utils.data.TensorDataset(x, y)

    wrapper, _ = build(fs, args, "C8", "pretrained", up)
    wrapper = wrapper.to(device)
    model = wrapper.pre_trained_model
    pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fl = [k for k, v in pre.items() if v.is_floating_point()]
    src = [c for c in a.cities if c != a.target]
    kind = [c for c in src if (c in SPEED) == (a.target in SPEED)]
    tau = {}
    for c in src:
        sd = torch.load(wroot / f"{c}_in96_out48" / "fit" / f"C4_pretrained_share{a.share:g}_seed{a.seed}.pt", map_location=device)
        assert sd.keys() == pre.keys() and all(sd[k].shape == pre[k].shape for k in pre), f"the weights of {c} do not line up"
        tau[c] = {k: sd[k] - pre[k] for k in fl}

    def load(coef):                                  # coef: {city: coefficient of its task vector}
        sd = dict(pre); sd.update({k: pre[k] + sum(w * tau[c][k] for c, w in coef.items()) for k in fl})
        model.load_state_dict(sd)

    def mae(coef, loader):
        load(coef)
        return evaluate(fs, wrapper, [(name, loader)] if not isinstance(loader, list) else loader, adj_dict, args)["mae"]

    def mean(cities):
        return {c: 1.0 / len(cities) for c in cities}

    def greedy(score):
        """The greedy selection of an average; `score` gives the error of a coefficient set.  Returns (cities, error, order)."""
        single = {c: score(mean([c])) for c in src}
        order = sorted(src, key=single.get)
        chosen, best = [order[0]], single[order[0]]
        for c in order[1:]:
            e = score(mean(chosen + [c]))
            if e < best:
                chosen, best = chosen + [c], e
        return chosen, best, single

    def entry(coef, **more):
        r = {"coef": {c: float(w) for c, w in coef.items()}, "other_kind_weight": float(sum(abs(w) for c, w in coef.items() if c not in kind)),
             "test": {"mae": mae(coef, test_loader)}, **more}
        return r

    t0 = time.time()
    rec = {"target": a.target, "seed": a.seed, "share": a.share, "sources": src, "kind": kind, "nodes": args.num_nodes,
           "coef_lr": a.coef_lr, "coef_epochs": a.coef_epochs, "budgets": {}}
    rec["uniform"] = entry(mean(src)); rec["kind_average"] = entry(mean(kind))
    chosen, e, single = greedy(lambda coef: mae(coef, val_loader))
    rec["oracle"] = entry(mean(chosen), val_mae=e, single_val_mae=single)
    print(f"target {a.target} seed {a.seed}: uniform {rec['uniform']['test']['mae']:.4f} kind {rec['kind_average']['test']['mae']:.4f} "
          f"oracle {rec['oracle']['test']['mae']:.4f} {chosen} ({time.time() - t0:.0f} s)", flush=True)
    for days in a.days:
        ds = first_days(days)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        score = lambda coef: mae(coef, loader)
        b = {"windows": len(ds), "uniform_mae": score(mean(src)), "kind_mae": score(mean(kind))}
        chosen, e, single = greedy(score)
        b["single_mae"] = single
        best = min(single, key=single.get)
        b["best_single"] = entry(mean([best]), days_mae=single[best])
        b["greedy"] = entry(mean(chosen), days_mae=e)
        # one coefficient for each task vector; the gradient reaches the coefficients only
        torch.manual_seed(a.seed)
        lam = torch.full((len(src),), 1.0 / len(src), device=device, requires_grad=True)
        opt = torch.optim.Adam([lam], lr=a.coef_lr)
        loss_fn, adj = torch.nn.HuberLoss(), adj_dict[name].to(device)
        model.load_state_dict(pre); wrapper.eval()
        stack = {k: torch.stack([tau[c][k] for c in src]) for k in fl}
        t1 = time.time()
        for _ in range(a.coef_epochs):
            for x, y in torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True):
                params = {"pre_trained_model." + k: pre[k] + torch.tensordot(lam, stack[k], dims=1) for k in fl}
                o, _, _ = torch.func.functional_call(wrapper, params, (x.to(device), adj))
                loss = loss_fn(o, y.to(device))
                opt.zero_grad(); loss.backward(); opt.step()
        coef = {c: float(w) for c, w in zip(src, lam.detach().cpu())}
        b["coef"] = entry(coef, days_mae=score(coef), fit_seconds=time.time() - t1)
        rec["budgets"][f"{days:g}"] = b
        print(f"target {a.target} seed {a.seed} days {days:g}: best single {best} {b['best_single']['test']['mae']:.4f} greedy "
              f"{b['greedy']['test']['mae']:.4f} {chosen} coef {b['coef']['test']['mae']:.4f} other kind {b['coef']['other_kind_weight']:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    rec["seconds"] = time.time() - t0
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, indent=1)); tmp.replace(f)
    print(f"done {f.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
