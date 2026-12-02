"""A merge of the weights of CompactST models fitted at other cities, read at a city with no fit (Survey/experiments/weightmerge-plan.md).

Task arithmetic: a task vector is the weights of a fitted model minus the released pre-trained weights.  The merged model is
the pre-trained weights plus alpha times the mean task vector of the source cities.  alpha = 0 is the pre-trained model (form
C8 of pilot.compactst_run), alpha = 1 is the average of the fitted weights, alpha = the count of sources is the plain sum.
The fits have the form C4 (no prompt and no mixing block), which trains no weight with one row per sensor, so the weights of
two cities line up.  No gradient step runs here.

Source sets per target city:  all = every other city;  kind = the other cities of the same kind (speed or flow);
self = the target alone (a check: alpha = 1 must give the error of the fit at the target);
single_<city> = one other city alone at alpha = 1 (the control: a plain transfer of its fitted model);
draw<i>_n<k> = k cities of the same kind, a fixed random draw for the target (the same cities for every seed of the fits).
--sets selects the sets: all, kind, self, single (every other city), ksingle (the other cities of the same kind), draw.
It writes <out>/<set>_seed<seed>.json with the validation and the test error for each alpha.

  python -m pilot.weightmerge_run --up $NAS_ROOT/CompactST --target sd --cities shenzhen chengdu sd ca_d3 ca_d6 ca_d10 \
      --weights results/weightmerge --out results/weightmerge/sd_in96_out48/merge
"""
import argparse, contextlib, io, json, random, time
from pathlib import Path

from pilot.compactst_data import CITIES
from pilot.compactst_run import build, evaluate, load_upstream, make_args

SPEED = ("shenzhen", "chengdu")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True); ap.add_argument("--target", required=True, choices=sorted(CITIES))
    ap.add_argument("--cities", nargs="+", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--share", type=float, default=0.05)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3])
    ap.add_argument("--sets", nargs="+", default=["all", "kind", "self", "single"], choices=("all", "kind", "self", "single", "ksingle", "draw"))
    ap.add_argument("--draws", type=int, default=3, help="the count of random draws of the set draw")
    ap.add_argument("--draw-size", type=int, default=3, help="the count of source cities in one draw")
    ap.add_argument("--no-plain-sum", action="store_true", help="do not add alpha = the count of sources to the grid")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve(); wroot = Path(a.weights).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fs, up = load_upstream(a.up)
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = make_args(fs, up, a.target, a.share, None, device); fs.args = args
    with contextlib.redirect_stdout(io.StringIO()):
        _, val_loader, test_loader, _, adj_dict = fs.load_data(args.dataset_list, args)
    wrapper, _ = build(fs, args, "C8", "pretrained", up)
    wrapper = wrapper.to(device)
    model = wrapper.pre_trained_model
    pre = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    fl = [k for k, v in pre.items() if v.is_floating_point()]

    def tau(city):
        sd = torch.load(wroot / f"{city}_in96_out48" / "fit" / f"C4_pretrained_share{a.share:g}_seed{a.seed}.pt", map_location="cpu")
        assert sd.keys() == pre.keys() and all(sd[k].shape == pre[k].shape for k in pre), f"the weights of {city} do not line up"
        return {k: sd[k] - pre[k] for k in fl}

    def flat(t):
        return torch.cat([t[k].flatten().double() for k in fl])

    others = [c for c in a.cities if c != a.target]
    kind = [c for c in others if (c in SPEED) == (a.target in SPEED)]
    sets = {k: v for k, v in {"all": others, "kind": kind, "self": [a.target]}.items() if k in a.sets}
    if "single" in a.sets or "ksingle" in a.sets:           # the control: the fitted model of one other city, alpha = 1
        sets.update({f"single_{c}": [c] for c in (others if "single" in a.sets else kind)})
    if "draw" in a.sets and len(kind) > a.draw_size:        # fewer sources of the same kind; the draw does not depend on the seed of the fits
        for i in range(a.draws):
            sets[f"draw{i}_n{a.draw_size}"] = sorted(random.Random(f"{a.target}:{i}").sample(sorted(kind), a.draw_size))
    for name, src in sets.items():
        f = out / f"{name}_seed{a.seed}.json"
        if f.exists():
            print(f"skip {f.name}"); continue
        if not src:
            print(f"no source for the set {name} at {a.target}"); continue
        taus = [tau(c) for c in src]
        mean = {k: sum(t[k] for t in taus) / len(taus) for k in fl}
        vecs = [flat(t) for t in taus]
        cos = [[float(torch.dot(u, v) / (u.norm() * v.norm())) for v in vecs] for u in vecs]
        rec = {"target": a.target, "set": name, "sources": src, "seed": a.seed, "share": a.share, "nodes": args.num_nodes,
               "merged_tensors": len(fl), "norm_of_task_vectors": [float(v.norm()) for v in vecs], "cosine": cos, "alphas": []}
        t0 = time.time()
        for al in ([1.0] if name == "self" or name.startswith("single_") else sorted(set(a.alphas + ([] if a.no_plain_sum else [float(len(src))])))):
            sd = dict(pre); sd.update({k: pre[k] + al * mean[k] for k in fl})
            model.load_state_dict(sd)
            r = {"alpha": al, "val": evaluate(fs, wrapper, val_loader, adj_dict, args), "test": evaluate(fs, wrapper, test_loader, adj_dict, args)}
            rec["alphas"].append(r)
            print(f"target {a.target} set {name} alpha {al:g}: val MAE {r['val']['mae']:.4f} test MAE {r['test']['mae']:.4f}", flush=True)
        rec["eval_seconds"] = time.time() - t0
        f.write_text(json.dumps(rec, indent=1))
        best = min(rec["alphas"], key=lambda r: r["val"]["mae"])
        print(f"done {f.name}: sources {len(src)} alpha on validation {best['alpha']:g} test MAE {best['test']['mae']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
