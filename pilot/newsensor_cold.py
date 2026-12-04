"""The identity of a sensor that was added to the network: the curve of the released rules over the history, and the
ceiling of a combination of established identities (Survey/experiments/newsensor-plan.md, Section 4.3).

It runs under the protocol of the released driver history_budget/e17_coldstart.py of EvoST (same bundle, same calibrator,
same stream) and adds arms only.  Called by `python -m pilot.evost_run maintain --studies newsensor`:

  python pilot/newsensor_cold.py --bundle B.npz --seed 51 --out DIR [--device cuda:0] [--max-windows N]

Environment:
  EVOST_UPSTREAM        the upstream tree (default: ../EvoST beside this repository)
  NEWSENSOR_HISTORIES   the histories of the curve in windows (default "0,64,256,512,1024,2048")
  NEWSENSOR_PARTS       a space list of `curve` and `oracle` (default: both)

Arms, with h the history of a new sensor in windows (its calibrator reads those h windows only):
  same, stale5o         the checkpoint of the target year, and the old checkpoint with its own table
  c<h>_same             the checkpoint of the target year with the calibrator history h
  c<h>_mean | geo0 | prof0 | pinit    released rules: the mean row, 5 donors by adjacency, 5 donors by the raw series, a
                        gradient fit from the 5 donors by the raw series.  At h = 0 no row of the new sensor is read, so
                        only `mean` and `geo0` exist; the calibrator starts at zero and learns in the stream.
  c64_tgt               oracle: the rows of the gradient fit with 2,048 windows (c2048:pinit), calibrator history 64
  c64_proj              oracle: each of those rows replaced by the nearest combination of at most 20 established rows
                        (weights >= 0, sum 1; least squares over the 12 x 80 values of a row), calibrator history 64
  c64_proja             the same with no limit on the count of donors
The three oracle arms differ in the table only, so their difference is the effect of the identity.
"""
import json
import os
from pathlib import Path
import sys

UP = Path(os.environ.get('EVOST_UPSTREAM') or Path(__file__).resolve().parents[2] / 'EvoST')
sys.path.insert(0, str(UP / 'experiments' / 'evost' / 'history_budget'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import e3_confirm as e3
import e5_stae as e5
import e10_refresh as e10
import e16_budget as e16
import e17_coldstart as c17
import g28_common as g

HISTORIES = tuple(int(v) for v in os.environ.get('NEWSENSOR_HISTORIES', '0,64,256,512,1024,2048').split(','))
PARTS = tuple(os.environ.get('NEWSENSOR_PARTS', 'curve oracle').split())
TARGET, ORACLE_H, DONORS = (e16.FULL, 'pinit'), 64, 20
ORACLE = ('tgt', 'proj', 'proja')


def simplex(v, allowed=None):
    """Rows of v projected on the probability simplex; `allowed` (bool, same shape) restricts the support."""
    if allowed is not None:
        v = v.masked_fill(~allowed, -1e30)
    u, _ = torch.sort(v, dim=1, descending=True)
    css = u.cumsum(1) - 1
    k = torch.arange(1, v.shape[1] + 1, device=v.device, dtype=v.dtype)
    rho = ((u - css / k) > 0).to(v.dtype).cumsum(1).argmax(1, keepdim=True)
    theta = css.gather(1, rho) / (rho + 1).to(v.dtype)
    return (v - theta).clamp_min(0)


def combine(target, donors, limit=None, steps=2000):
    """target [u, d], donors [k, d] -> weights [u, k] (>= 0, rows sum to 1) that minimise ||w @ donors - target||^2.
    Accelerated projected gradient; with `limit`, the support is the `limit` largest weights of a first solve."""
    t, d = target.double(), donors.double()
    gram, cross = d @ d.T, t @ d.T
    step = 1. / float(torch.linalg.eigvalsh(gram)[-1])

    def solve(allowed):
        w = simplex(torch.full_like(cross, 1. / d.shape[0]), allowed)
        z, a = w.clone(), 1.
        for _ in range(steps):
            new = simplex(z - step * (z @ gram - cross), allowed)
            b = (1 + (1 + 4 * a * a) ** .5) / 2
            z, w, a = new + (a - 1) / b * (new - w), new, b
        return w

    w = solve(None)
    if limit is not None and limit < d.shape[0]:
        allowed = torch.zeros_like(w, dtype=torch.bool).scatter_(1, w.topk(limit, dim=1).indices, True)
        w = solve(allowed)
    return w


class NewSensorBundle(c17.ColdBundle):
    def anchors(self, h, device):
        if h:
            return super().anchors(h, device)
        if h not in self._anchor:                                       # zero history: no row of a new sensor is read
            K, U = (v.cpu().numpy() for v in self.split(device))
            out, gcn = dict(prof=None, rand=None, geo=None), self.path.parent.parent / 'gcn' / self.path.name
            if gcn.exists():
                zg, _ = g.load_bundle(gcn)
                assert [str(s) for s in zg['sensor_ids']] == [str(s) for s in self.z['sensor_ids']]
                out['geo'] = e10.nearest(-np.asarray(zg['adj_norm'], np.float64)[np.ix_(U, K)], min(e10.K, len(K)))
            self.info['anchors@0'] = dict(rows_read=0, geo=bool(out['geo'] is not None))
            self._anchor[h] = out
        return self._anchor[h]

    def cold_table(self, h, scheme, device):
        if scheme not in ORACLE:
            return super().cold_table(h, scheme, device)
        key = (h, scheme)
        if key not in self._cold:
            K, U = self.split(device)
            full = super().cold_table(TARGET[0], TARGET[1], device).clone()
            if scheme != 'tgt':
                ek, shape = self.mature(device), full[:, U].shape             # [12, new sensors, 80]
                t = full[:, U].permute(1, 0, 2).reshape(len(U), -1)
                d = ek.permute(1, 0, 2).reshape(len(K), -1)
                w = combine(t, d, DONORS if scheme == 'proj' else None)
                fit = (w @ d.double()).to(full.dtype)
                full[:, U] = fit.reshape(len(U), shape[0], shape[2]).permute(1, 0, 2)
                mean = d.mean(0, keepdim=True)
                self.info['oracle:' + scheme] = dict(
                    donors_limit=DONORS if scheme == 'proj' else None, donors_used_mean=float((w > 1e-6).sum(1).double().mean()),
                    residual_norm_mean=float((fit - t).norm(dim=1).mean()), target_to_mean_row_norm_mean=float((t - mean).norm(dim=1).mean()),
                    relative_residual=float((fit - t).norm(dim=1).mean() / (t - mean).norm(dim=1).mean()))
            assert bool(torch.isfinite(full).all())
            self._cold[key] = full.contiguous()
        return self._cold[key]


def arms_of(B, seed):
    B.seed = seed
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    arm = lambda name, ckpt, variant, **kw: dict(name=name, base='stae', ckpt=ckpt, norm=ckpt, age=B.year - ckpt, variant=variant, **kw)
    arms = [arm('same', B.year, 'full'), arm('stale5o', B.old, 'full')]
    n_new = int((~B.known(B.old, device)).sum())
    geo = (B.path.parent.parent / 'gcn' / B.path.name).exists()
    B.info.update(sensors=B.n, new_sensors=n_new, cold_arms=bool(n_new >= c17.MIN_NEW and n_new < B.n), histories=list(HISTORIES), parts=list(PARTS),
                  graph_bundle=geo, oracle=dict(target='c%d:%s' % TARGET, calibrator_history=ORACLE_H, donors=DONORS))
    if not B.info['cold_arms']:
        return arms
    cold = lambda h, scheme: arm('c%d_%s' % (h, scheme), B.year if scheme == 'same' else B.old, 'c%d:%s' % (h, scheme), history=h)
    if 'curve' in PARTS:
        for h in HISTORIES:
            arms.append(cold(h, 'same'))
            for scheme in ('mean', 'geo0') + (('prof0', 'pinit') if h else ()):
                if geo or scheme != 'geo0':
                    arms.append(cold(h, scheme))
    if 'oracle' in PARTS:
        names = {a['name'] for a in arms}
        arms += [cold(ORACLE_H, s) for s in ('same', 'prof0') if 'c%d_%s' % (ORACLE_H, s) not in names]
        arms += [cold(ORACLE_H, s) for s in ORACLE]
    return arms


def make_chunks(B, weights, adj, device, arms, pieces):
    """c17.make_chunks, with a history of zero windows taken as a history (the released test `if h` reads it as "no history")."""
    T, fn = e5.make_chunks(B, weights, adj, device, arms, pieces)
    histories = [a.get('history') for a in arms]
    if all(h is None for h in histories) or len(pieces) != 1 or pieces[0][0] is not B.z['raw_train']:
        return T, fn
    new = torch.nonzero(~B.known(B.old, device))[:, 0]
    first = pieces[0][1]

    def chunk_fn(s):
        x, b, y, valid, extra = fn(s)
        index = first + torch.arange(s.start, s.stop, device=device)
        valid = valid.clone()
        for i, h in enumerate(histories):
            if h is not None:
                before = torch.nonzero(index < B.arrival(h))[:, 0]
                if len(before):
                    valid[before[:, None], (i * B.n + new)[None, :]] = False
        return x, b, y, valid, extra
    return T, chunk_fn


e3.Bundle = NewSensorBundle
e3.arms_of = arms_of
e3.make_chunks = make_chunks
e3.check_reference = c17.check_reference

if __name__ == '__main__':
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    e16.set_budget(e16.FULL)
    e3.main()
    out = Path(sys.argv[sys.argv.index('--out') + 1]).resolve()
    (out / 'e10_info.json').write_text(json.dumps(e10.RefreshBundle.last.info, indent=2) + '\n')
