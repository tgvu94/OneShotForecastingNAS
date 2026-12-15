"""The identity of a sensor that was added to the network: the curve of the released rules over the history, the
ceiling of a combination of established identities, and the identity in closed form (Survey/experiments/
newsensor-plan.md, Sections 4.2 to 4.4).

It runs under the protocol of the released driver history_budget/e17_coldstart.py of EvoST (same bundle, same calibrator,
same stream) and adds arms only.  Called by `python -m pilot.evost_run maintain --studies newsensor`:

  python pilot/newsensor_cold.py --bundle B.npz --seed 51 --out DIR [--device cuda:0] [--max-windows N]

Environment:
  EVOST_UPSTREAM        the upstream tree (default: ../EvoST beside this repository)
  NEWSENSOR_HISTORIES   the histories of the curve in windows (default "0,64,256,512,1024,2048")
  NEWSENSOR_PARTS       a space list of `curve`, `oracle`, `method`, `blend` and `guard` (default: `curve oracle`; the study
                        names `newsensor_method`, `newsensor_blend` and `newsensor_guard` of the runner set the last three;
                        `newsensor_fmcontext` sets the part `fmcontext`)
  NEWSENSOR_DUMP_STRIDE n > 0 writes the calibrated forecasts of one stream window of n to <out>/forecasts.npz: every arm at
                        the new sensors, the arms same and konly at the established sensors
  NEWSENSOR_BLEND_ARMS  the arms of the part `blend` among ser, mix, res (default: the three)
                        mix: stat + gamma x (ser - stat), one gamma per history from the established sensors by leave-one-out
                        res: ser + a kernel ridge map from the static data to the row that the series fit does not explain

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

Part `method`: an identity in closed form, with no pass through the model.
  c<h>_ser              h in 64, 256, 1024.  Each new row is a combination of at most 20 established rows.  The weights
                        (>= 0, sum 1) come from a least-squares fit of the raw series of the new sensor, from its arrival
                        on, on the raw series of its 100 nearest established sensors (the distance of the rule `prof0`).
  c0_stat               zero history.  A kernel ridge map from the static data of a sensor (position, sensor type,
                        freeway and direction; bundles/static/<name>.npz of pilot/newsensor_static.py) to its identity,
                        fit on the established sensors.  The kernel and the ridge weight come from the leave-one-out
                        error over the established sensors.  A new sensor with no static data gets the mean row.
  Baselines in the same run: c0_mean, c0_geo0, c64_mean and c<h>_prof0.

Part `guard`: the split read (plan, Section 5e).
  c<h>_<scheme>_split   the forecast of a new sensor comes from the pass on all sensors with the table of <scheme>; the forecast
                        of an established sensor comes from a pass on the established sensors alone, as in the arm konly.
  Arms: konly, c0_stat_split, c<h>_res_split for h in 64, 256, 512, and the arms of the part `blend` without mix.

Part `fmcontext` (Survey/experiments/fmcontext-plan.md): the arms that a foundation model with a borrowed context is compared with.
"""
import json
import os
from pathlib import Path
import sys
import time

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
METHOD, METHOD_H, CANDIDATES = ('ser', 'stat', 'mix', 'res'), (64, 256, 1024), 100
BLEND_H, BLEND_ARMS = (64, 256, 512), tuple(os.environ.get('NEWSENSOR_BLEND_ARMS', 'ser mix res').split())
RELEASED, SPLIT = ('mean', 'geo0', 'prof0', 'pinit'), '_split'
DUMP_STRIDE, DUMP_OLD = int(os.environ.get('NEWSENSOR_DUMP_STRIDE', '0')), ('same', 'konly')
STATIC_GRID = dict(sigma_km=(1., 3., 10., 30.), other_type=(0., .3, 1.), other_road=(.3, 1.), offset=(0., .1), ridge=(1e-3, 1e-2, 1e-1, 1., 10.))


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


def combine_each(gram, cross, limit=None, allowed=None, steps=2000):
    """As `combine`, with its own donors for each row: gram [u, c, c], cross [u, c] -> weights [u, c]."""
    step = 1. / torch.linalg.eigvalsh(gram)[:, -1:].clamp_min(1e-12)

    def solve(ok):
        w = simplex(torch.full_like(cross, 1. / cross.shape[1]), ok)
        z, a = w.clone(), 1.
        for _ in range(steps):
            new = simplex(z - step * (torch.bmm(z[:, None], gram)[:, 0] - cross), ok)
            b = (1 + (1 + 4 * a * a) ** .5) / 2
            z, w, a = new + (a - 1) / b * (new - w), new, b
        return w

    w = solve(allowed)
    if limit is not None and limit < cross.shape[1]:
        top = torch.zeros_like(w, dtype=torch.bool).scatter_(1, w.topk(limit, dim=1).indices, True)
        w = solve(top if allowed is None else top & allowed)
    return w


class NewSensorBundle(c17.ColdBundle):
    def series_weights(self, h, device, established=False):
        """Positions inside K [new sensors, c] and weights [new sensors, c] from the raw series from the arrival on.
        `established`: the same fit for each established sensor, with the other established sensors as donors (leave-one-out);
        a third value says which of them have a fit."""
        key = ('ser', h, established)
        if key not in self._anchor:
            began = time.time()
            K, U = (v.cpu().numpy() for v in self.split(device))
            raw = np.asarray(self.z['raw_train'], np.float64)[self.arrival(h):]          # only rows from the arrival on are read
            fin = np.isfinite(raw)
            v = np.where(fin, raw, 0.)
            if established:
                U = K
            a, ma, b, mb = v[:, U].T, fin[:, U].T.astype(np.float64), v[:, K].T, fin[:, K].T.astype(np.float64)
            both = ma @ mb.T
            dist = ((a ** 2) @ mb.T + ma @ (b ** 2).T - 2 * a @ b.T) / np.maximum(both, 1.)   # the distance of the released rule `prof0`
            dist[both < .2 * raw.shape[0]] = np.inf
            dist[:, mb.mean(1) < .2] = np.inf
            if established:
                np.fill_diagonal(dist, np.inf)                                        # a sensor is not its own donor
            c = min(CANDIDATES, len(K))
            cand = np.argsort(dist, axis=1, kind='stable')[:, :c]
            ok = np.isfinite(np.take_along_axis(dist, cand, 1))
            blind = ok.sum(1) < min(e10.K, len(K))                                   # as in the release: no usable observation
            weights, residual = np.zeros((len(U), c)), np.full(len(U), np.nan)
            bt = torch.as_tensor(b, device=device)
            for s in range(0, len(U), 64):
                rows = np.flatnonzero(~blind[s:s + 64]) + s
                if not len(rows):
                    continue
                t, m = torch.as_tensor(a[rows], device=device), torch.as_tensor(ma[rows], device=device)
                d = bt[torch.as_tensor(cand[rows], device=device)] * m[:, None]      # [rows, c, times]; times that the new sensor did not observe count nothing
                scale = (t ** 2).sum(1).clamp_min(1e-12)[:, None]
                w = combine_each(torch.bmm(d, d.transpose(1, 2)) / scale[:, :, None], torch.bmm(d, t[:, :, None])[:, :, 0] / scale,
                                 DONORS, torch.as_tensor(ok[rows], device=device))
                fit = torch.bmm(w[:, None], d)[:, 0]
                centre = t - (t.sum(1) / m.sum(1).clamp_min(1))[:, None] * m
                weights[rows] = w.cpu().numpy()
                residual[rows] = ((fit - t).norm(dim=1) / centre.norm(dim=1).clamp_min(1e-12)).cpu().numpy()
            if blind.any() and not established:                                      # the donors of the released rule (random for such a sensor), equal weights
                A = self.anchors(h, device)['prof'][blind]
                cand[blind, :A.shape[1]], weights[blind] = A, 0.
                weights[blind, :A.shape[1]] = 1. / A.shape[1]
            assert np.allclose(weights[~blind].sum(1), 1., atol=1e-6) and (weights >= 0).all() and (established or np.allclose(weights.sum(1), 1., atol=1e-6))
            self.info['series%s@%d' % ('_established' if established else '', h)] = dict(rows_read=int(raw.shape[0]), candidates=int(c), donors_limit=DONORS, donors_used_mean=float((weights > 1e-6).sum(1).mean()),
                                              largest_weight_mean=float(weights.max(1).mean()), series_relative_residual_mean=float(np.nanmean(residual)),
                                              new_sensors_without_observations=int(blind.sum()), seconds=time.time() - began)
            self._anchor[key] = (torch.as_tensor(cand, device=device), torch.as_tensor(weights, device=device), torch.as_tensor(~blind, device=device))
        return self._anchor[key] if established else self._anchor[key][:2]

    def static_data(self, device):
        """The static data of the sensors: who has a position, the plane coordinates in km, the codes of type and road."""
        if 'static_data' not in self._anchor:
            K, U = (v.cpu().numpy() for v in self.split(device))
            z = np.load(self.path.parent.parent / 'static' / self.path.name)
            assert [str(s) for s in z['sensor_ids']] == [str(s) for s in self.z['sensor_ids']]
            has = z['found'] & np.isfinite(z['lat']) & np.isfinite(z['lon'])
            lat0, lon0 = np.nanmean(z['lat'][has]), np.nanmean(z['lon'][has])
            xy = np.stack([(z['lon'] - lon0) * 111.32 * np.cos(np.deg2rad(lat0)), (z['lat'] - lat0) * 110.57], 1)   # kilometres
            kind = np.unique(z['type'], return_inverse=True)[1]
            road = np.unique(np.char.add(np.char.add(z['fwy'], '|'), z['dir']), return_inverse=True)[1]
            self._anchor['static_data'] = dict(K=K, U=U, has=has, xy=xy, kind=kind, road=road, first_seen=int(z['first_seen'][U].sum()))
        return self._anchor['static_data']

    def static_map(self, device, y, keep):
        """A kernel ridge map from the static data to the rows y [sensors of K where `keep`, d] (`keep`: bool over K, numpy).
        The grid point has the least leave-one-out error.  Returns the map at the new sensors that have static data [those, d],
        the leave-one-out value at each fit sensor [as y], and a record."""
        began, st = time.time(), self.static_data(device)
        xy, kind, road = st['xy'], st['kind'], st['road']
        fit, new = st['K'][keep], st['U'][st['has'][st['U']]]
        T = lambda v: torch.as_tensor(v, device=device)

        def kernel(p, q, sigma, other_type, other_road, offset):
            d2 = ((T(xy[p])[:, None] - T(xy[q])[None]) ** 2).sum(2)
            same = lambda code, low: torch.where(T(code[p])[:, None] == T(code[q])[None], 1., low)
            return same(kind, other_type) * same(road, other_road) * (torch.exp(-d2 / (2 * sigma * sigma)) + offset)

        best, total = None, float((y ** 2).sum())
        for sigma in STATIC_GRID['sigma_km']:
            for other_type in STATIC_GRID['other_type']:
                for other_road in STATIC_GRID['other_road']:
                    for offset in STATIC_GRID['offset']:
                        lam, vec = torch.linalg.eigh(kernel(fit, fit, sigma, other_type, other_road, offset))
                        lam, proj = lam.clamp_min(0), vec.T @ y
                        for ridge in STATIC_GRID['ridge']:
                            shrink = lam / (lam + ridge)
                            left = y - vec @ (shrink[:, None] * proj)
                            loo = left / (1 - (vec ** 2 * shrink[None]).sum(1)).clamp_min(1e-6)[:, None]
                            score = float((loo ** 2).sum()) / total               # 1 = the error of a zero map
                            if best is None or score < best[0]:
                                best = (score, dict(sigma_km=sigma, other_type=other_type, other_road=other_road, offset=offset, ridge=ridge), y - loo)
        c = best[1]
        args = (c['sigma_km'], c['other_type'], c['other_road'], c['offset'])
        gram = kernel(fit, fit, *args)
        alpha = torch.linalg.solve(gram + c['ridge'] * torch.eye(len(fit), device=device, dtype=gram.dtype), y)
        out = kernel(new, fit, *args) @ alpha if len(new) else y.new_zeros(0, y.shape[1])
        info = dict(established_with_static=int(st['has'][st['K']].sum()), fit_sensors=int(len(fit)), established=int(len(st['K'])),
                    new_with_static=int(len(new)), new=int(len(st['U'])), new_by_first_snapshot=st['first_seen'],
                    leave_one_out_relative_error=best[0], chosen=c, grid={k: list(v) for k, v in STATIC_GRID.items()}, seconds=time.time() - began)
        return out, best[2], info

    def static_rows(self, device):
        """Rows [12, new sensors, 80] from a kernel ridge map of the static data, fit on the established sensors."""
        if 'stat' not in self._anchor:
            st = self.static_data(device)
            K, U, has = st['K'], st['U'], st['has']
            ek = self.mature(device).double()
            mean = ek.mean(1, keepdim=True)
            y = (ek - mean)[:, torch.as_tensor(has[K], device=device)].permute(1, 0, 2).reshape(int(has[K].sum()), -1)   # [fit sensors, 12 x 80]
            out, loo, self.info['static'] = self.static_map(device, y, has[K])
            rows = mean.expand(-1, len(U), -1).clone()
            if len(out):
                rows[:, torch.as_tensor(has[U], device=device)] += out.reshape(len(out), ek.shape[0], ek.shape[2]).permute(1, 0, 2)
            self._anchor['stat'], self._anchor['stat_loo'] = rows.float().contiguous(), loo
        return self._anchor['stat']

    def blend_rows(self, h, scheme, device):
        """Rows [12, new sensors, 80] that join the series fit and the static data (schemes mix and res)."""
        st = self.static_data(device)
        K, U, has = st['K'], st['U'], st['has']
        ek = self.mature(device).double()                                             # [12, established, 80]
        flat = lambda rows: rows.permute(1, 0, 2).reshape(rows.shape[1], -1)
        e, mean = flat(ek), flat(ek).mean(0, keepdim=True)

        def fitted(cand, w):                                                          # the rows of the series fit, [sensors, 12 x 80]
            out = []
            for i in range(0, len(cand), 128):
                out.append(flat((ek[:, cand[i:i + 128]] * w[None, i:i + 128, :, None]).sum(2)))
            return torch.cat(out)

        r_new = fitted(*self.series_weights(h, device))
        cand, w, ok = self.series_weights(h, device, established=True)
        r_old, ok = fitted(cand, w), ok.cpu().numpy()
        has_new = torch.as_tensor(has[U], device=device)
        if scheme == 'mix':
            stat = flat(self.static_rows(device).double())                            # the map at the new sensors (the mean row with no static data)
            both = torch.as_tensor(ok[has[K]], device=device)
            s_old = mean + self._anchor['stat_loo'][both]                             # the leave-one-out row of the map
            t, d = e[torch.as_tensor(has[K] & ok, device=device)] - s_old, r_old[torch.as_tensor(has[K] & ok, device=device)] - s_old
            gamma = float(((t * d).sum() / (d * d).sum().clamp_min(1e-30)).clamp(0, 1))
            out = stat + gamma * (r_new - stat)
            self.info['mix@%d' % h] = dict(gamma=gamma, sensors=int(both.sum()),
                                           error_stat=float((t ** 2).sum()), error_ser=float(((t - d) ** 2).sum()), error_mix=float(((t - gamma * d) ** 2).sum()))
        else:
            keep = has[K] & ok
            left = (e - r_old)[torch.as_tensor(keep, device=device)]
            centre = left.mean(0, keepdim=True)
            add, _, info = self.static_map(device, left - centre, keep)
            out = r_new + centre
            if len(add):
                out[has_new] += add
            info['residual_to_row_norm'] = float(left.norm() / (e - mean)[torch.as_tensor(keep, device=device)].norm())
            self.info['res@%d' % h] = info
        return out.reshape(len(U), ek.shape[0], ek.shape[2]).permute(1, 0, 2).float().contiguous()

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
        scheme = scheme.removesuffix(SPLIT)
        key = (h, scheme)
        if scheme in METHOD:
            if key not in self._cold:
                K, U = self.split(device)
                ek = self.mature(device)
                full = torch.empty(ek.shape[0], self.n, ek.shape[2], device=device)
                full[:, K] = ek
                if scheme == 'ser':
                    cand, w = self.series_weights(h, device)
                    full[:, U] = (ek[:, cand].double() * w[None, :, :, None]).sum(2).to(ek.dtype)
                elif scheme == 'stat':
                    full[:, U] = self.static_rows(device)
                else:
                    full[:, U] = self.blend_rows(h, scheme, device)
                assert bool(torch.isfinite(full).all())
                self._cold[key] = full.contiguous()
            return self._cold[key]
        if scheme not in ORACLE:
            return super().cold_table(h, scheme, device)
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

    def _forward(self, key, x_raw, device, sub):
        cold = c17.parse(key[3])
        if cold is None or not cold[1].endswith(SPLIT):
            return super()._forward(key, x_raw, device, sub)
        self.cold_table(cold[0], cold[1], device)                                     # the fit of the table is not a part of the timed pass
        sync = lambda: torch.cuda.synchronize() if device.type == 'cuda' else None
        began = time.time()
        out = super()._forward(key, x_raw, device, sub)
        sync()
        middle = time.time()
        K, _ = self.split(device)
        x = g.normalize_x(x_raw, *self.norm[key[2]]).to(device)
        model, ek = self.model(key[1], device), self.mature(device)
        for i in range(0, len(x), sub):
            out[i:i + sub, K.to(out.device)] = model(x[i:i + sub][:, K], ek).to(out.dtype).to(out.device)
        sync()
        record = self.info.setdefault('split_seconds', dict(all_sensors=0., established_alone=0., windows=0))
        record['all_sensors'] += middle - began
        record['established_alone'] += time.time() - middle
        record['windows'] += len(x)
        return out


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
    if 'method' in PARTS:
        static = (B.path.parent.parent / 'static' / B.path.name).exists()
        B.info['static_bundle'] = static
        wanted = [(0, 'mean'), (0, 'geo0'), (0, 'stat'), (64, 'mean')] + [(h, s) for h in METHOD_H for s in ('prof0', 'ser')]
        names = {a['name'] for a in arms}
        arms += [cold(h, s) for h, s in wanted if 'c%d_%s' % (h, s) not in names and (geo or s != 'geo0') and (static or s != 'stat')]
    if 'blend' in PARTS:
        static = (B.path.parent.parent / 'static' / B.path.name).exists()
        assert static, 'the part blend needs the static bundle'
        wanted = [(0, 'mean'), (0, 'geo0'), (0, 'stat')] + [(h, s) for h in BLEND_H for s in RELEASED + BLEND_ARMS]
        wanted += [(1024, s) for s in ('prof0', 'pinit', 'ser')]
        names = {a['name'] for a in arms}
        arms += [cold(h, s) for h, s in wanted if 'c%d_%s' % (h, s) not in names and (geo or s != 'geo0')]
    if 'guard' in PARTS:
        assert (B.path.parent.parent / 'static' / B.path.name).exists(), 'the part guard needs the static bundle'
        wanted = [(0, s) for s in ('mean', 'geo0', 'stat', 'stat' + SPLIT)] + [(h, s) for h in BLEND_H for s in RELEASED + ('ser', 'res', 'res' + SPLIT)]
        wanted += [(1024, s) for s in ('prof0', 'pinit', 'ser')]
        names = {a['name'] for a in arms}
        arms += [arm('konly', B.old, 'konly')] + [cold(h, s) for h, s in wanted if 'c%d_%s' % (h, s) not in names and (geo or s != 'geo0')]
    if 'fmcontext' in PARTS:
        assert geo and (B.path.parent.parent / 'static' / B.path.name).exists(), 'the part fmcontext needs the graph and the static bundle'
        arms = [arm('same', B.year, 'full'), arm('konly', B.old, 'konly')]
        arms += [cold(h, s) for h, s in [(0, s) for s in ('mean', 'geo0', 'stat')] + [(64, s) for s in ('geo0', 'prof0', 'pinit', 'res')]
                 + [(256, s) for s in ('prof0', 'pinit', 'res')] + [(1024, s) for s in ('prof0', 'pinit')]]
    B.info['arm_names'] = [a['name'] for a in arms]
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


def stream(model, T, chunk_fn, delay=12, cadence=64, on_window=None, chunk=512):
    """g.rls_stream; the final stream over validation and test also writes the forecasts of one window of DUMP_STRIDE."""
    B = e10.RefreshBundle.last
    names = B.info.get('arm_names', [])
    if not DUMP_STRIDE or on_window is None or len(model.count) != B.n * len(names):           # the selection streams have 8 settings of one arm
        return released_stream(model, T, chunk_fn, delay, cadence, on_window, chunk)
    assert len(names) != len(e3.RIDGES) * len(e3.FORGETS) and len(B.z['raw_val']) == len(B.z['raw_test'])
    K, U = B.split(model.device)
    half, new, old, index = T // 2, [], [], []

    def keep(t, pred, y, count):
        on_window(t, pred, y, count)
        if (t % half) % DUMP_STRIDE == 0:
            p = pred.reshape(len(names), B.n, -1).float()
            new.append(p[:, U].cpu())
            old.append(p[[names.index(a) for a in DUMP_OLD]][:, K].cpu())
            index.append(t % half)

    out = released_stream(model, T, chunk_fn, delay, cadence, keep, chunk)
    both = lambda v: torch.stack(v, 1).reshape(v[0].shape[0], 2, len(index) // 2, *v[0].shape[1:]).numpy()
    np.savez(Path(sys.argv[sys.argv.index('--out') + 1]).resolve() / 'forecasts.npz', arms=np.asarray(names), arms_old=np.asarray(DUMP_OLD),
             stride=DUMP_STRIDE, index=np.asarray(index[:len(index) // 2]), new=both(new), old=both(old))
    return out


released_stream = g.rls_stream
g.rls_stream = stream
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
