"""Chronos-2 at the sensors that were added to a network, with the missing part of the context borrowed from established
sensors (Survey/experiments/fmcontext-plan.md).  Zero-shot: nothing is trained.  Runs in the venv of the model (pilot/fmcontext.sbatch).

  python -m pilot.fmcontext run --period pems06:2020 --portion val --cells h64_near h64_short week
  python -m pilot.fmcontext check --period pems06:2020 [--stored out.npz]
  python -m pilot.fmcontext run --model tirex2g ...   TiRex-2-g (arXiv 2607.01204) in place of Chronos-2, the univariate cells only
  python -m pilot.fmcontext run --period metrla ...   a dataset with no real arrival (metrla, chengdu, shenzhen): 20 % of its
                                                     sensors, drawn with seed 0, are new at each window; split 70/10/20

A cell is h<h>_<arm>, with h the history in windows (the arm reads the last h + 35 rows of the new sensor, or 12 rows at
h = 0), or `week` (the real record, new sensors), or `weekold` (the real record, established sensors).  Arms:
  short                    own rows only
  rand, near, local, fit   the rows before the own rows are borrowed: 5 random donors, the 5 best scaled donors, the same
                           among the 50 nearest by position, a combination of the 100 best scaled donors (no row when none is valid)
  near_group, local_group  the same, and the 5 donors are further variates of the item
  group                    own rows, with the donors of `near` as further variates
  retr                     RAEF (arXiv 2608.14054): the nearest 16 of 10,000 training windows, written before the own rows
  raefcode                 as retr, with the score and the order of the released code of RAEF
  cguard, cgridge          the 100 candidates of `fit` rebuild the rows before the own rows by the conditional expectation of
                           ContextGuard (github.com/XingjianZhang-dev/contextguard), with no gate: its pooled pairwise moments
                           and ridge 1e-3, or its ridge estimator on the complete rows
Writes results/fmcontext/<district>_<year> or <dataset>/<portion>_s<stride>[_<model>]/<cell>.npy [windows, sensors, 12] and <cell>.json, with
no suffix for Chronos-2.  A finished cell is skipped.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('EVOST_UPSTREAM', str(REPO.parent / 'EvoST'))
CONTEXT, STEPS, DONORS, LOCAL, CANDIDATES = 2016, 12, 5, 50, 100
DATABASE, NEAREST, THRESHOLD = 10000, 16, 1.0
RIDGE, GRID, COMPLETE, CHUNK, SOLVES = 1e-3, (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1., 3., 10.), 5, 128, 8192
BUNDLES = 'stae_s59to63'
MODELS = {'chronos2': 'amazon/chronos-2', 'tirex2g': 'NX-AI/TiRex-2-gifteval-zs'}
STATIC, NEW_SHARE, SPLIT = dict(metrla=('METR-LA', 288), chengdu=('CHENGDU', 144), shenzhen=('SHENZHEN', 144)), .2, (.7, .2)


class Period:
    def __init__(self, name, device):
        self.district, year = name.split(':')
        self.year, self.device = int(year), device
        self.folder, self.day = '%s_%d' % (self.district, self.year), 288
        folder = REPO / 'results' / 'evost' / self.district / 'data' / 'bundles'
        z = np.load(folder / BUNDLES / ('%s_%d.npz' % (self.district.upper(), self.year)))
        parts = [np.asarray(z['raw_' + p], np.float64) for p in ('train', 'val', 'test')]
        self.start = dict(val=len(parts[0]), test=len(parts[0]) + len(parts[1]))
        self.windows = dict(val=len(parts[1]) - 2 * STEPS, test=len(parts[2]) - 2 * STEPS)
        raw = np.concatenate(parts)
        raw[~np.isfinite(raw) | (raw == 0)] = np.nan
        self.series = torch.as_tensor(raw, device=device)
        known = np.asarray(z['known/y%d' % (self.year - 5)], bool)
        self.K, self.U = np.flatnonzero(known), np.flatnonzero(~known)
        s = np.load(folder / 'static' / ('%s_%d.npz' % (self.district.upper(), self.year)))
        assert s['found'].all()
        xy = np.stack([s['lon'] * np.cos(np.deg2rad(np.nanmean(s['lat']))), s['lat']], 1)
        new, old = xy[self.U], xy[self.K]
        new = np.where(np.isfinite(new).all(1, keepdims=True), new, np.nanmean(old, 0))          # a new sensor with no position: the mean position
        far = np.nan_to_num(((new[:, None] - old[None]) ** 2).sum(2), nan=np.inf)                # an established sensor with no position is last
        self.by_distance = torch.as_tensor(np.argsort(far, 1, kind='stable')[:, :LOCAL], device=device)
        self._database = None
        self.notes = {}

    def end(self, portion, i):
        return self.start[portion] + i + STEPS

    def database(self, length):
        if self._database is None:
            rng = np.random.default_rng(0)
            rows = self.series[:self.start['val'], self.K]
            first = torch.as_tensor(rng.integers(0, len(rows) - length, 4 * DATABASE), device=self.device)
            sensor = torch.as_tensor(rng.integers(0, len(self.K), 4 * DATABASE), device=self.device)
            w = rows[first[:, None] + torch.arange(length, device=self.device)[None], sensor[:, None]]
            self._database = w[torch.isfinite(w).all(1)][:DATABASE]
            assert len(self._database) == DATABASE
        return self._database


def graph_hops(a):
    hops = np.full(a.shape, np.inf)
    reached = np.eye(len(a), dtype=bool)
    hops[reached], front, step = 0, reached.copy(), a.astype(np.float64)
    for k in range(1, len(a)):
        front = (front @ step > 0) & ~reached
        if not front.any():
            break
        hops[front], reached = k, reached | front
    return hops


class Static(Period):
    def __init__(self, name, device):
        stem, self.day = STATIC[name]
        self.district, self.year, self.device, self.folder = name, 0, device, name
        folder = Path(os.environ['NAS_DATA_ROOT']) / 'PEMS'
        raw = np.asarray(np.load(folder / (stem + '.npz'))['data'][..., 0], np.float64)
        raw[~np.isfinite(raw) | (raw == 0)] = np.nan
        rows, sensors = raw.shape
        train, test = round(SPLIT[0] * rows), round(SPLIT[1] * rows)
        self.start = dict(val=train, test=rows - test)
        self.windows = dict(val=rows - test - train - 2 * STEPS, test=test - 2 * STEPS)
        self.series = torch.as_tensor(raw, device=device)
        new = np.zeros(sensors, bool)
        new[np.random.default_rng(0).choice(sensors, round(NEW_SHARE * sensors), replace=False)] = True
        self.K, self.U = np.flatnonzero(~new), np.flatnonzero(new)
        with open(folder / ('adj_%s.pkl' % stem), 'rb') as f:
            a = pickle.load(f, encoding='latin1')
        a = np.asarray(a[2] if isinstance(a, list) else a) > 0                      # METR-LA keeps the DCRNN form: ids, index, matrix
        hops = graph_hops(a | a.T)
        self.by_distance = torch.as_tensor(np.argsort(hops[self.U][:, self.K], 1, kind='stable')[:, :LOCAL], device=device)
        self._database = None
        self.notes = {}


def period(name, device):
    return Period(name, device) if ':' in name else Static(name, device)


def zero(a):
    return torch.nan_to_num(a, nan=0.)


def scaled_error(own, donors, usable):
    """own [c, u], donors [c, k] -> the least-squares scale and the mean squared error after it, both [u, k]; joint rows only."""
    mu, mk = torch.isfinite(own).double(), torch.isfinite(donors).double()
    u, k = zero(own), zero(donors)
    cross, kk, uu, joint = u.T @ k, mu.T @ (k * k), (u * u).T @ mk, mu.T @ mk
    scale = cross / kk.clamp_min(1e-9)
    error = (uu - scale * cross) / joint.clamp_min(1)
    bad = (joint < .5 * mu.sum(0)[:, None]) | ~usable[None] | (kk <= 0)
    return scale, error.masked_fill(bad, float('inf'))


def combination(own, donors, scale, error):
    """The weights (at or above zero, sum 1) of the best scaled donors: (positions [u, c], weights [u, c])."""
    from pilot.newsensor_cold import combine_each
    value, cand = error.topk(min(CANDIDATES, error.shape[1]), dim=1, largest=False)
    ok = torch.isfinite(value)
    m = torch.isfinite(own).double().T
    d = zero(donors).T[cand] * scale.gather(1, cand)[:, :, None] * m[:, None]
    t = zero(own).T
    size = (t ** 2).sum(1).clamp_min(1e-9)
    gram = torch.bmm(d, d.transpose(1, 2)) / size[:, None, None]
    weights = combine_each(gram, torch.bmm(d, t[:, :, None])[:, :, 0] / size[:, None], None, ok, steps=300)
    return cand, weights.masked_fill(~ok.any(1, keepdim=True), 0.)           # no valid candidate: the simplex step returns rounding noise


def borrowed(P, own, week, arm, rng):
    """The donors of an arm that borrows rows: positions inside K, scales and weights, each [new sensors, donors]."""
    c = len(own)
    blind = torch.isfinite(own).sum(0) < 3
    usable = torch.isfinite(week).double().mean(0) >= .9
    scale, error = scaled_error(own, week[-c:], usable)
    base = arm.removesuffix('_group')
    if base == 'local':
        keep = torch.zeros_like(error, dtype=torch.bool).scatter_(1, P.by_distance, True)
        error = error.masked_fill(~keep, float('inf'))
    if base == 'rand':
        pool = np.flatnonzero(usable.cpu().numpy())
        donors = torch.as_tensor(np.stack([rng.choice(pool, DONORS, replace=False) for _ in P.U]), device=P.device)
        weights = torch.full(donors.shape, 1. / DONORS, dtype=torch.float64, device=P.device)
    elif base == 'fit':
        donors, weights = combination(own, week[-c:], scale, error)
    else:
        value, donors = error.topk(DONORS, dim=1, largest=False)
        weights = torch.isfinite(value).double()
    factor = scale.gather(1, donors)
    if blind.any():
        near = P.by_distance[blind][:, :DONORS]
        donors[blind, :DONORS], factor[blind] = near, 1.
        weights[blind] = 0.
        weights[blind, :DONORS] = 1.
    return donors, factor, weights


def contexts(P, portion, i, cell, rng):
    """The input of Chronos-2 at one window: [sensors, variates, rows]; the first variate is the sensor that is forecast."""
    e = P.end(portion, i)
    if cell in ('week', 'weekold'):
        return P.series[e - CONTEXT:e][:, P.K if cell == 'weekold' else P.U].T[:, None]
    h, arm = cell[1:].split('_', 1)
    c = STEPS if h == '0' else int(h) + 35
    own = P.series[e - c:e][:, P.U]
    if arm == 'short':
        return own.T[:, None]
    blind = torch.isfinite(own).sum(0) < 3
    if arm in ('retr', 'raefcode'):
        return retrieved(P, own, blind, released=arm == 'raefcode')
    week = P.series[e - CONTEXT:e][:, P.K]
    if arm in ('cguard', 'cgridge'):
        usable = torch.isfinite(week).double().mean(0) >= .9
        return rebuilt(P, own, week, scaled_error(own, week[-c:], usable)[1], blind, arm)
    donors, factor, weights = borrowed(P, own, week, arm, rng)
    record = week.T[donors] * factor[:, :, None]
    seen = torch.isfinite(record).double() * weights[:, :, None]
    filled = (zero(record) * weights[:, :, None]).sum(1) / seen.sum(1)
    item = torch.cat([filled[:, :-c] if arm != 'group' else torch.full_like(filled[:, :-c], float('nan')), own.T], 1)[:, None]
    return torch.cat([item, record], 1) if arm.endswith('group') else item


def standard(x):
    """statistics.py, _segments: each channel of [sensors, rows, channels] on its finite rows; population scale, 1 below 1e-6."""
    f = torch.isfinite(x)
    n = f.sum(1, keepdim=True).clamp_min(1)
    mean = zero(x).sum(1, keepdim=True) / n
    scale = (zero(x - mean) ** 2).sum(1, keepdim=True).div(n).sqrt()
    scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
    return (x - mean) / scale, mean[:, 0], scale[:, 0]


def pooled(z):
    """statistics.py, pooled_moments (Eq. 1), with every row in the fit segment."""
    f = torch.isfinite(z).double()
    mean = zero(z).sum(1) / f.sum(1).clamp_min(1)
    centered = zero(z - mean[:, None])
    outer, pairs = centered.transpose(1, 2) @ centered, f.transpose(1, 2) @ f
    cov = torch.where(pairs > 1, outer / (pairs - 1).clamp_min(1), torch.zeros_like(outer))
    cov = (cov + cov.transpose(1, 2)) / 2
    d = torch.diagonal(cov, dim1=1, dim2=2)
    d.copy_(torch.where(d > 1e-6, d, torch.ones_like(d)))
    return mean, cov + 1e-6 * torch.eye(cov.shape[1], dtype=cov.dtype, device=cov.device)


def ridge_moments(z, rows, channel):
    """estimators.py, ridge_estimator and as_repair_inputs: the penalty of the grid by the chronological 80/20 rule on the
    complete rows, scored over every channel, then the moments of all complete rows with that penalty added."""
    eye = torch.eye(z.shape[2], dtype=z.dtype, device=z.device)
    v = torch.where(rows[:, :, None] & channel[:, None], z, torch.zeros_like(z))
    n = rows.sum(1)
    rank = rows.cumsum(1) - 1
    first = (.8 * n).long()
    inner, held = rows & (rank < first[:, None]), rows & (rank >= first[:, None])
    k = inner.sum(1).double().clamp_min(1)
    m = (v * inner[:, :, None]).sum(1) / k[:, None]
    d = (v - m[:, None]) * inner[:, :, None]
    s = d.transpose(1, 2) @ d / (k - 1).clamp_min(1)[:, None, None]
    lam = torch.tensor(GRID, dtype=z.dtype, device=z.device)
    theta = torch.linalg.inv(s[:, None] + lam[None, :, None, None] * eye)
    r = ((v - m[:, None])[:, None] @ theta) / torch.diagonal(theta, dim1=2, dim2=3)[:, :, None]
    h = held.double()
    hk = h.sum(1).clamp_min(1)
    hm = (v * h[:, :, None]).sum(1) / hk[:, None]
    var = (((v - hm[:, None]) ** 2) * h[:, :, None]).sum(1) / hk[:, None]
    err = ((r ** 2) * h[:, None, :, None]).sum(2) / hk[:, None, None]
    score = (err / var.clamp_min(1e-12)[:, None] * channel[:, None]).sum(2) / channel.sum(1, keepdim=True)
    chosen = lam[score.argmin(1)]
    mean = (v * rows[:, :, None]).sum(1) / n.double().clamp_min(1)[:, None]
    d = (v - mean[:, None]) * rows[:, :, None]
    cov = d.transpose(1, 2) @ d / (n - 1).double().clamp_min(1)[:, None, None]
    cov = torch.where(channel[:, :, None] & channel[:, None], cov, eye.expand_as(cov))
    return mean, cov + (chosen - RIDGE)[:, None, None] * eye, chosen


def expectation(z, mean, cov):
    """repair.py, conditional_reconstruct (Eq. 2) for channel 0 at each row of z [sensors, rows, channels], from the channels
    that are observed in that row."""
    obs = torch.isfinite(z[:, :, 1:])
    x = torch.where(obs, z[:, :, 1:] - mean[:, None, 1:], torch.zeros_like(z[:, :, 1:]))
    peers, link = cov[:, 1:, 1:], cov[:, 0, 1:]
    seen = obs.any(1)
    system = peers * (seen[:, :, None] & seen[:, None]) + torch.diag_embed(torch.ones_like(link).masked_fill(seen, RIDGE))
    full = (obs == seen[:, None]).all(2)
    out = (link[:, None] @ torch.linalg.solve(system, x.transpose(1, 2)))[:, 0] + mean[:, :1]
    at = (~full).nonzero()
    for part in at.split(SOLVES):
        u, r = part[:, 0], part[:, 1]
        o = obs[u, r]
        a = peers[u] * (o[:, :, None] & o[:, None]) + torch.diag_embed(torch.ones_like(x[u, r]).masked_fill(o, RIDGE))
        out[u, r] = (link[u] * torch.linalg.solve(a, x[u, r])).sum(1) + mean[u, 0]
    return out


def rebuilt(P, own, week, error, blind, arm):
    c = len(own)
    value, cand = error.topk(min(CANDIDATES, error.shape[1]), dim=1, largest=False)
    ok = torch.isfinite(value)
    out, chosen, fallback = [], [], torch.zeros(len(P.U), dtype=torch.bool, device=P.device)
    for part in torch.arange(len(P.U), device=P.device).split(CHUNK):
        peers = week[:, cand[part]].permute(1, 0, 2)
        peers = torch.where(ok[part][:, None], peers, torch.full_like(peers, float('nan')))
        new = torch.full_like(peers[:, :, 0], float('nan'))
        new[:, -c:] = own[:, part].T
        z, mu, sd = standard(torch.cat([new[:, :, None], peers], 2))
        if arm == 'cguard':
            mean, cov = pooled(z)
        else:
            channel = torch.cat([torch.ones_like(ok[part][:, :1]), ok[part]], 1)
            rows = (torch.isfinite(z[:, -c:]) | ~channel[:, None]).all(2)
            fallback[part] = rows.sum(1) < COMPLETE
            mean, cov, penalty = ridge_moments(z[:, -c:], rows, channel)
            chosen.append(penalty)
        older = expectation(z[:, :-c], mean, cov) * sd[:, :1] + mu[:, :1]
        out.append(torch.cat([older, own[:, part].T], 1))
    out = torch.cat(out)
    rule = blind | fallback
    if chosen:
        note = P.notes.setdefault(arm, dict(fallback=0, penalty={}))
        note['fallback'] += int((fallback & ~blind).sum())
        for v in torch.cat(chosen)[~rule].tolist():
            note['penalty']['%g' % v] = note['penalty'].get('%g' % v, 0) + 1
    if rule.any():
        out[rule, :-c] = torch.nanmean(week.T[P.by_distance[rule][:, :DONORS]], 1)[:, :-c]
    return out[:, None]


def retrieved(P, own, blind, released=False):
    c = len(own)
    base = P.database(c + STEPS)
    x = own.T
    m = torch.isfinite(x).double()
    count = m.sum(1).clamp_min(1)
    mean = zero(x).sum(1) / count
    var = ((zero(x) - mean[:, None]) ** 2 * m).sum(1) / count
    b = base[:, :c]
    square = (zero(x) ** 2).sum(1)[:, None] - 2 * zero(x) @ b.T + m @ (b ** 2).T
    if released:                                    # src/raef/model/raef.py: unbiased variance, length of context and future
        scale = var.clamp_min(1e-6) * count / (count - 1).clamp_min(1) * (count + STEPS)
    else:
        scale = var.clamp_min(1e-6) * count
    score, pick = (square / scale[:, None]).topk(NEAREST, dim=1, largest=False)
    out = []
    for s in range(len(x)):
        found, near = base[pick[s]], score[s] < THRESHOLD if released else score[s] <= THRESHOLD
        chosen = found[near].flip(0) if released else found[near]     # the released code puts the nearest window next to the query
        parts = [] if bool(blind[s]) else ([found[~near].mean(0)] if bool((~near).any()) else []) + [chosen.reshape(-1)]
        row = torch.cat(parts + [x[s]])
        out.append(torch.cat([row.new_full((CONTEXT - len(row),), float('nan')), row]))
    return torch.stack(out)[:, None]


def pipeline(model, device):
    if model == 'tirex2g':
        from tirex2 import load_model
        return load_model(MODELS[model], device=device)
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(MODELS[model], device_map=device)


def revision(model):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODELS[model], local_files_only=True)).name


def predict(pipe, items, batch):
    if hasattr(pipe, 'predict_quantiles'):
        q, _ = pipe.predict_quantiles(items.float().cpu(), prediction_length=STEPS, quantile_levels=[.5], batch_size=batch)
        return torch.stack([v[0, :, 0] for v in q]).float().cpu()
    from tirex2 import TimeseriesType
    assert items.shape[1] == 1, 'TiRex-2-g runs the univariate cells only'
    series = [TimeseriesType(target=v, past_covariates=None, future_covariates=None) for v in items.float().cpu()]
    middle = [round(float(q), 6) for q in pipe.quantiles].index(.5)
    out = pipe.forecast(series, prediction_length=STEPS, output_type='torch', batch_size=batch)
    return torch.stack([v[0, middle] for v in out]).float().cpu()


def cell_forecast(P, pipe, portion, index, cell, batch):
    rng = np.random.default_rng(1000 * P.year + len(cell))
    done, waiting, series, wait = [], [], 0, 0.
    for n, i in enumerate(index):
        waiting.append(contexts(P, portion, int(i), cell, rng))
        series += waiting[-1].shape[0] * waiting[-1].shape[1]
        if series >= batch or n == len(index) - 1:
            began = time.time()
            done.append(predict(pipe, torch.cat(waiting), batch))
            wait += time.time() - began
            waiting, series = [], 0
    out = torch.cat(done).reshape(len(index), -1, STEPS).numpy()
    bad = ~np.isfinite(out)
    for n, i in enumerate(index if bad.any() else []):
        e = P.end(portion, int(i))
        last = zero(P.series[e - STEPS:e][:, P.K if cell == 'weekold' else P.U]).amax(0).float().cpu().numpy()
        out[n] = np.where(bad[n], last[:, None], out[n])
    return out, int(bad.any(2).sum()), wait


def run(opt, device):
    P = period(opt.period, device)
    folder = Path(opt.root) / P.folder / ('%s_s%d' % (opt.portion, opt.stride) + ('' if opt.model == 'chronos2' else '_' + opt.model))
    folder.mkdir(parents=True, exist_ok=True)
    index = np.arange(0, P.windows[opt.portion], opt.stride)[:opt.limit or None]
    pipe = rev = None
    for cell in opt.cells:
        target = folder / (cell + '.npy')
        if target.is_file():
            print('skip', folder.name, cell, flush=True)
            continue
        if pipe is None:
            pipe, rev = pipeline(opt.model, opt.device), revision(opt.model)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        began, P.notes = time.time(), {}
        out, bad, wait = cell_forecast(P, pipe, opt.portion, index, cell, opt.batch)
        seconds = time.time() - began
        info = dict(model=opt.model, revision=rev, period=opt.period, portion=opt.portion, cell=cell, stride=opt.stride, windows=len(index), sensors=out.shape[1], not_finite=bad,
                    seconds=seconds, model_seconds=wait, ms_per_sensor_window=1000 * seconds / (out.shape[0] * out.shape[1]), batch=opt.batch,
                    gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else opt.device,
                    peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == 'cuda' else None, job=os.environ.get('SLURM_JOB_ID'),
                    **P.notes.get(cell.split('_', 1)[-1], {}))
        np.save(folder / (cell + '.part.npy'), out)
        (folder / (cell + '.json')).write_text(json.dumps(info, indent=1) + '\n')
        (folder / (cell + '.part.npy')).rename(target)
        print(json.dumps(info), flush=True)


def check(opt, device):
    P = period(opt.period, device)
    cells = opt.cells or ['h%d_%s' % (h, a) for h in (0, 64, 256) for a in ('short', 'rand', 'near', 'local', 'fit', 'near_group', 'local_group')] + [
        'h64_group', 'h64_retr', 'h64_raefcode', 'h16_fit', 'h16_cguard', 'h16_cgridge', 'h64_cguard', 'h64_cgridge', 'week', 'weekold']
    clean = P.series.clone()
    for portion in ('val', 'test'):
        for i in (0, 700, P.windows[portion] - 1):
            e = P.end(portion, i)
            for cell in cells:
                a = contexts(P, portion, i, cell, np.random.default_rng(0))
                P.series = clean.clone()
                P.series[e:] = 1e6
                b = contexts(P, portion, i, cell, np.random.default_rng(0))
                own = STEPS if cell.startswith('h0_') else int(cell[1:].split('_')[0]) + 35 if cell.startswith('h') else None
                if own:
                    P.series[:e - own, P.U] = -1e6
                    d = contexts(P, portion, i, cell, np.random.default_rng(0))
                    assert torch.equal(zero(a), zero(d)), ('the arm reads a row of the new sensor before its arrival', cell, i)
                P.series = clean
                assert torch.equal(zero(a), zero(b)) and torch.equal(torch.isnan(a), torch.isnan(b)), ('the arm reads a later row', cell, i)
                assert torch.isfinite(a[:, 0]).any(1).float().mean() > .9, (cell, i)
    print('K4 pass: no arm reads a row after the forecast time, or a row of a new sensor before its arrival (%d cells, 6 windows)' % len(cells), flush=True)
    if opt.stored:
        z = np.load(opt.stored)
        index = z['idx']
        pipe = pipeline('chronos2', opt.device)
        mine, _, seconds = cell_forecast(P, pipe, 'val', index, 'week', opt.batch)
        theirs = z['week'][:, P.U]
        rows = np.stack([P.series[P.end('val', int(i)):P.end('val', int(i)) + STEPS][:, P.U].T.cpu().numpy() for i in index])
        ok = np.isfinite(rows)
        mae = [float(np.abs(v - rows)[ok].mean()) for v in (mine, theirs)]
        print('K3 %s: MAE %.4f here, %.4f stored, relative difference %.5f' % ('pass' if abs(mae[0] / mae[1] - 1) < .005 else 'FAIL', *mae, mae[0] / mae[1] - 1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('run', 'check'):
        p = sub.add_parser(name)
        p.add_argument('--period', required=True)
        p.add_argument('--device', default='cuda')
        p.add_argument('--batch', type=int, default=1024, help='series per forward pass, donors of a group included')
    sub.choices['run'].add_argument('--portion', choices=('val', 'test'), required=True)
    sub.choices['run'].add_argument('--cells', nargs='+', required=True)
    sub.choices['run'].add_argument('--stride', type=int, default=8)
    sub.choices['run'].add_argument('--limit', type=int, default=0, help='a bounded check only: the first windows')
    sub.choices['run'].add_argument('--root', default=str(REPO / 'results' / 'fmcontext'))
    sub.choices['run'].add_argument('--model', choices=tuple(MODELS), default='chronos2')
    sub.choices['check'].add_argument('--stored', help='forecasts of the same model from another machine')
    sub.choices['check'].add_argument('--cells', nargs='+', help='K4 on these cells only')
    opt = ap.parse_args()
    with torch.no_grad():
        dict(run=run, check=check)[opt.mode](opt, torch.device(opt.device))


if __name__ == '__main__':
    main()
