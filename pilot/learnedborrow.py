"""Donor weights for a new sensor that a small model learns on other cities (Survey/experiments/learnedborrow-plan.md).
Runs in the venv of Chronos-3, which also loads Chronos-2 (pilot/learnedborrow.sbatch).

  python -m pilot.learnedborrow check                 no arm reads a later row, or a row of a new sensor before its arrival
  python -m pilot.learnedborrow bank                  the training cases of the eight cities, from the first 70 % of each record
  python -m pilot.learnedborrow fit                   five seeds for each target, on the other seven cities
  python -m pilot.learnedborrow run [--limit 16]      the contexts and the forecasts of Chronos-2 on the test portion
  python -m pilot.learnedborrow table                 the lines M, C, M16 and D, without a GPU

Writes results/learnedborrow/crosscity_h12/ (fit, forecasts) and results/learnedborrow/compare/LEARNED_BORROW.md.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch
from torch import nn

from pilot import fmcontext as fc

REPO = Path(__file__).resolve().parents[1]
ROOT, COMPARE = REPO / 'results' / 'learnedborrow' / 'crosscity_h12', REPO / 'results' / 'learnedborrow' / 'compare'
CITIES = dict(pems03=('PEMS03', 288), pems04=('PEMS04', 288), pems07=('PEMS07', 288), pems08=('PEMS08', 288), metrla=('METR-LA', 288),
              pemsbay=('PEMS-BAY', 288), chengdu=('CHENGDU', 144), shenzhen=('SHENZHEN', 144))
TARGETS, SEEDS, STRIDE, SERIES = ('pems04', 'pems08', 'metrla', 'pemsbay'), range(5), 8, 1024
GRAPH = dict(pemsbay='adj_mx_bay.pkl')
CONTEXT, STEPS, OWN, CAND, BINS, ROWS = fc.CONTEXT, fc.STEPS, 99, fc.CANDIDATES, 84, 144
CASES, SENSORS, FIT_STEPS = 6000, 8, 4000
GRID = [(k, l) for k in (30, 100) for l in (0., .003, .01, .03, .1)]
BASE = GRID.index((100, 0.))
D = torch.float64
zero = fc.zero


def data_root():
    return Path(os.environ['NAS_DATA_ROOT']) / 'PEMS'


def bank_path(name):
    return Path(os.environ.get('LEARNEDBORROW_BANK', ROOT / 'bank')) / (name + '.pt')


class City(fc.Period):
    def __init__(self, name, device, graph=False):
        stem, self.day = CITIES[name]
        raw = np.asarray(np.load(data_root() / (stem + '.npz'))['data'][..., 0], np.float64)
        raw[~np.isfinite(raw) | (raw == 0)] = np.nan
        self.name, self.n, self.N, self.device = name, *raw.shape, device
        train, test = round(fc.SPLIT[0] * self.n), round(fc.SPLIT[1] * self.n)
        self.start = dict(val=train, test=self.n - test)
        self.windows = dict(val=self.n - test - train - 2 * STEPS, test=test - 2 * STEPS)
        self.x = self.series = torch.as_tensor(raw, device=device)
        new = np.zeros(self.N, bool)
        new[np.random.default_rng(0).choice(self.N, round(fc.NEW_SHARE * self.N), replace=False)] = True
        self.new, self.old = np.flatnonzero(new), np.flatnonzero(~new)
        self.U, self.K = self.new, self.old
        self._database, self.notes = None, {}
        if graph:
            with open(data_root() / GRAPH.get(name, 'adj_%s.pkl' % stem), 'rb') as f:
                a = pickle.load(f, encoding='latin1')
            a = np.asarray(a[2] if isinstance(a, (list, tuple)) else a) > 0
            hops = fc.graph_hops(a | a.T)
            self.by_distance = torch.as_tensor(np.argsort(hops[self.new][:, self.old], 1, kind='stable')[:, :fc.LOCAL].copy(), device=device)


def simplex(v, ok):
    v = v.masked_fill(~ok, -1e30)
    u, _ = torch.sort(v, dim=1, descending=True)
    css = u.cumsum(1) - 1
    k = torch.arange(1, v.shape[1] + 1, device=v.device, dtype=v.dtype)
    rho = ((u - css / k) > 0).to(v.dtype).cumsum(1).argmax(1, keepdim=True)
    return (v - css.gather(1, rho) / (rho + 1).to(v.dtype)).clamp_min(0)


def solve(gram, cross, ok, steps=300):
    """combine_each of pilot/newsensor_cold.py, without its import of the code of EvoST."""
    step = 1. / torch.linalg.eigvalsh(gram)[:, -1:].clamp_min(1e-12)
    w = simplex(torch.full_like(cross, 1. / cross.shape[1]), ok)
    z, a = w.clone(), 1.
    for _ in range(steps):
        new = simplex(z - step * (torch.bmm(z[:, None], gram)[:, 0] - cross), ok)
        b = (1 + (1 + 4 * a * a) ** .5) / 2
        z, w, a = new + (a - 1) / b * (new - w), new, b
    return w


def case(city, e, new, old, h, grid=False):
    """One forecast time: the candidates of fmcontext's `fit` for the sensors `new`, from the donors `old`."""
    c = h + 35
    week = city.x[e - CONTEXT:e][:, old]
    own = city.x[e - c:e][:, new]
    usable = torch.isfinite(week).to(D).mean(0) >= .9
    donors = week[-c:]
    mu, mk = torch.isfinite(own).to(D), torch.isfinite(donors).to(D)
    u, k = zero(own), zero(donors)
    cross, kk, uu, joint = u.T @ k, mu.T @ (k * k), (u * u).T @ mk, mu.T @ mk
    scale = cross / kk.clamp_min(1e-9)
    error = (uu - scale * cross) / joint.clamp_min(1)
    error = error.masked_fill((joint < .5 * mu.sum(0)[:, None]) | ~usable[None] | (kk <= 0), float('inf'))
    value, cand = error.topk(min(CAND, error.shape[1]), dim=1, largest=False)
    ok = torch.isfinite(value)
    s = scale.gather(1, cand)
    m = mu.T
    t = zero(own).T
    size = (t ** 2).sum(1).clamp_min(1e-9)
    d = zero(donors).T[cand] * s[:, :, None] * m[:, None]
    gram, cr = torch.bmm(d, d.transpose(1, 2)) / size[:, None, None], torch.bmm(d, t[:, :, None])[:, :, 0] / size[:, None]
    dead = ~ok.any(1, keepdim=True)
    w = solve(gram, cr, ok).masked_fill(dead, 0.)
    out = dict(error=error, own=own.T, week=week, cand=cand, ok=ok, scale=s, value=value, w=w, c=c, live=(mu.sum(0) >= 3) & ok.any(1), size=size)
    if grid is not False:
        todo = GRID if grid is True else [GRID[grid]]
        eye = torch.eye(gram.shape[1], dtype=D, device=gram.device)
        out['grid'] = torch.stack([solve(gram + l * eye, cr, ok & (torch.arange(ok.shape[1], device=ok.device)[None] < k)).masked_fill(dead, 0.) for k, l in todo], 1)
    return out


def borrowed(q, w, scale=None, rows=None):
    """The borrowed rows before the own rows, [sensors, CONTEXT - c]; w [sensors, candidates]."""
    record = q['week'][:-q['c']].T[q['cand']] * (q['scale'] if scale is None else scale)[:, :, None]
    seen = (torch.isfinite(record).to(D) * w[:, :, None]).sum(1)
    return (zero(record) * w[:, :, None]).sum(1) / seen


def features(q, day):
    """[sensors, candidates, F] and the sensor token [sensors, G]; every value is divided by the level of the own record."""
    c = q['c']
    own = q['own']
    fin = torch.isfinite(own)
    level = (zero(own).sum(1) / fin.sum(1).clamp_min(1)).clamp_min(1e-6)
    rec = q['week'].T[q['cand']] * q['scale'][:, :, None] / level[:, None, None]
    tail, y = rec[:, :, -c:], own[:, None] / level[:, None, None]
    pad = lambda a: torch.nn.functional.pad(zero(a), (OWN - c, 0))
    diff = pad(tail - y)
    part = rec.reshape(*rec.shape[:2], BINS, -1)
    f = torch.isfinite(part)
    bins = zero(part).sum(3) / f.sum(3).clamp_min(1)
    both = (torch.isfinite(tail) & fin[:, None]).to(D)
    n = both.sum(2).clamp_min(1)
    a, b = zero(tail) * both, zero(y) * both
    ma, mb = a.sum(2) / n, b.sum(2) / n
    va, vb = (a * a).sum(2) / n - ma ** 2, (b * b).sum(2) / n - mb ** 2
    corr = ((a * b).sum(2) / n - ma * mb) / (va.clamp_min(1e-9) * vb.clamp_min(1e-9)).sqrt()
    rel = (q['value'].masked_fill(~q['ok'], 0.).clamp_min(0)).sqrt() / level[:, None]
    lw = torch.log(q['w'] + 1e-3)
    rank = torch.arange(rel.shape[1], device=rel.device, dtype=D).expand_as(rel) / CAND
    stat = torch.stack([q['scale'].clamp_min(1e-3).log().clamp(-3, 3), rel, (rel + 1e-3).log(), corr, lw / 5, rank, ma - mb, (va.clamp_min(0).sqrt() - vb.clamp_min(0).sqrt())], 2)
    cell = torch.cat([pad(tail), diff * 5, bins, stat], 2)
    sensor = torch.cat([pad(own / level[:, None]), torch.nn.functional.pad(fin.to(D), (OWN - c, 0)), torch.full_like(level, c / OWN)[:, None],
                        torch.full_like(level, day / 288)[:, None]], 1)
    return torch.nan_to_num(cell, nan=0., posinf=0., neginf=0.).clamp(-10, 10).float(), sensor.clamp(-10, 10).float(), lw.float()


class Net(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, drop=.1):
        super().__init__()
        self.cell, self.sensor = nn.Linear(2 * OWN + BINS + 8, d), nn.Linear(2 * OWN + 2, d)
        self.body = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, 'gelu', batch_first=True, norm_first=True) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 2)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, cell, sensor, lw, ok):
        z = torch.cat([self.sensor(sensor)[:, None], self.cell(cell)], 1)
        mask = torch.cat([torch.zeros_like(ok[:, :1]), ~ok], 1)
        bias = torch.zeros(mask.shape, device=z.device, dtype=z.dtype).masked_fill(mask, -1e4)
        for layer in self.body:
            z = layer(z, src_key_padding_mask=bias)
        out = self.head(self.norm(z[:, 1:]))
        logit = (lw + out[..., 0]).masked_fill(~ok, -1e4)
        return logit.softmax(1) * ok, torch.exp(.5 * torch.tanh(out[..., 1]))


def padded(a, k, value=0):
    return torch.nn.functional.pad(a, (0, k - a.shape[1]), value=value) if a.dim() == 2 else torch.nn.functional.pad(a, (0, 0, 0, k - a.shape[1]), value=value)


def bank(city, count, seed, sensors=24):
    """Training cases of a source city, from the first 70 % of its record."""
    rng = np.random.default_rng(seed)
    out, got = [], 0
    while got < count:
        h = (16, 64)[int(rng.integers(2))]
        e = int(rng.integers(CONTEXT, city.start['val'] - STEPS))
        new = np.zeros(city.N, bool)
        new[rng.choice(city.N, round(.2 * city.N), replace=False)] = True
        pick = rng.permutation(np.flatnonzero(new))[:sensors]
        q = case(city, e, pick, np.flatnonzero(~new), h, grid=True)
        truth = city.x[e - CONTEXT:e - q['c']][:, pick].T
        cell, sensor, lw = features(q, city.day)
        r = torch.as_tensor(rng.integers(0, truth.shape[1], (len(pick), ROWS)), device=truth.device)
        y = truth.gather(1, r)
        record = (q['week'][:-q['c']].T[q['cand']] * q['scale'][:, :, None]).gather(2, r[:, None].expand(-1, q['cand'].shape[1], -1))
        fin = torch.isfinite(y)
        level = (zero(y).abs().sum(1) / fin.sum(1).clamp_min(1))
        keep = q['live'] & (fin.sum(1) >= ROWS // 2) & (level > 0)
        if not keep.any():
            got += 1
            continue
        err = []
        for g in range(len(GRID)):
            p = borrowed(q, q['grid'][:, g])
            f = torch.isfinite(truth) & torch.isfinite(p)
            err.append((zero(p - truth).abs() * f).sum(1) / (zero(truth) * f).sum(1).clamp_min(1e-9))
        lv = level.clamp_min(1e-9)
        K = CAND
        out.append([v[keep].cpu() for v in (padded(cell, K).half(), sensor, padded(lw, K), padded(q['ok'], K, False), padded((zero(record) / lv[:, None, None]), K).half(),
                                             padded(torch.isfinite(record), K, False), (zero(y) / lv[:, None]).float(), fin, torch.stack(err, 1).float(),
                                             torch.full((len(pick),), h, device=truth.device))])
        got += int(keep.sum())
    return [torch.cat(v)[:count] for v in zip(*out)]


def train(banks, seed, steps, device, batch=128, lr=5e-4, log=None, **net):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(**net).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    began, seen = time.time(), []
    for step in range(1, steps + 1):
        each = [torch.from_numpy(rng.integers(0, len(b[0]), batch // len(banks) + 1)) for b in banks]
        cell, sensor, lw, ok, record, has, y, fin = (torch.cat([b[k][i] for b, i in zip(banks, each)]).to(device) for k in range(8))
        w, s = model(cell.float(), sensor, lw, ok)
        mass = torch.einsum('uk,ukr->ur', w, has.float())
        p = torch.einsum('uk,ukr->ur', w * s, record.float()) / mass.clamp_min(1e-3)
        f = (fin & (mass > 1e-3)).float()
        loss = (((p - y).abs() * f).sum(1) / f.sum(1).clamp_min(1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); sched.step()
        seen.append(loss.detach())
        if log and step % log == 0:
            print('  step %d loss %.4f %.0f s' % (step, torch.stack(seen[-log:]).mean().item(), time.time() - began), flush=True)
    return model.eval()


def tuned(banks, h):
    """The setting of `fit_tuned` at the history h: the lowest mean over the source cities of the error relative to `fit`."""
    base = GRID.index((100, 0.))
    score = torch.stack([(lambda e: e.mean(0) / e[:, base].mean())(b[8][(b[9] == h) & torch.isfinite(b[8]).all(1)]) for b in banks]).mean(0)
    return int(score.argmin()), score


@torch.no_grad()
def contexts(city, e, h, models, g, reported=False):
    """name -> [new sensors, CONTEXT]: the arms at one forecast time."""
    q = case(city, e, city.new, city.old, h, grid=g)
    out = {}

    def put(name, w, scale=None):
        row = borrowed(q, w, scale)
        row[~q['live']] = float('nan')
        out[name] = torch.cat([row, q['own']], 1)

    put('fit', q['w'])
    if GRID[g] != GRID[BASE]:
        put('fit_tuned', q['grid'][:, 0])
    cell, sensor, lw = features(q, city.day)
    for s, model in enumerate(models):
        w, f = model(cell, sensor, lw, q['ok'])
        w, scale = w.to(D), q['scale'] * f.to(D)
        put('learned_s%d' % s, w, scale)
        if reported and s == 0:
            put('weights_s0', w)
            put('scales_s0', q['w'], scale)
    if reported:
        own = q['own'].T
        blind = torch.isfinite(own).sum(0) < 3
        out['short'] = torch.cat([torch.full_like(out['fit'][:, :-q['c']], float('nan')), q['own']], 1)
        out['cgridge'] = fc.rebuilt(city, own, q['week'], q['error'], blind, 'cgridge')[:, 0]
        out['raefcode'] = fc.retrieved(city, own, blind, released=True)[:, 0]
    return out, q


def rowerror(a, b, fit, c):
    a, b = a[:, :-c], b[:, :-c]
    f = torch.isfinite(a) & torch.isfinite(b) & torch.isfinite(fit[:, :-c])
    return float((zero(a - b).abs() * f).sum()), float((zero(b) * f).sum())


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + '\n')


def cmd_check(opt, device):
    torch.manual_seed(0)
    nets = [Net().to(device).eval()]
    nn.init.normal_(nets[0].head.weight, std=.1)
    for name in TARGETS:
        city = City(name, device, graph=True)
        clean = city.x.clone()
        for portion in ('val', 'test'):
            for i in (0, 700, city.windows[portion] - 1):
                e = city.end(portion, i)
                for h in (16, 64):
                    a, _ = contexts(city, e, h, nets, 0, reported=h == 64)
                    city.x[e:] = 1e6
                    city.x[:e - h - 35, city.new] = -1e6
                    b, _ = contexts(city, e, h, nets, 0, reported=h == 64)
                    city.x.copy_(clean)
                    for k in a:
                        assert torch.equal(torch.isnan(a[k]), torch.isnan(b[k])) and torch.allclose(zero(a[k]), zero(b[k]), rtol=1e-9, atol=1e-9), (name, portion, i, h, k)
        print('check', name, 'rows', city.n, 'new', len(city.new), 'test windows', len(range(0, city.windows['test'], STRIDE)), 'arms', len(a), 'pass', flush=True)


def cmd_bank(opt, device):
    for name in CITIES:
        path = bank_path(name)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        began = time.time()
        b = bank(City(name, device), CASES, 2, SENSORS)
        torch.save(b, path.with_suffix('.part'))
        path.with_suffix('.part').rename(path)
        put_json(ROOT / 'bank' / (name + '.json'), dict(cases=len(b[0]), seconds=time.time() - began))
        print('bank', name, len(b[0]), '%.0f s' % (time.time() - began), flush=True)


def cmd_fit(opt, device):
    todo = [(t, s) for t in TARGETS for s in SEEDS if not (ROOT / 'fit' / ('%s_s%d.json' % (t, s))).exists()]
    if not todo:
        return
    banks = {n: torch.load(bank_path(n)) for n in CITIES}
    for name, seed in todo:
        sources = [banks[n] for n in CITIES if n != name]
        choice = {h: tuned(sources, h) for h in (16, 64)}
        began = time.time()
        model = train(sources, seed, FIT_STEPS, device, log=2000)
        seconds = time.time() - began
        (ROOT / 'fit').mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ROOT / 'fit' / ('%s_s%d.pt' % (name, seed)))
        put_json(ROOT / 'fit' / ('%s_s%d.json' % (name, seed)), dict(sources=[n for n in CITIES if n != name], seconds=seconds, weights=sum(p.numel() for p in model.parameters()),
                 tuned={h: c[0] for h, c in choice.items()}, tuned_scores={h: c[1].tolist() for h, c in choice.items()}))
        print('fit', name, seed, '%.0f s' % seconds, {h: GRID[c[0]] for h, c in choice.items()}, flush=True)


@torch.no_grad()
def cmd_run(opt, device):
    pipe = fc.pipeline('chronos2', opt.device)
    for name in TARGETS:
        info = json.loads((ROOT / 'fit' / (name + '_s0.json')).read_text())
        models = []
        for s in SEEDS:
            m = Net().to(device).eval()
            m.load_state_dict(torch.load(ROOT / 'fit' / ('%s_s%d.pt' % (name, s)), map_location=device))
            models.append(m)
        city = City(name, device, graph=True)
        index = np.arange(0, city.windows['test'], STRIDE)[:opt.limit or None]
        for h in (64, 16):
            path = (Path(os.environ['SCRATCH']) / 'learnedborrow_limit' if opt.limit else ROOT / 'forecasts') / ('%s_h%d.npz' % (name, h))
            if path.exists():
                continue
            began, wait, names, done, rows, nodonor, queue = time.time(), 0., None, [], [], [], []

            def flush():
                x = torch.cat(queue)[:, None]
                done.append(fc.predict(pipe, x, SERIES).numpy())
                queue.clear()

            for n, i in enumerate(index):
                e = city.end('test', int(i))
                ctx, q = contexts(city, e, h, models, info['tuned'][str(h)], reported=h == 64)
                if h == 64:
                    ctx['week'] = city.x[e - CONTEXT:e][:, city.new].T
                names = names or list(ctx)
                week = city.x[e - CONTEXT:e][:, city.new].T
                rows.append([rowerror(ctx[k], week, ctx['fit'], q['c']) for k in names])
                nodonor.append(not bool(q['ok'].any()))
                queue.append(torch.cat([ctx[k] for k in names]))
                if sum(len(v) for v in queue) >= 8 * SERIES or n == len(index) - 1:
                    t = time.time()
                    flush()
                    wait += time.time() - t
            p = np.concatenate(done).reshape(len(index), len(names), len(city.new), STEPS).astype(np.float32)
            truth = np.stack([city.x[city.end('test', int(i)):city.end('test', int(i)) + STEPS][:, city.new].T.cpu().numpy() for i in index]).astype(np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path.with_suffix('.part.npz'), forecast=p, truth=truth, index=index, names=names, rows=np.array(rows), nodonor=np.array(nodonor),
                                seconds=time.time() - began, model_seconds=wait, day=city.day)
            path.with_suffix('.part.npz').rename(path)
            print('run', name, 'h', h, p.shape, 'not finite', int((~np.isfinite(p)).sum()), 'no donor', int(sum(nodonor)), '%.0f s, model %.0f s' % (time.time() - began, wait), flush=True)


def t95(v):
    z = 1.6448536
    return z + (z ** 3 + z) / (4 * v) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * v ** 2) + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * v ** 3)


def cmd_table(opt, device):
    E, R, notes, days = {}, {}, {}, {}
    for name in TARGETS:
        for h in (64, 16):
            z = np.load(ROOT / 'forecasts' / ('%s_h%d.npz' % (name, h)))
            names, y = [str(k) for k in z['names']], z['truth'].astype(np.float64)
            p = z['forecast'].astype(np.float64)
            ok = np.isfinite(y) & np.isfinite(p).all(1)
            notes[name, h] = dict(windows=len(y), sensors=y.shape[1], nodonor=int(z['nodonor'].sum()), lost=int((np.isfinite(y) & ~ok).sum()), seconds=float(z['seconds']))
            day = z['index'] // int(z['day'])
            days[name] = np.minimum(day, day.max() - (np.sum(day == day.max()) < np.sum(day == 0) / 2))
            for k, arm in enumerate(names):
                a = np.where(ok, np.abs(p[:, k] - np.where(ok, y, 0)), 0).sum((1, 2))
                E[name, h, arm] = np.stack([a, ok.sum((1, 2))])
                R[name, h, arm] = z['rows'][:, k, 0].sum() / max(z['rows'][:, k, 1].sum(), 1e-9)
            for T in (E, R):
                T[name, h, 'learned'] = sum(T[name, h, 'learned_s%d' % s] for s in SEEDS) / len(SEEDS)
                T.setdefault((name, h, 'fit_tuned'), T[name, h, 'fit'])

    def mae(name, h, arm, at=slice(None)):
        s = E[name, h, arm]
        return s[0][at].sum() / s[1][at].sum()

    def versus(name, h, arm, other, hb=None):
        hb = hb or h
        d = []
        for v in np.unique(days[name]):
            at = days[name] == v
            d.append((mae(name, hb, other, at) - mae(name, h, arm, at)) / mae(name, 64, 'week', at))
        m = float(np.mean(d))
        return dict(change=mae(name, h, arm) / mae(name, hb, other) - 1, mean=m, lower=m - t95(len(d) - 1) * float(np.std(d, ddof=1)) / len(d) ** .5, days=len(d))

    L = {n: dict(M=versus(n, 64, 'learned', 'fit'), C=versus(n, 64, 'learned', 'fit_tuned'), M16=versus(n, 16, 'learned', 'fit'), D=versus(n, 16, 'learned', 'fit', 64)) for n in TARGETS}
    passed = dict(M=lambda r: r['change'] < -.01 and r['lower'] > 0, C=lambda r: r['lower'] > 0, M16=lambda r: r['change'] < -.01 and r['lower'] > 0, D=lambda r: r['change'] <= 0)
    text = dict(M='`learned` below `fit` by more than 1 %, 64 windows', C='`learned` below `fit_tuned`, 64 windows', M16='`learned` below `fit` by more than 1 %, 16 windows',
                D='`learned` at 16 windows at or below `fit` at 64 windows')
    out = ['# learnedborrow: donor weights for a new sensor, learned on other cities', '',
           'Chronos-2 with one week of context, test portion, one window of %d, 12 steps, the new sensors (20 %% of each city, simulated arrival).' % STRIDE,
           '`learned` is the mean error of %d seeds (the standard deviation, ddof = 1, over the seeds).' % len(SEEDS), '', '## The MAE as a ratio to `week`, the real record of the new sensor', '',
           '| Arm | ' + ' | '.join(TARGETS) + ' |', '|---|' + '---|' * len(TARGETS)]
    order = ['fit', 'fit_tuned', 'learned', 'weights_s0', 'scales_s0', 'cgridge', 'raefcode', 'short']
    for h in (64, 16):
        for arm in order:
            if (TARGETS[0], h, arm) in E:
                cell = []
                for n in TARGETS:
                    b = mae(n, 64, 'week')
                    sd = float(np.std([mae(n, h, 'learned_s%d' % s) / b for s in SEEDS], ddof=1)) if arm == 'learned' else None
                    cell.append('%.4f' % (mae(n, h, arm) / b) + (' (%.4f)' % sd if sd is not None else ''))
                out.append('| %d windows, `%s` | ' % (h, arm) + ' | '.join(cell) + ' |')
    out += ['| MAE of `week` | ' + ' | '.join('%.4f' % mae(n, 64, 'week') for n in TARGETS) + ' |', '', '## The error of the borrowed rows over the mean of the real record', '',
            '| Arm | ' + ' | '.join(TARGETS) + ' |', '|---|' + '---|' * len(TARGETS)]
    for h in (64, 16):
        for arm in order:
            if arm != 'short' and (TARGETS[0], h, arm) in R:
                out.append('| %d windows, `%s` | ' % (h, arm) + ' | '.join('%.4f' % R[n, h, arm] for n in TARGETS) + ' |')
    out += ['', '## Lines', '', 'Each cell: the change of the MAE; the mean difference over the days in units of `week` (lower end of the one-sided 95 % interval). A line needs 3 of 4 cities.', '',
            '| Line | ' + ' | '.join(TARGETS) + ' | Result |', '|---|' + '---|' * (len(TARGETS) + 1)]
    for line in ('M', 'C', 'M16', 'D'):
        good = [bool(passed[line](L[n][line])) for n in TARGETS]
        out.append('| %s: %s | ' % (line, text[line]) + ' | '.join('%+.2f %%; %.4f (%.4f)%s' % (100 * L[n][line]['change'], L[n][line]['mean'], L[n][line]['lower'], ' pass' if g else '') for n, g in zip(TARGETS, good))
                   + ' | %s, %d of 4 |' % ('**pass**' if sum(good) >= 3 else 'fail', sum(good)))
    out += ['', '## Counts', '', '| City | Windows | New sensors | Days | Windows with no donor | Targets lost to a forecast that is not finite | Seconds |', '|---|---|---|---|---|---|---|']
    for n in TARGETS:
        a, b = notes[n, 64], notes[n, 16]
        out.append('| %s | %d | %d | %d | %d | %d | %.0f |' % (n, a['windows'], a['sensors'], L[n]['M']['days'], a['nodonor'], a['lost'] + b['lost'], a['seconds'] + b['seconds']))
    COMPARE.mkdir(parents=True, exist_ok=True)
    (COMPARE / 'LEARNED_BORROW.md').write_text('\n'.join(out) + '\n')
    put_json(COMPARE / 'LEARNED_BORROW.json', L)
    print('\n'.join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('mode', choices=('check', 'bank', 'fit', 'run', 'table'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0, help='run: a bounded check on the first windows, into the scratch folder')
    opt = ap.parse_args()
    dict(check=cmd_check, bank=cmd_bank, fit=cmd_fit, run=cmd_run, table=cmd_table)[opt.mode](opt, torch.device('cpu' if opt.mode == 'table' else opt.device))


if __name__ == '__main__':
    main()
