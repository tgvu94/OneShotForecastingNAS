"""A learned writer of the borrowed context of fmcontext, trained on the established sensors of the same network, for the frozen
Chronos-2 at a new sensor (Survey/experiments/ctxwriter-plan.md, Section 10).  Runs in the venv of Chronos-2 (pilot/ctxwriter.sbatch).

  python -m pilot.ctxwriter check --period pems06:2020    checks 1, 2 and 5 of the plan: the context of `fit` equals pilot/fmcontext.py,
                                                          the forward pass with gradients equals predict_quantiles, no arm reads a later row
  python -m pilot.ctxwriter train --period pems06:2020    wrec (the borrowed-row loss), then wfc from it (the forecast loss through Chronos-2)
  python -m pilot.ctxwriter run --period pems06:2020      fit, wrec and wfc at h 16 and 64 on the validation portion, one window of 8
  python -m pilot.ctxwriter table                         the gate of Section 10 and check 3; no GPU

Writes results/ctxwriter/<district>_<year>/ (writers.pt, train.json, val_s8/<cell>.npy and .json) and results/ctxwriter/compare/wfc_gate.md.
"""
import argparse
import json
import os
import statistics
import time
import types

import numpy as np
import torch
from torch import nn

from pilot import fmcontext as fc

ROOT = fc.REPO / 'results' / 'ctxwriter'
CONTEXT, STEPS, CAND, DONORS, LOCAL = fc.CONTEXT, fc.STEPS, fc.CANDIDATES, fc.DONORS, fc.LOCAL
PERIODS, HISTORIES, ARMS = ('pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'), (16, 64, 256), ('fit', 'wrec', 'wfc')
GATE, STRIDE = .015, 8
FULL = dict(every=16, keep=200, held=1024, batch=64, rec_steps=3000, rec_rate=1e-3, fc_steps=1500, fc_rate=3e-4, check=250, budget=45 * 60, windows=0)
QUICK = dict(every=512, keep=12, held=16, batch=4, rec_steps=4, rec_rate=1e-3, fc_steps=4, fc_rate=3e-4, check=2, budget=600, windows=2)
D = torch.float64


def zero(a):
    return torch.nan_to_num(a, nan=0.)


class Network(fc.Period):
    def __init__(self, name, device):
        super().__init__(name, device)
        folder = fc.REPO / 'results' / 'evost' / self.district / 'data' / 'bundles' / 'static'
        s = np.load(folder / ('%s_%d.npz' % (self.district.upper(), self.year)))
        xy = np.stack([s['lon'] * np.cos(np.deg2rad(np.nanmean(s['lat']))), s['lat']], 1)
        old = xy[self.K]
        at = np.where(np.isfinite(xy).all(1, keepdims=True), xy, np.nanmean(old, 0))
        far = np.nan_to_num(((at[:, None] - old[None]) ** 2).sum(2), nan=np.inf)
        far[self.K, np.arange(len(self.K))] = np.inf
        order = np.argsort(far, 1, kind='stable')[:, :LOCAL]
        rank = np.full(far.shape, LOCAL, np.float32)
        np.put_along_axis(rank, order, np.arange(LOCAL, dtype=np.float32)[None].repeat(len(far), 0), 1)
        self.rank = torch.as_tensor(rank / LOCAL, device=device)
        self.slot = torch.full((self.series.shape[1],), -1, dtype=torch.long, device=device)
        self.slot[torch.as_tensor(self.K, device=device)] = torch.arange(len(self.K), device=device)
        self.Kt, self.Ut = torch.as_tensor(self.K, device=device), torch.as_tensor(self.U, device=device)


def prepare(P, e, c, targets, leave_out):
    """The candidates, scales and weights of `fit` and the inputs of the writer, for the sensors `targets` at the end e."""
    t = torch.as_tensor(targets, device=P.device)
    own = P.series[e - c:e][:, t]
    week = P.series[e - CONTEXT:e][:, P.Kt]
    usable = torch.isfinite(week).double().mean(0) >= .9
    scale, error = fc.scaled_error(own, week[-c:], usable)
    if leave_out:
        error[torch.arange(len(t), device=P.device), P.slot[t]] = float('inf')
    value, cand = error.topk(min(CAND, error.shape[1]), dim=1, largest=False)
    cand_fit, w = fc.combination(own, week[-c:], scale, error)
    assert torch.equal(cand, cand_fit)
    ok = torch.isfinite(value)
    sc = scale.gather(1, cand)
    o = own.T
    var = torch.nanmean((o - torch.nanmean(o, 1, keepdim=True)) ** 2, 1).nan_to_num(1.).clamp_min(1e-9)
    x = week[-c:].T[cand]
    joint = (torch.isfinite(x) & torch.isfinite(o)[:, None]).double()
    n = joint.sum(2).clamp_min(1)
    xo, oo = zero(x) * joint, zero(o)[:, None] * joint
    mx, mo = xo.sum(2) / n, oo.sum(2) / n
    cov = (xo * oo).sum(2) / n - mx * mo
    sx = ((xo * xo).sum(2) / n - mx * mx).clamp_min(1e-12).sqrt()
    so = ((oo * oo).sum(2) / n - mo * mo).clamp_min(1e-12).sqrt()
    fin = torch.isfinite(week).double().mean(0)
    feats = torch.stack([
        torch.log(w + 1e-4),
        torch.log1p(value.clamp(max=1e12) / var[:, None]),
        torch.arange(CAND, dtype=D, device=P.device).expand(len(t), CAND) / CAND,
        torch.log(sc.clamp_min(1e-6)),
        cov / (sx * so),
        P.rank[t].gather(1, cand).double(),
        fin[cand],
        torch.full(cand.shape, np.log(c) / np.log(291.), dtype=D, device=P.device)], -1)
    feats = torch.nan_to_num(feats.masked_fill(~ok[:, :, None], 0.), nan=0., posinf=0., neginf=0.).float()
    blind = torch.isfinite(own).sum(0) < 3
    return dict(cand=cand, sc=sc, w=w, feats=feats, ok=ok, blind=blind)


def borrowed(P, e, c, cand, scale, weights, target):
    """The context [b, CONTEXT]: the weighted scaled donors before the last c rows, the record of `target` in them; NaN where no
    donor with a weight has a value.  e, c, target are [b]."""
    rows = e[:, None] - CONTEXT + torch.arange(CONTEXT, device=P.device)[None]
    rec = P.series[rows[:, :, None], P.Kt[cand][:, None, :]] * scale[:, None, :]
    w = weights.to(D)
    den = (torch.isfinite(rec).to(D) * w[:, None, :]).sum(2)
    has = den > 0
    # the inner where keeps 0/0 out of the backward pass
    filled = torch.where(has, (zero(rec) * w[:, None, :]).sum(2) / torch.where(has, den, torch.ones_like(den)), torch.full_like(den, float('nan')))
    part = torch.arange(CONTEXT, device=P.device)[None] < (CONTEXT - c)[:, None]
    return torch.where(part, filled, P.series[rows, target[:, None]]), part


class Writer(nn.Module):
    def __init__(self, inputs=8, width=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.att = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.a = nn.Parameter(torch.ones(()))

    def forward(self, feats, ok):
        x = self.inp(feats)
        a, _ = self.att(x, x, x, key_padding_mask=~ok)
        x = self.norm(x + a)
        logit = self.a * feats[..., 0] + self.out(x)[..., 0]                    # starts at log(fit + 1e-4): near fit
        w = torch.softmax(logit.masked_fill(~ok, -1e9), 1)
        return w.masked_fill(~ok.any(1, keepdim=True), 0.)


def safe_norm(self, x, loc_scale=None):
    """chronos_bolt.InstanceNorm.forward with the same values; a missing row gives no NaN gradient."""
    orig = x.dtype
    x = x.to(torch.float32)
    seen = ~torch.isnan(x)
    x0 = torch.where(seen, x, torch.zeros_like(x))
    if loc_scale is None:
        n = seen.sum(-1, keepdim=True)
        some = n > 0
        loc = torch.where(some, x0.sum(-1, keepdim=True) / n.clamp_min(1), torch.zeros_like(x0[..., :1]))
        var = torch.where(seen, x0 - loc, torch.zeros_like(x0)).square().sum(-1, keepdim=True) / n.clamp_min(1)
        spread = some & (var > 0)
        scale = torch.where(spread, torch.where(spread, var, torch.ones_like(var)).sqrt(),
                            torch.where(some, torch.full_like(var, self.eps), torch.ones_like(var)))
    else:
        loc, scale = loc_scale
    y = (x0 - loc) / scale
    if self.use_arcsinh:
        y = torch.arcsinh(y)
    return torch.where(seen, y, torch.full_like(y, float('nan'))).to(orig), (loc, scale)


class Forecaster:
    def __init__(self, device):
        self.pipe = fc.pipeline('chronos2', device)
        self.model = self.pipe.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.median = [round(float(q), 6) for q in self.model.chronos_config.quantiles].index(.5)
        self.patch = self.model.chronos_config.output_patch_size
        self.model.instance_norm.forward = types.MethodType(safe_norm, self.model.instance_norm)

    def __call__(self, context):
        """The median at steps 1 to 12, with gradients, as Chronos2Pipeline._predict_step: [b, CONTEXT] -> [b, 12]."""
        b = len(context)
        out = self.model(context=context.float(), group_ids=torch.arange(b, device=context.device),
                         future_covariates=torch.full((b, self.patch), float('nan'), device=context.device), num_output_patches=1)
        return out.quantile_preds[:, self.median, :STEPS]


def arm_weights(P, q, arm, writer):
    w = q['w'] if arm == 'fit' else writer(q['feats'], q['ok']).to(D)
    cand, sc, w = q['cand'].clone(), q['sc'].clone(), w.clone()
    blind = q['blind']
    if blind.any():
        cand[blind, :DONORS], sc[blind] = P.by_distance[blind][:, :DONORS], 1.
        w[blind] = 0.
        w[blind, :DONORS] = 1.
    return cand, sc, w


def contexts(P, portion, i, h, writers):
    """name -> [new sensors, CONTEXT] at one window, and the borrowed-row sums of each arm."""
    e, c = P.end(portion, i), h + 35
    q = prepare(P, e, c, P.U, False)
    u = len(P.U)
    out, rows = {}, {}
    real = P.series[e - CONTEXT:e][:, P.Ut].T
    for arm in ARMS:
        if arm != 'fit' and arm not in writers:
            continue
        cand, sc, w = arm_weights(P, q, arm, writers.get(arm))
        ctx, part = borrowed(P, torch.full((u,), e, device=P.device), torch.full((u,), c, device=P.device), cand, sc, w, P.Ut)
        out[arm] = ctx
        good = part & torch.isfinite(ctx) & torch.isfinite(real)
        rows[arm] = (float(torch.where(good, (ctx - real).abs(), 0.).sum()), float(torch.where(good, real.abs(), 0.).sum()))
    return out, rows


def samples(P, cfg, rng):
    held = set(rng.choice(P.K, round(.2 * len(P.K)), replace=False).tolist())
    store = {k: [] for k in ('cand', 'sc', 'w', 'feats', 'ok', 'e', 'c', 'target', 'held')}
    for i in range(0, P.windows['val'], cfg['every']):
        e = P.end('val', i)
        assert e + STEPS <= P.start['test'], 'a training target after the validation portion'
        for h in HISTORIES:
            c = h + 35
            q = prepare(P, e, c, P.K, True)
            take = np.flatnonzero((q['ok'].any(1) & ~q['blind']).cpu().numpy())
            take = torch.as_tensor(rng.choice(take, min(cfg['keep'], len(take)), replace=False), device=P.device)
            for k in ('cand', 'sc', 'w', 'feats', 'ok'):
                store[k].append(q[k][take])
            store['e'].append(torch.full((len(take),), e, device=P.device))
            store['c'].append(torch.full((len(take),), c, device=P.device))
            store['target'].append(P.Kt[take])
            store['held'].append(torch.as_tensor([int(P.K[t]) in held for t in take.tolist()], device=P.device))
    S = {k: torch.cat(v) for k, v in store.items()}
    assert bool(torch.isin(S['target'], P.Ut).logical_not().all()) and bool((P.slot[P.Kt[S['cand']]] >= 0).all()), 'a new sensor in the training'
    return S


def run_writer(P, S, idx, writer, use_fit=False):
    w = S['w'][idx] if use_fit else writer(S['feats'][idx], S['ok'][idx]).to(D)
    return borrowed(P, S['e'][idx], S['c'][idx], S['cand'][idx], S['sc'][idx], w, S['target'][idx])


def row_loss(P, S, idx, writer, use_fit=False):
    ctx, part = run_writer(P, S, idx, writer, use_fit)
    rows = S['e'][idx][:, None] - CONTEXT + torch.arange(CONTEXT, device=P.device)[None]
    real = P.series[rows, S['target'][idx][:, None]]
    good = part & torch.isfinite(ctx) & torch.isfinite(real)
    return torch.where(good, (ctx - real).abs(), 0.).sum(), torch.where(good, real.abs(), 0.).sum()


def forecast_loss(P, S, idx, writer, model, use_fit=False):
    ctx, _ = run_writer(P, S, idx, writer, use_fit)
    pred = model(ctx).to(D)
    y = P.series[S['e'][idx][:, None] + torch.arange(STEPS, device=P.device)[None], S['target'][idx][:, None]]
    good = torch.isfinite(y) & torch.isfinite(pred)
    return torch.where(good, (pred - zero(y)).abs(), 0.).sum(), torch.where(good, y.abs(), 0.).sum()


def held_error(loss, hold, chunk, *args):
    tot = np.zeros(2)
    with torch.no_grad():
        for j in range(0, len(hold), chunk):
            tot += [float(v) for v in loss(hold[j:j + chunk], *args)]
    return tot[0] / tot[1]


def cmd_train(opt, cfg, device):
    P = Network(opt.period, device)
    folder = ROOT / P.folder
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    S = samples(P, cfg, rng)
    train = np.flatnonzero(~S['held'].cpu().numpy())
    hold = torch.as_tensor(rng.choice(np.flatnonzero(S['held'].cpu().numpy()), min(cfg['held'], int(S['held'].sum())), replace=False), device=device)
    info = dict(period=opt.period, samples=len(train), held_out=int(S['held'].sum()), prepare_seconds=time.time() - began, job=os.environ.get('SLURM_JOB_ID'), setting=cfg)
    print(json.dumps(info), flush=True)

    rows = lambda idx, writer, use_fit=False: row_loss(P, S, idx, writer, use_fit)
    writer = Writer().to(device)
    opt_ = torch.optim.Adam(writer.parameters(), lr=cfg['rec_rate'])
    info['rows_fit'] = held_error(rows, hold, 128, None, True)
    best, state, log = held_error(rows, hold, 128, writer), {k: v.clone() for k, v in writer.state_dict().items()}, []
    log.append((0, best))
    t0 = time.time()
    for step in range(1, cfg['rec_steps'] + 1):
        a, b = rows(torch.as_tensor(rng.choice(train, cfg['batch'], replace=False), device=device), writer)
        opt_.zero_grad()
        (a / b).backward()
        opt_.step()
        if step % cfg['check'] == 0 or step == cfg['rec_steps']:
            err = held_error(rows, hold, 128, writer)
            log.append((step, err))
            if err < best:
                best, state = err, {k: v.clone() for k, v in writer.state_dict().items()}
            print('wrec step %d held %.4f (fit %.4f) %.0f s' % (step, err, info['rows_fit'], time.time() - began), flush=True)
    writer.load_state_dict(state)
    info['wrec'] = dict(rows=best, log=log, seconds=time.time() - t0)
    saved = dict(wrec={k: v.cpu() for k, v in state.items()})

    model = Forecaster(device)
    chunk = 64
    fcast = lambda idx, w, use_fit=False: forecast_loss(P, S, idx, w, model, use_fit)
    info['forecast_fit'] = held_error(fcast, hold, chunk, None, True)
    best = held_error(fcast, hold, chunk, writer)
    info['wrec']['forecast'] = best
    opt_ = torch.optim.Adam(writer.parameters(), lr=cfg['fc_rate'])
    log, chosen, t0 = [(0, best)], 0, time.time()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, cfg['fc_steps'] + 1):
        a, b = fcast(torch.as_tensor(rng.choice(train, cfg['batch'], replace=False), device=device), writer)
        opt_.zero_grad()
        (a / b).backward()
        assert all(torch.isfinite(p.grad).all() for p in writer.parameters() if p.grad is not None), 'a gradient that is not finite'
        opt_.step()
        last = time.time() - t0 > cfg['budget']
        if step % cfg['check'] == 0 or step == cfg['fc_steps'] or last:
            err = held_error(fcast, hold, chunk, writer)
            log.append((step, err))
            if err < best:
                best, chosen, state = err, step, {k: v.clone() for k, v in writer.state_dict().items()}
            print('wfc step %d held %.4f (fit %.4f, wrec %.4f) %.0f s' % (step, err, info['forecast_fit'], info['wrec']['forecast'], time.time() - began), flush=True)
        if last:
            break
    writer.load_state_dict(state)
    info['wfc'] = dict(forecast=best, chosen_step=chosen, steps_run=step, log=log, seconds=time.time() - t0, rows=held_error(rows, hold, 128, writer),
                       peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == 'cuda' else None)
    saved['wfc'] = {k: v.cpu() for k, v in state.items()}
    info['seconds'] = time.time() - began
    torch.save(saved, folder / 'writers.pt')
    (folder / 'train.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps({k: v for k, v in info.items() if k not in ('wrec', 'wfc')}), flush=True)


def load_writers(folder, device):
    saved = torch.load(folder / 'writers.pt', map_location=device)
    out = {}
    for arm in ('wrec', 'wfc'):
        out[arm] = Writer().to(device).eval()
        out[arm].load_state_dict(saved[arm])
    return out


def cmd_run(opt, cfg, device):
    P = Network(opt.period, device)
    folder = ROOT / P.folder
    writers = load_writers(folder, device)
    out_dir = folder / ('val_s%d' % STRIDE)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = fc.pipeline('chronos2', opt.device)
    index = np.arange(0, P.windows['val'], STRIDE)[:cfg['windows'] or None]
    for h in (64, 16):
        cells = {arm: 'h%d_%s' % (h, arm) for arm in ARMS}
        if all((out_dir / (c + '.npy')).is_file() for c in cells.values()):
            print('skip h%d' % h, flush=True)
            continue
        began = time.time()
        made = {arm: [] for arm in ARMS}
        rows = {arm: np.zeros(2) for arm in ARMS}
        with torch.no_grad():
            for i in index:
                ctx, r = contexts(P, 'val', int(i), h, writers)
                for arm in ARMS:
                    made[arm].append(ctx[arm].float().cpu())
                    rows[arm] += r[arm]
        built = time.time() - began
        for arm, cell in cells.items():
            t0 = time.time()
            items = torch.cat(made[arm])[:, None]
            out = fc.predict(pipe, items, opt.batch).reshape(len(index), len(P.U), STEPS).numpy()
            assert np.isfinite(out).all(), cell
            np.save(out_dir / (cell + '.npy'), out)
            info = dict(period=opt.period, cell=cell, windows=len(index), sensors=len(P.U), borrowed_rows=rows[arm][0] / rows[arm][1], forecast_seconds=time.time() - t0,
                        context_seconds_all_arms=built, job=os.environ.get('SLURM_JOB_ID'))
            (out_dir / (cell + '.json')).write_text(json.dumps(info, indent=1) + '\n')
            print(json.dumps(info), flush=True)


def cmd_check(opt, cfg, device):
    P = Network(opt.period, device)
    torch.manual_seed(0)
    writers = {arm: Writer().to(device).eval() for arm in ('wrec', 'wfc')}
    for w in writers.values():
        nn.init.normal_(w.out.weight, std=.1)
    worst = 0.
    for portion in ('val', 'test'):
        for i in (0, 700, P.windows[portion] - 1):
            e = P.end(portion, i)
            for h in (16, 64):
                with torch.no_grad():
                    mine, _ = contexts(P, portion, i, h, writers)
                    theirs = fc.contexts(P, portion, i, 'h%d_fit' % h, None)[:, 0]
                    assert torch.equal(torch.isnan(mine['fit']), torch.isnan(theirs)), ('check 1', portion, i, h)
                    worst = max(worst, float((zero(mine['fit']) - zero(theirs)).abs().max() / zero(theirs).abs().max()))
                    clean = P.series.clone()
                    P.series[e:] = 1e6
                    later, _ = contexts(P, portion, i, h, writers)
                    P.series.copy_(clean)
                    P.series[:e - h - 35, P.Ut] = -1e6
                    early, _ = contexts(P, portion, i, h, writers)
                    P.series.copy_(clean)
                for arm in mine:
                    for other in (later, early):
                        # a repeat differs by about 1e-13: the order of a parallel sum
                        assert torch.equal(torch.isnan(mine[arm]), torch.isnan(other[arm])) and torch.allclose(zero(mine[arm]), zero(other[arm]), rtol=1e-9, atol=1e-9), ('check 5', arm, portion, i, h)
    assert worst < 1e-8, worst
    print('check 1 pass: the context of fit equals pilot/fmcontext.py, largest relative difference %.2e' % worst, flush=True)
    print('check 5 pass: no arm reads a row after the forecast time, or a row of a new sensor before its arrival', flush=True)
    plain = fc.pipeline('chronos2', opt.device)
    model = Forecaster(device)
    windows = np.linspace(0, P.windows['val'] - 1, 16 if not cfg['windows'] else cfg['windows']).astype(int)
    a, b = [], []
    for i in windows:
        with torch.no_grad():
            ctx, _ = contexts(P, 'val', int(i), 64, {})
        part = ctx['fit'][:opt.sensors or None]
        with torch.enable_grad():
            grad = model(part)
        a.append(grad.detach().cpu().double())
        b.append(fc.predict(plain, part[:, None], opt.batch).double())
    a, b = torch.cat(a), torch.cat(b)
    gap = float((a - b).abs().mean() / b.abs().mean())
    assert gap < 1e-4, gap
    print('check 2 pass: the forward pass with gradients equals predict_quantiles, relative difference of the MAE %.2e on %d series' % (gap, len(a)), flush=True)
    probe = Writer().to(device)
    S = samples(P, dict(QUICK, every=max(1, P.windows['val'] // 2)), np.random.default_rng(0))
    idx = torch.arange(min(8, len(S['e'])), device=device)
    num, den = forecast_loss(P, S, idx, probe, model)
    (num / den).backward()
    assert all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None)
    print('the gradient through Chronos-2 is finite on %d training samples' % len(idx), flush=True)


def cmd_table(opt, cfg, device):
    from pilot import fmcontext_read as fr
    lines = ['# ctxwriter: the gate of the bounded step of `wfc`', '',
             'Validation portion, new sensors, one window of %d. Measure: the MAE over steps 1 to 12 as a ratio to `same` (the seed mean of the '
             'calibrated checkpoint of the target year). Gate: at h = 64, `fit` minus `wfc` is at least %.3f, at 3 of 4 periods.' % (STRIDE, GATE), '',
             '| Period | ' + ' | '.join('`h%d_%s`' % (h, a) for h in (64, 16) for a in ARMS) + ' | stored `h64_fit` | `fit` - `wfc`, h64 (days) | `fit` - `wrec`, h64 | `wrec` - `wfc`, h64 | Gate |',
             '|---|' + '---|' * 11]
    result, passed = {}, 0
    for period in PERIODS:
        d, y = period.split(':')
        folder = ROOT / ('%s_%s' % (d, y)) / ('val_s%d' % STRIDE)
        runs = [np.load(fc.REPO / 'results' / 'evost' / ('%s_%s' % (d, y)) / ('%s_s%d' % (fr.STUDY, s)) / 'forecasts.npz') for s in fr.SEEDS]
        index = runs[0]['index']
        assert int(runs[0]['stride']) == STRIDE
        truth = fr.targets(period, 'val', index)[1]
        same = [fr.mae(fr.sums(z['new'][[str(a) for a in z['arms']].index('same')][0].astype(np.float64), truth)) for z in runs]
        base = statistics.mean(same)
        O = {}
        for f in sorted(folder.glob('h*_*.npy')):
            O[f.stem] = fr.sums(np.load(f).astype(np.float64), truth)
        stored = fc.REPO / 'results' / 'fmcontext' / ('%s_%s' % (d, y)) / ('val_s%d' % STRIDE) / 'h64_fit.npy'
        if stored.is_file():
            O['stored_h64_fit'] = fr.sums(np.load(stored).astype(np.float64), truth)
        ratio = {k: fr.mae(v) / base for k, v in O.items()}
        day = np.minimum(index // fr.DAY, index.max() // fr.DAY - 1)

        def days(theirs, mine):
            out = []
            for v in np.unique(day):
                at = day == v
                level = statistics.mean(fr.mae(fr.sums(z['new'][[str(a) for a in z['arms']].index('same')][0].astype(np.float64), truth), at) for z in runs)
                out.append((fr.mae(O[theirs], at) - fr.mae(O[mine], at)) / level)
            return fr.interval(out)

        r = dict(ratio=ratio, same_mae=base, windows=len(index))
        if all(k in O for k in ('h64_fit', 'h64_wrec', 'h64_wfc')):
            r['fit_wfc'], r['fit_wrec'], r['wrec_wfc'] = days('h64_fit', 'h64_wfc'), days('h64_fit', 'h64_wrec'), days('h64_wrec', 'h64_wfc')
            r['gate_value'] = ratio['h64_fit'] - ratio['h64_wfc']
            r['gate'] = bool(r['gate_value'] >= GATE)
            passed += r['gate']
        if 'stored_h64_fit' in ratio and 'h64_fit' in ratio:
            r['check3'] = abs(ratio['stored_h64_fit'] - ratio['h64_fit'])
        result[period] = r
        cell = lambda k: '%.4f' % ratio[k] if k in ratio else '-'
        iv = lambda k: '%.4f (%.4f)' % (r[k]['mean'], r[k]['lower']) if k in r else '-'
        lines.append('| %s | ' % period + ' | '.join(cell('h%d_%s' % (h, a)) for h in (64, 16) for a in ARMS) + ' | %s | %s | %s | %s | %s |' % (
            cell('stored_h64_fit'), iv('fit_wfc'), iv('fit_wrec'), iv('wrec_wfc'), ('pass' if r['gate'] else 'fail') if 'gate' in r else '-'))
    lines += ['', '**Gate: %s, %d of 4.** A difference cell gives the mean over the days in units of `same` and, in parentheses, the lower end of the one-sided 95 %% interval. '
              'The gate reads the difference of the ratios of the whole portion.' % ('pass' if passed >= 3 else 'fail', passed)]
    (ROOT / 'compare').mkdir(parents=True, exist_ok=True)
    (ROOT / 'compare' / 'wfc_gate.md').write_text('\n'.join(lines) + '\n')
    (ROOT / 'compare' / 'wfc_gate.json').write_text(json.dumps(result, indent=1, default=float) + '\n')
    print('\n'.join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('mode', choices=('check', 'train', 'run', 'table'))
    ap.add_argument('--period', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=1024, help='series per forward pass of predict_quantiles')
    ap.add_argument('--sensors', type=int, default=0, help='check 2 on the first sensors only')
    ap.add_argument('--quick', action='store_true', help='a test of the code on a few samples, windows and steps')
    opt = ap.parse_args()
    if opt.mode != 'table' and opt.period not in PERIODS:
        ap.error('--period is one of ' + ', '.join(PERIODS))
    cfg = QUICK if opt.quick else FULL
    if opt.quick:
        global ROOT
        ROOT = fc.REPO / 'results' / 'ctxwriter_quick'
    dict(check=cmd_check, train=cmd_train, run=cmd_run, table=cmd_table)[opt.mode](opt, cfg, torch.device(opt.device))


if __name__ == '__main__':
    main()
