"""Reads the borrowed context at new sensors (Survey/experiments/fmcontext-plan.md, Sections 3.4 and 4).  No GPU.

  python -m pilot.fmcontext_read table  --portion val            every cell, and the choice of the method M
  python -m pilot.fmcontext_read table  --portion test --single fit --zero local     the lines A, B and C
  python -m pilot.fmcontext_read second --portion test           the lines A2, B2, G2 and G2-16 with TiRex-2-g
  python -m pilot.fmcontext_read outside                         the lines B3, G3 and G3-16 on METR-LA, Chengdu and Shenzhen
  python -m pilot.fmcontext_read mix                             line X: `fit` against the mix of the donor forecasts (`weekold`)
  python -m pilot.fmcontext_read repeat                          K1: the runs against the stored study newsensor_guard
  python -m pilot.fmcontext_read whole --run DIR --bundle B.npz  K2: a run with every window written against its metrics file

Measure: the sum of the absolute error over steps 1 to 12 at the new sensors over the count of valid targets, on the windows
of the stride, as a ratio to the arm `same`.  Writes results/fmcontext/compare/<portion>.md and .json.
"""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from pilot.newsensor_compare import REPO
from pilot.newsensor_zero import T95

T95 = {**T95, 10: 1.812, 11: 1.796, 12: 1.782, 13: 1.771, 14: 1.761, 15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729,
       20: 1.725, 21: 1.721, 22: 1.717, 23: 1.714, 24: 1.711, 25: 1.708}

PERIODS = ('pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025')
SEEDS, STUDY, STEPS, DAY = (59, 60, 61, 62, 63), 'newsensor_fmcontext', 12, 288
RULES = ('mean', 'geo0', 'prof0', 'pinit')
SINGLE, GROUPED, MARGIN = ('near', 'local', 'fit'), ('near_group', 'local_group'), .005
CADENCE, RIDGES, FORGETS, SELECT = 64, (1., 100.), (1., .999, .995, .99), 1024


def targets(period, portion, index, cohort='new'):
    d, y = period.split(':')
    z = np.load(REPO / 'results' / 'evost' / d / 'data' / 'bundles' / 'stae_s59to63' / ('%s_%s.npz' % (d.upper(), y)))
    known = np.asarray(z['known/y%d' % (int(y) - 5)], bool)
    raw = np.nan_to_num(np.asarray(z['raw_' + portion], np.float64)[:, ~known if cohort == 'new' else known], nan=0., posinf=0., neginf=0.)
    v = np.lib.stride_tricks.sliding_window_view(raw, STEPS, axis=0)
    return v[index], v[index + STEPS]


def sums(forecast, y):
    ok = y != 0
    return np.stack([(np.abs(forecast - y) * ok).sum((1, 2)), ok.sum((1, 2))])


def mae(s, rows=slice(None)):
    return s[0][rows].sum() / s[1][rows].sum()


def interval(d):
    if len(d) < 2:
        return dict(mean=d[0], lower=None, each=d)
    mean = statistics.mean(d)
    return dict(mean=mean, lower=mean - T95[len(d) - 1] * statistics.stdev(d) / len(d) ** .5, each=d)


def calibrate(period, stride, cell):
    """The calibrator of the release on the forecasts of a cell, from a zero start, on one window of `stride`; the two settings
    have the lowest error on the first 1,024 windows of the validation portion.  Returns the test forecasts and the settings."""
    from pilot import newsensor_cold
    g = newsensor_cold.g
    d, y = period.split(':')
    data = {}
    for portion in ('val', 'test'):
        f = np.load(REPO / 'results' / 'fmcontext' / ('%s_%s' % (d, y)) / ('%s_s%d' % (portion, stride)) / (cell + '.npy')).astype(np.float64)
        index = np.arange(len(f)) * stride
        data[portion] = targets(period, portion, index) + (f,)
    x, t, b = (torch.as_tensor(np.concatenate([data[p][k] for p in ('val', 'test')]).copy()) for k in range(3))
    valid = (t != 0).all(-1)
    n_val, n, first = len(data['val'][2]), x.shape[1], SELECT // stride
    bundle = np.load(REPO / 'results' / 'evost' / d / 'data' / 'bundles' / 'stae_s59to63' / ('%s_%s.npz' % (d.upper(), y)))
    norm = json.loads(str(bundle['meta_json']))['norm'][str(int(y) - 5)]                       # no statistic of a new sensor before its arrival
    x = (x - norm['mean']) / norm['std']
    old = np.asarray(bundle['raw_train'], np.float64)[:, np.asarray(bundle['known/y%d' % (int(y) - 5)], bool)]
    scale = float(old[np.isfinite(old) & (old != 0)].std())

    def stream(grid, last):
        r = len(grid)
        ridge = torch.tensor([v[0] for v in grid]).repeat_interleave(n)
        forget = torch.tensor([v[1] for v in grid]).repeat_interleave(n)
        m = g.NodeRLS(n * r, STEPS, scale, ridge, forget, 'cpu')
        out, used = torch.empty(last, n * r, STEPS, dtype=torch.float64), 0
        for i in range(last):
            if i % (CADENCE // stride) == 0:
                while used <= i - STEPS // stride:
                    m.update(x[used].repeat(r, 1), b[used].repeat(r, 1), t[used].repeat(r, 1), valid[used].repeat(r))
                    used += 1
            out[i] = m.predict(x[i].repeat(r, 1), b[i].repeat(r, 1))
        return out.reshape(last, r, n, STEPS)

    grid = [(a, f) for a in RIDGES for f in FORGETS]
    trial, mask = stream(grid, first), (t[:first] != 0)
    score = [float(((trial[:, k] - t[:first]).abs() * mask).sum() / mask.sum()) for k in range(len(grid))]
    best = grid[int(np.argmin(score))]
    return stream([best], len(x))[n_val:, 0].numpy(), best


def load(period, portion, stride, model=None):
    d, y = period.split(':')
    folder = REPO / 'results' / 'fmcontext' / ('%s_%s' % (d, y)) / ('%s_s%d' % (portion, stride) + ('_' + model if model else ''))
    ours, runs = {}, []
    index = None
    for s in SEEDS:
        z = np.load(REPO / 'results' / 'evost' / ('%s_%s' % (d, y)) / ('%s_s%d' % (STUDY, s)) / 'forecasts.npz')
        assert int(z['stride']) == stride
        index = z['index']
        truth = targets(period, portion, index)[1]
        p = ('val', 'test').index(portion)
        runs.append({str(a): z['new'][k][p].astype(np.float64) for k, a in enumerate(z['arms'])})
    for f in sorted(folder.glob('*.npy')):
        if f.stem != 'weekold' and not f.stem.endswith('.part'):
            ours[f.stem] = np.load(f).astype(np.float64)
            assert ours[f.stem].shape == truth.shape, f
    return index, truth, ours, runs


def established(period, portion, stride):
    d, y = period.split(':')
    f = REPO / 'results' / 'fmcontext' / ('%s_%s' % (d, y)) / ('%s_s%d' % (portion, stride)) / 'weekold.npy'
    if not f.exists():
        return None
    p, level = ('val', 'test').index(portion), {'same': [], 'konly': []}
    for s in SEEDS:
        z = np.load(REPO / 'results' / 'evost' / ('%s_%s' % (d, y)) / ('%s_s%d' % (STUDY, s)) / 'forecasts.npz')
        assert int(z['stride']) == stride
        truth, names = targets(period, portion, z['index'], 'old')[1], [str(a) for a in z['arms_old']]
        for a in level:
            level[a].append(mae(sums(z['old'][names.index(a)][p].astype(np.float64), truth)))
    ours = np.load(f).astype(np.float64)
    assert ours.shape == truth.shape, f
    ours, same = mae(sums(ours, truth)), level['same']
    return dict(sensors=int(truth.shape[1]), same_mae=statistics.mean(same), weekold=ours / statistics.mean(same), konly=statistics.mean(level['konly']) / statistics.mean(same),
                difference=interval([(k - ours) / v for k, v in zip(level['konly'], same)]))


def fmt(v, digits=3):
    return '-' if v is None else '%.*f' % (digits, v)


def table(opt):
    lines = ['# The borrowed context at new sensors: %s portion' % dict(val='validation', test='test')[opt.portion], '',
             'Measure: the MAE over steps 1 to 12 at the new sensors as a ratio to the calibrated checkpoint of the target year (`same`), on one window of %d. '
             'An arm of EvoST is the ratio of the means over five seeds. An arm of Chronos-2 has no seed.' % opt.stride, '']
    result = dict(portion=opt.portion, stride=opt.stride, periods={})
    for period in opt.periods:
        index, truth, ours, runs = load(period, opt.portion, opt.stride)
        day = np.minimum(index // DAY, index.max() // DAY - 1)
        E = {a: [sums(r[a], truth) for r in runs] for a in runs[0]}
        O = {a: sums(f, truth) for a, f in ours.items()}
        for h, arm in ((64, opt.single), (256, opt.single)) if opt.single else ():
            key = 'h%d_%s' % (h, arm)
            if key in ours and 'c%d_res' % h in runs[0]:
                E['mean of %s and c%d_res' % (key, h)] = [sums((ours[key] + r['c%d_res' % h]) / 2, truth) for r in runs]
        if opt.single and opt.portion == 'test' and opt.calibrated:
            f, best = calibrate(period, opt.calibrated, 'h64_' + opt.single)
            at = np.arange(len(f)) * opt.calibrated
            pick = np.flatnonzero(np.isin(at, index))
            assert len(pick) == len(index)
            O['h64_%s + cal' % opt.single] = sums(f[pick], truth)
            result['periods'].setdefault(period, {})['calibrator'] = dict(ridge=best[0], forget=best[1])
        same = [mae(s) for s in E['same']]
        base = statistics.mean(same)
        ratio = {a: statistics.mean(mae(s) for s in v) / base for a, v in E.items()}
        ratio.update({a: mae(s) / base for a, s in O.items()})
        best = {h: min((a for a in ratio if a.startswith('c%d_' % h) and a.split('_')[1] in RULES), key=ratio.get) for h in (0, 64, 256, 1024)}
        rows = result['periods'].setdefault(period, {})
        rows.update(same_mae=base, ratio=ratio, best=best, windows=len(index), new_sensors=int(truth.shape[1]))

        def seeds(theirs, mine):
            return interval([mae(E[theirs][k]) / same[k] - (mae(E[mine][k]) if mine in E else mae(O[mine])) / same[k] for k in range(len(runs))])

        def days(theirs, mine):
            out = []
            for v in np.unique(day):
                at = day == v
                level = statistics.mean(mae(s, at) for s in E['same'])
                value = lambda a: statistics.mean(mae(s, at) for s in E[a]) if a in E else mae(O[a], at)
                out.append((value(theirs) - value(mine)) / level)
            return interval(out)

        if opt.single:
            M, M0, cal = 'h64_' + opt.single, 'h0_' + opt.zero, 'h64_%s + cal' % opt.single
            rows['A'] = dict(seeds(best[256], M), against=best[256])
            rows['A_days'] = days(best[256], M)
            rows['B'] = days('h64_retr', M)
            if 'h64_raefcode' in O:
                rows['B_code'] = days('h64_raefcode', M)
                rows['raefcode_retr'] = days('h64_raefcode', 'h64_retr')
            for arm in ('cguard', 'cgridge'):
                if 'h64_' + arm in O:
                    rows['G_' + arm] = days('h64_' + arm, M)
                if 'h16_' + arm in O and 'h16_' + opt.single in O:
                    rows['G16_' + arm] = days('h16_' + arm, 'h16_' + opt.single)
            if cal in O:
                rows['C'] = dict(ours=ratio[cal], theirs=ratio['c1024_pinit'], difference=seeds('c1024_pinit', cal))
            rows['reported'] = {k: v for k, v in dict(
                short=days('h64_short', M), group=days('h64_group', M), rand=days('h64_rand', M), week=days('week', M),
                equal_release=seeds(best[64], M), equal_res=seeds('c64_res', M), zero_release=seeds(best[0], M0), zero_stat=seeds('c0_stat', M0),
                at_256_release=seeds(best[256], 'h256_' + opt.single), at_256_res=seeds('c256_res', 'h256_' + opt.single)).items()}
            if 'h16_' + opt.single in O:
                rows['reported']['at_16_against_release_256'] = seeds(best[256], 'h16_' + opt.single)
    P = list(result['periods'])
    arms = sorted({a for p in P for a in result['periods'][p]['ratio']}, key=lambda a: (not a.startswith(('h', 'week')), a))
    lines += ['| Arm | %s | Mean |' % ' | '.join(P), '|---|' + '---|' * (len(P) + 1)]
    for a in arms:
        v = [result['periods'][p]['ratio'].get(a) for p in P]
        lines.append('| `%s` | %s | %s |' % (a, ' | '.join(fmt(x) for x in v), fmt(statistics.mean(v)) if None not in v else '-'))
    lines.append('| MAE of `same` | %s | |' % ' | '.join(fmt(result['periods'][p]['same_mae']) for p in P))
    if opt.portion == 'val' and not opt.single:
        result['choice'] = {}
        for label, hs in (('zero history', (0,)), ('64 and 256 windows', (64, 256))):
            score = {a: statistics.mean(result['periods'][p]['ratio']['h%d_%s' % (h, a)] for p in P for h in hs) for a in SINGLE + GROUPED}
            chosen = min(SINGLE, key=score.get)
            group = min(GROUPED, key=score.get)
            chosen = group if score[group] < score[chosen] - MARGIN else chosen
            result['choice'][label] = dict(score=score, chosen=chosen)
            lines += ['', '**Choice at %s:** `%s`. %s.' % (label, chosen, ', '.join('`%s` %s' % (a, fmt(v, 4)) for a, v in score.items()))]
    if opt.single:
        show = lambda r: '%s (%s)' % (fmt(r['mean']), fmt(r['lower']))
        lines += ['', '## Lines', '', 'Each cell: the mean difference (lower end of the one-sided 95 %% interval). M = `%s`, at zero history `%s`.' % (opt.single, opt.zero), '',
                  '| Line | %s | Result |' % ' | '.join(P), '|---|' + '---|' * (len(P) + 1)]
        verdict = {}
        named = (('A', 'A: R(256) - M(64), pairs are the seeds'), ('B', 'B: `retr` - M(64), pairs are the days'), ('B_code', 'B-code: `raefcode` - M(64), pairs are the days'),
                 ('G_cguard', 'G: `cguard` - M(64), pairs are the days'), ('G_cgridge', 'G: `cgridge` - M(64), pairs are the days'),
                 ('G16_cguard', 'G16: `cguard` - M(16), pairs are the days'), ('G16_cgridge', 'G16: `cgridge` - M(16), pairs are the days'))
        for k, text in (v for v in named if all(v[0] in result['periods'][p] for p in P)):
            ok = [result['periods'][p][k]['mean'] > 0 and result['periods'][p][k]['lower'] > 0 for p in P]
            verdict[k] = sum(ok)
            lines.append('| %s | %s | %s |' % (text, ' | '.join(show(result['periods'][p][k]) for p in P), '%s, %d of %d' % ('pass' if sum(ok) >= 3 else 'FAIL', sum(ok), len(P))))
        if all('C' in result['periods'][p] for p in P):
            ok = [result['periods'][p]['C']['ours'] <= result['periods'][p]['C']['theirs'] for p in P]
            verdict['C'] = sum(ok)
            lines.append('| C: M(64) + cal, `pinit` at 1,024 | %s | %s |' % (' | '.join('%s, %s' % (fmt(result['periods'][p]['C']['ours']), fmt(result['periods'][p]['C']['theirs'])) for p in P),
                                                                           '%s, %d of %d' % ('pass' if sum(ok) >= 3 else 'FAIL', sum(ok), len(P))))
        result['verdict'] = verdict
        old = result['established'] = {p: established(p, opt.portion, opt.stride) for p in P}
        lines += ['', '## Reported, no line', '', 'Their error minus the error of M. Positive: M is better.', '', '| Against | %s |' % ' | '.join(P), '|---|' + '---|' * len(P)]
        lines.append('| R(256), pairs are the days: mean (lower end), days won | %s |' % ' | '.join('%s, %d of %d' % (
            show(result['periods'][p]['A_days']), sum(v > 0 for v in result['periods'][p]['A_days']['each']), len(result['periods'][p]['A_days']['each'])) for p in P))
        if all('raefcode_retr' in result['periods'][p] for p in P):
            lines.append('| `raefcode` - `retr` (positive: `retr` is better) | %s |' % ' | '.join(show(result['periods'][p]['raefcode_retr']) for p in P))
        for k in result['periods'][P[0]]['reported']:
            lines.append('| %s | %s |' % (k, ' | '.join(show(result['periods'][p]['reported'][k]) for p in P)))
        if None not in old.values():
            lines += ['', '## The established sensors', '', 'Ratio to `same` at the established sensors. The last row is the error of `konly` minus the error of `weekold`, and the pairs are the seeds.', '',
                      '| Arm | %s |' % ' | '.join('%s (%d)' % (p, old[p]['sensors']) for p in P), '|---|' + '---|' * len(P)]
            lines += ['| `%s` | %s |' % (a, ' | '.join(fmt(old[p][a]) for p in P)) for a in ('weekold', 'konly')]
            lines.append('| `konly` - `weekold` | %s |' % ' | '.join(show(old[p]['difference']) for p in P))
    out = REPO / 'results' / 'fmcontext' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    name = opt.portion + ('_lines' if opt.single else '')
    (out / (name + '.md')).write_text('\n'.join(lines) + '\n')
    (out / (name + '.json')).write_text(json.dumps(result, indent=1, default=float) + '\n')
    print('\n'.join(lines))


def second(opt):
    M, M16 = 'h64_fit', 'h16_fit'
    lines = ['# The borrowed context at new sensors with %s: %s portion' % (opt.model, dict(val='validation', test='test')[opt.portion]), '',
             'Measure: the MAE over steps 1 to 12 at the new sensors as a ratio to the calibrated checkpoint of the target year (`same`), on one window of %d. '
             'An arm of EvoST is the ratio of the means over five seeds. An arm of %s or of Chronos-2 has no seed. M2 = `fit` with %s; '
             '`chronos2 <cell>` is the cell with Chronos-2.' % (opt.stride, opt.model, opt.model), '']
    result = dict(model=opt.model, portion=opt.portion, stride=opt.stride, periods={})
    for period in opt.periods:
        index, truth, ours, runs = load(period, opt.portion, opt.stride, opt.model)
        first = load(period, opt.portion, opt.stride)[2]
        day = np.minimum(index // DAY, index.max() // DAY - 1)
        E = {a: [sums(r[a], truth) for r in runs] for a in runs[0]}
        O = {a: sums(f, truth) for a, f in ours.items()}
        O.update({'chronos2 ' + a: sums(first[a], truth) for a in (M, M16) if a in first})
        same = [mae(s) for s in E['same']]
        base = statistics.mean(same)
        everything = {a: statistics.mean(mae(s) for s in v) / base for a, v in E.items()}
        best = min((a for a in everything if a.startswith('c256_') and a.split('_')[1] in RULES), key=everything.get)
        ratio = {a: mae(s) / base for a, s in O.items()}
        ratio.update({a: everything[a] for a in (best, 'same')})
        rows = result['periods'].setdefault(period, {})
        rows.update(same_mae=base, ratio=ratio, best256=best, windows=len(index), new_sensors=int(truth.shape[1]))

        def seeds(theirs, mine):
            return interval([mae(E[theirs][k]) / same[k] - mae(O[mine]) / same[k] for k in range(len(runs))])

        def days(theirs, mine):
            out = []
            for v in np.unique(day):
                at = day == v
                level = statistics.mean(mae(s, at) for s in E['same'])
                value = lambda a: statistics.mean(mae(s, at) for s in E[a]) if a in E else mae(O[a], at)
                out.append((value(theirs) - value(mine)) / level)
            return interval(out)

        if M in O:
            rows['A2'] = dict(seeds(best, M), against=best)
            rows['A2_days'] = days(best, M)
        for key, theirs, mine in (('B2', 'h64_raefcode', M), ('G2', 'h64_cgridge', M), ('G2_16', 'h16_cgridge', M16)):
            if theirs in O and mine in O:
                rows[key] = days(theirs, mine)
        rows['reported'] = {label: days(theirs, mine) for label, theirs, mine in (
            ('`short` - M2(64)', 'h64_short', M), ('`rand` - M2(64)', 'h64_rand', M), ('`week` - M2(64)', 'week', M),
            ('Chronos-2 M(64) - M2(64)', 'chronos2 ' + M, M), ('Chronos-2 M(16) - M2(16)', 'chronos2 ' + M16, M16)) if theirs in O and mine in O}
    P = list(result['periods'])
    late = [p for p in P if p.endswith(':2025')]
    arms = sorted({a for p in P for a in result['periods'][p]['ratio']}, key=lambda a: (a.startswith(('c256_', 'same')), a))
    lines += ['| Arm | %s | Mean |' % ' | '.join(P), '|---|' + '---|' * (len(P) + 1)]
    for a in arms:
        v = [result['periods'][p]['ratio'].get(a) for p in P]
        lines.append('| `%s` | %s | %s |' % (a, ' | '.join(fmt(x) for x in v), fmt(statistics.mean(v)) if None not in v else '-'))
    lines.append('| R(256), the best rule at 256 windows | %s | |' % ' | '.join('`%s`' % result['periods'][p]['best256'] for p in P))
    lines.append('| MAE of `same` | %s | |' % ' | '.join(fmt(result['periods'][p]['same_mae']) for p in P))
    show = lambda r: '%s (%s)' % (fmt(r['mean']), fmt(r['lower']))
    lines += ['', '## Lines', '', 'Each cell: the mean difference (lower end of the one-sided 95 % interval). A line passes at 3 of 4 periods with both 2025 periods among them.', '',
              '| Line | %s | Result |' % ' | '.join(P), '|---|' + '---|' * (len(P) + 1)]
    verdict = {}
    named = (('A2', 'A2: R(256) - M2(64), pairs are the seeds'), ('B2', 'B2: `raefcode` - M2(64), pairs are the days'),
             ('G2', 'G2: `cgridge` - M2(64), pairs are the days'), ('G2_16', 'G2-16: `cgridge` - M2(16), pairs are the days'))
    for k, text in (v for v in named if all(v[0] in result['periods'][p] for p in P)):
        ok = {p: result['periods'][p][k]['mean'] > 0 and result['periods'][p][k]['lower'] > 0 for p in P}
        passed = sum(ok.values()) >= 3 and all(ok[p] for p in late)
        verdict[k] = dict(periods=sum(ok.values()), late=all(ok[p] for p in late), passed=passed)
        lines.append('| %s | %s | %s, %d of %d%s |' % (text, ' | '.join(show(result['periods'][p][k]) for p in P), 'pass' if passed else 'FAIL', sum(ok.values()), len(P),
                                                       '' if verdict[k]['late'] else ', not at both 2025 periods'))
    result['verdict'] = verdict
    lines += ['', '## Reported, no line', '', 'Their error minus the error of M2. Positive: M2 is better.', '', '| Against | %s |' % ' | '.join(P), '|---|' + '---|' * len(P)]
    if all('A2_days' in result['periods'][p] for p in P):
        lines.append('| R(256), pairs are the days: mean (lower end), days won | %s |' % ' | '.join('%s, %d of %d' % (
            show(result['periods'][p]['A2_days']), sum(v > 0 for v in result['periods'][p]['A2_days']['each']), len(result['periods'][p]['A2_days']['each'])) for p in P))
    for k in result['periods'][P[0]]['reported']:
        if all(k in result['periods'][p]['reported'] for p in P):
            lines.append('| %s | %s |' % (k, ' | '.join(show(result['periods'][p]['reported'][k]) for p in P)))
    out = REPO / 'results' / 'fmcontext' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    name = '%s_%s' % (opt.model, opt.portion + ('_lines' if opt.portion == 'test' else ''))
    (out / (name + '.md')).write_text('\n'.join(lines) + '\n')
    (out / (name + '.json')).write_text(json.dumps(result, indent=1, default=float) + '\n')
    print('\n'.join(lines))


def outside(opt):
    from pilot.fmcontext import Static
    models, M, M16 = dict(chronos2='Chronos-2', tirex2g='TiRex-2-g'), 'h64_fit', 'h16_fit'
    lines = ['# The borrowed context on datasets outside the corpora of the two models: test portion', '',
             'Measure: the MAE over steps 1 to 12 at the new sensors (20 %% of the sensors, drawn with seed 0) as a ratio to `week` with '
             'Chronos-2, the real record of the new sensor, on one window of %d. M = `fit` with the model of the row.' % opt.stride, '']
    result = dict(portion='test', stride=opt.stride, datasets={})
    for name in opt.datasets:
        P = Static(name, 'cpu')
        y = np.nan_to_num(P.series.numpy()[:, P.U], nan=0.)
        index = np.arange(0, P.windows['test'], opt.stride)
        truth = np.lib.stride_tricks.sliding_window_view(y, STEPS, axis=0)[P.start['test'] + index + STEPS]
        O = {}
        for model in models:
            folder = REPO / 'results' / 'fmcontext' / name / ('test_s%d' % opt.stride + ('' if model == 'chronos2' else '_' + model))
            for f in sorted(folder.glob('*.npy')):
                if not f.stem.endswith('.part'):
                    forecast = np.load(f).astype(np.float64)
                    assert forecast.shape == truth.shape, (name, model, f.stem, forecast.shape)
                    O[model, f.stem] = sums(forecast, truth)
        reference = O['chronos2', 'week']
        day = np.minimum(index // P.day, index.max() // P.day - 1)
        valid = [v for v in np.unique(day) if reference[1][day == v].sum() > 0]

        def days(theirs, mine):
            return interval([(mae(O[theirs], day == v) - mae(O[mine], day == v)) / mae(reference, day == v) for v in valid])

        rows = result['datasets'].setdefault(name, dict(new_sensors=len(P.U), windows=len(index), days=len(valid), reference_mae=mae(reference),
                                                        ratio={'%s %s' % (m, c): mae(s) / mae(reference) for (m, c), s in O.items()}, lines={}, reported={}))
        for m in models:
            for key, theirs, mine in (('B3', 'h64_raefcode', M), ('G3', 'h64_cgridge', M), ('G3_16', 'h16_cgridge', M16)):
                if (m, theirs) in O and (m, mine) in O:
                    rows['lines'][key, m] = days((m, theirs), (m, mine))
            for label, theirs in (('`short` - M(64)', 'h64_short'), ('`rand` - M(64)', 'h64_rand'), ('`week` - M(64)', 'week')):
                if (m, theirs) in O and (m, M) in O:
                    rows['reported']['%s, %s' % (label, models[m])] = days((m, theirs), (m, M))
        for h, cell in ((64, M), (16, M16)):
            if ('chronos2', cell) in O and ('tirex2g', cell) in O:
                rows['reported']['Chronos-2 M(%d) - TiRex-2-g M(%d)' % (h, h)] = days(('chronos2', cell), ('tirex2g', cell))
    D = list(result['datasets'])
    show = lambda r: '%s (%s)' % (fmt(r['mean']), fmt(r['lower']))
    lines += ['| Arm | %s |' % ' | '.join(D), '|---|' + '---|' * len(D)]
    arms = sorted({a for d in D for a in result['datasets'][d]['ratio']}, key=lambda a: (a.split()[0] != 'chronos2', a))
    for a in arms:
        lines.append('| `%s` | %s |' % (a, ' | '.join(fmt(result['datasets'][d]['ratio'].get(a)) for d in D)))
    for label, key, form in (('New sensors', 'new_sensors', '%d'), ('Windows', 'windows', '%d'), ('Days (pairs)', 'days', '%d'), ('MAE of `chronos2 week`', 'reference_mae', '%.3f')):
        lines.append('| %s | %s |' % (label, ' | '.join(form % result['datasets'][d][key] for d in D)))
    lines += ['', '## Lines', '', 'Each cell: the mean difference (lower end of the one-sided 95 % interval), the days as pairs. A line passes for a model at 2 of 3 datasets.', '',
              '| Line | Model | %s | Result |' % ' | '.join(D), '|---|---|' + '---|' * (len(D) + 1)]
    verdict, named = {}, (('B3', '`raefcode` - M(64)'), ('G3', '`cgridge` - M(64)'), ('G3_16', '`cgridge` - M(16)'))
    for key, text in named:
        for m in models:
            if all((key, m) in result['datasets'][d]['lines'] for d in D):
                cells = [result['datasets'][d]['lines'][key, m] for d in D]
                ok = sum(c['mean'] > 0 and c['lower'] > 0 for c in cells)
                verdict['%s %s' % (key, m)] = dict(datasets=ok, passed=ok >= 2)
                lines.append('| %s: %s | %s | %s | %s, %d of %d |' % (key.replace('_', '-'), text, models[m], ' | '.join(show(c) for c in cells), 'pass' if ok >= 2 else 'FAIL', ok, len(D)))
    result['verdict'] = verdict
    lines += ['', '## Reported, no line', '', 'Their error minus the error of M, in units of the reference. Positive: M is better.', '',
              '| Against | %s |' % ' | '.join(D), '|---|' + '---|' * len(D)]
    for k in result['datasets'][D[0]]['reported']:
        if all(k in result['datasets'][d]['reported'] for d in D):
            lines.append('| %s | %s |' % (k, ' | '.join(show(result['datasets'][d]['reported'][k]) for d in D)))
    for d in D:
        result['datasets'][d]['lines'] = {'%s %s' % k: v for k, v in result['datasets'][d]['lines'].items()}
    out = REPO / 'results' / 'fmcontext' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'outside_test_lines.md').write_text('\n'.join(lines) + '\n')
    (out / 'outside_test_lines.json').write_text(json.dumps(result, indent=1, default=float) + '\n')
    print('\n'.join(lines))


def mix(opt):
    """The arm `mix`: the forecasts of the donors (cell `weekold`) with the donors, the scales and the weights of `fit`."""
    from pilot.fmcontext import CONTEXT, borrowed, period
    torch.set_num_threads(opt.threads)
    device = torch.device(opt.device)
    show = lambda r: '%s (%s)' % (fmt(r['mean']), fmt(r['lower']))
    result = dict(stride=opt.stride, portions={})
    for portion, hs in (('test', (16, 64, 256)), ('val', (64,))):
        for name in opt.periods:
            P = period(name, device)
            index, truth, ours, runs = load(name, portion, opt.stride)
            assert np.array_equal(index, np.arange(len(index)) * opt.stride)
            d, y = name.split(':')
            old = np.load(REPO / 'results' / 'fmcontext' / ('%s_%s' % (d, y)) / ('%s_s%d' % (portion, opt.stride)) / 'weekold.npy').astype(np.float64)
            pick = slice(None, None, opt.every)
            index, truth, old = index[pick], truth[pick], old[pick]
            ours, runs = {k: v[pick] for k, v in ours.items()}, [{k: v[pick] for k, v in r.items()} for r in runs]
            day = np.minimum(index // DAY, index.max() // DAY - 1)
            same = [sums(r['same'], truth) for r in runs]
            base = statistics.mean(mae(s) for s in same)
            rules = {a: [sums(r[a], truth) for r in runs] for a in runs[0] if a.startswith('c256_') and a.split('_')[1] in RULES}
            best = min(rules, key=lambda a: statistics.mean(mae(s) for s in rules[a]))
            O, counts = {}, {}
            for h in hs:
                key, c = 'h%d_fit' % h, h + 35
                f, none, blind = np.empty_like(ours[key]), 0, 0
                for n, i in enumerate(index):
                    e = P.end(portion, int(i))
                    own = P.series[e - c:e][:, P.U]
                    donors, factor, weights = borrowed(P, own, P.series[e - CONTEXT:e][:, P.K], 'fit', None)
                    total = weights.sum(1).cpu().numpy()
                    f[n] = np.einsum('ud,udk->uk', (weights * factor).cpu().numpy(), old[n][donors.cpu().numpy()]) / np.where(total > 0, total, 1.)[:, None]
                    empty = total <= 0
                    f[n, empty] = ours[key][n, empty]
                    none, blind = none + int(empty.sum()), blind + int((torch.isfinite(own).sum(0) < 3).sum())
                O[key], O['h%d_mix' % h] = sums(ours[key], truth), sums(f, truth)
                counts[h] = dict(no_candidate=none, fewer_than_3_rows=blind, sensor_windows=int(f.shape[0] * f.shape[1]))

            def days(a, b):
                return interval([(mae(O[a], day == v) - mae(O[b], day == v)) / statistics.mean(mae(s, day == v) for s in same) for v in np.unique(day)])

            row = dict(same_mae=base, best256=best, counts=counts, ratio={a: mae(s) / base for a, s in O.items()})
            row['ratio'][best] = statistics.mean(mae(s) for s in rules[best]) / base
            for h in hs:
                row['mix - fit %d' % h] = days('h%d_mix' % h, 'h%d_fit' % h)
                row['fit - mix %d' % h] = days('h%d_fit' % h, 'h%d_mix' % h)
            row['R(256) - mix 64'] = interval([(mae(rules[best][k]) - mae(O['h64_mix'])) / mae(same[k]) for k in range(len(runs))])
            row['R(256) - fit 64'] = interval([(mae(rules[best][k]) - mae(O['h64_fit'])) / mae(same[k]) for k in range(len(runs))])
            result['portions'].setdefault(portion, {})[name] = row
            print(portion, name, json.dumps({k: v for k, v in row.items() if k != 'ratio'}, default=float), flush=True)
    lines = ['# The borrowed context against a mix of the donor forecasts', '',
             'Measure: the MAE over steps 1 to 12 at the new sensors as a ratio to `same`, on one window of %d. `mix` combines the forecasts of '
             'Chronos-2 at the donors (cell `weekold`) with the donors, the scales and the weights of `fit` at the same history. '
             'A difference is the error of the first arm minus the error of the second, in units of `same`: mean (lower end of the one-sided 95 %% interval).' % opt.stride, '']
    for portion in ('test', 'val'):
        R = result['portions'][portion]
        P = list(R)
        lines += ['## %s portion' % dict(val='Validation', test='Test')[portion], '', '| Row | %s |' % ' | '.join(P), '|---|' + '---|' * len(P)]
        for a in sorted(R[P[0]]['ratio']):
            if all(a in R[p]['ratio'] for p in P):
                lines.append('| ratio `%s` | %s |' % (a, ' | '.join(fmt(R[p]['ratio'][a]) for p in P)))
        lines.append('| R(256) | %s |' % ' | '.join('`%s` %s' % (R[p]['best256'], fmt(R[p]['ratio'][R[p]['best256']])) for p in P))
        for k in [k for k in R[P[0]] if ' - ' in k]:
            lines.append('| %s%s | %s |' % (k, ', pairs are the seeds' if k.startswith('R(') else ', pairs are the days', ' | '.join(show(R[p][k]) for p in P)))
        for h in R[P[0]]['counts']:
            lines.append('| sensor-windows at %d: no valid candidate, fewer than 3 own rows, all | %s |' % (h, ' | '.join(
                '%(no_candidate)d, %(fewer_than_3_rows)d, %(sensor_windows)d' % R[p]['counts'][h] for p in P)))
        lines.append('')
    R = result['portions']['test']
    win = sum(R[p]['mix - fit 64']['mean'] > 0 and R[p]['mix - fit 64']['lower'] > 0 for p in R)
    loss = sum(R[p]['fit - mix 64']['mean'] > 0 and R[p]['fit - mix 64']['lower'] > 0 for p in R)
    verdict = 'X passes: the context adds to the mix' if win >= 3 else 'X fails: the mix is better' if loss >= 3 else 'X fails: the two are level'
    result['verdict'] = dict(context_better=win, mix_better=loss, text=verdict)
    lines += ['## Line X', '', 'M(64) is better than `mix` at 64 windows at %d of %d periods; `mix` is better than M(64) at %d. **%s.**' % (win, len(R), loss, verdict)]
    out = REPO / 'results' / 'fmcontext' / 'compare'
    name = 'mix_lines' if opt.every == 1 else 'mix_check_every%d' % opt.every
    (out / (name + '.md')).write_text('\n'.join(lines) + '\n')
    (out / (name + '.json')).write_text(json.dumps(result, indent=1, default=float) + '\n')
    print('\n'.join(lines))


def metrics(folder):
    return {(r['portion'], r['cohort'], r['arm']): (r['calibrated']['H12_MAE'], r['calibrated']['valid_targets']) for r in map(json.loads, (folder / 'e3_metrics.jsonl').read_text().splitlines())}


def repeat(opt):
    worst = (-1., None)
    for period in opt.periods:
        for s in SEEDS:
            root = REPO / 'results' / 'evost' / period.replace(':', '_')
            a, b = metrics(root / ('%s_s%d' % (STUDY, s))), metrics(root / ('newsensor_guard_s%d' % s))
            both = sorted(set(a) & set(b))
            worst = max(worst, max((abs(a[k][0] - b[k][0]), (period, s) + k) for k in both))
    print('K1 %s: the largest difference of the MAE is %.6f at %s (%d cells in the last run)' % ('pass' if worst[0] < 5e-4 else 'FAIL', *worst, len(both)))


def whole(opt):
    folder, z = Path(opt.run), np.load(Path(opt.run) / 'forecasts.npz')
    b = np.load(opt.bundle)
    meta = json.loads(str(b['meta_json']))
    year, rows, worst = int(meta['year']), metrics(folder), 0.
    known = np.asarray(b['known/y%d' % (year - 5)], bool)
    for p, portion in enumerate(('val', 'test')):
        raw = np.nan_to_num(np.asarray(b['raw_' + portion], np.float64), nan=0.)
        v = np.lib.stride_tricks.sliding_window_view(raw, STEPS, axis=0)[z['index'] + STEPS]
        for cohort, arms, name in (('new', z['arms'], 'new'), ('old', z['arms_old'], 'old')):
            y = v[:, ~known if cohort == 'new' else known]
            for k, a in enumerate(arms):
                s = sums(z[name][k][p].astype(np.float64), y)
                assert int(s[1].sum()) == rows[portion, cohort, str(a)][1], (portion, cohort, a)
                worst = max(worst, abs(mae(s) - rows[portion, cohort, str(a)][0]))
    print('K2 %s: the largest difference of the MAE is %.6f' % ('pass' if worst < 1e-3 else 'FAIL', worst))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('table')
    p.add_argument('--portion', choices=('val', 'test'), required=True)
    p.add_argument('--single', metavar='ARM', help='M at 64 and 256 windows')
    p.add_argument('--zero', metavar='ARM', help='M at zero history')
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--calibrated', type=int, default=4, help='the stride of the forecasts that the calibrator reads; 0 leaves line C out')
    p.add_argument('--periods', nargs='+', default=PERIODS)
    p = sub.add_parser('second')
    p.add_argument('--portion', choices=('val', 'test'), required=True)
    p.add_argument('--model', default='tirex2g')
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--periods', nargs='+', default=PERIODS)
    p = sub.add_parser('outside')
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--datasets', nargs='+', default=('metrla', 'chengdu', 'shenzhen'))
    p = sub.add_parser('mix')
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--periods', nargs='+', default=PERIODS)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--device', default='cpu')
    p.add_argument('--every', type=int, default=1, help='a bounded check only: one stored window of k')
    p = sub.add_parser('repeat')
    p.add_argument('--periods', nargs='+', default=PERIODS)
    p = sub.add_parser('whole')
    p.add_argument('--run', required=True)
    p.add_argument('--bundle', required=True)
    opt = ap.parse_args()
    with torch.no_grad():
        dict(table=table, second=second, outside=outside, mix=mix, repeat=repeat, whole=whole)[opt.mode](opt)


if __name__ == '__main__':
    main()
