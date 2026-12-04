"""Reads the method test of a sensor that was added to the network (Survey/experiments/newsensor-plan.md, Section 4.4).
No GPU.

  python -m pilot.newsensor_method [--periods pems06:2020 ...] [--seeds 51 52 53] [--portion test]

Reads the study `newsensor_method` (the identity in closed form and its baselines) and the study `newsensor` (the curve
of the released rules and the ceiling of a combination).  Measure: as in pilot.newsensor_compare (calibrated H12 MAE of
an arm as a ratio to the arm `same` of its own run; seed SD of the ratio).  Writes results/newsensor/compare/method.md
and method.json:
  zero history    c0_stat against c0_mean and c0_geo0 (below each by more than 2 pooled seed SD), and
                  (c0_mean - c0_stat) / (c0_mean - c64_prof0) of one half or more
  short history   c<h>_ser at or below the best released rule at 4h windows (study `newsensor`), for h = 64 and 256
  no harm         at the established sensors, c<h>_ser is not above c<h>_prof0 by more than 1 pooled seed SD (c0_stat
                  against c0_mean, because the rule prof0 does not exist at zero history)
"""
import argparse
import json

from pilot.newsensor_compare import REPO, fmt, ours, ratios

RELEASED = ('mean', 'geo0', 'prof0', 'pinit')
SHORT = (64, 256)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    p.add_argument('--seeds', type=int, nargs='+', default=[51, 52, 53])
    p.add_argument('--portion', default='test', choices=['test', 'val'])
    opt = p.parse_args()
    pooled = lambda a, b: ((a[1] ** 2 + b[1] ** 2) / 2) ** .5
    cell = lambda r, a: '%s (%s)' % (fmt(r[a][0]), fmt(r[a][1], 4)) if a in r else '-'
    lines = ['# Sensors that were added to the network: the identity in closed form', '',
             'Measure: the calibrated H12 MAE of an arm, as a ratio to the checkpoint of the target year. Portion: %s. Seeds: %s. Each cell: the ratio (seed SD). '
             'A history of h windows reads h + 24 rows of the new sensor; 288 rows are one day.' % (opt.portion, ' '.join(map(str, opt.seeds)))]
    result, passes = dict(portion=opt.portion, seeds=opt.seeds, periods={}), dict(zero=[], short=[], harm=[])
    for x in opt.periods:
        d, y = x.split(':')[0], int(x.split(':')[1])
        fm = [f for f in (ours(d, y, 'newsensor_method', s) for s in opt.seeds) if f]
        fc = [f for f in (ours(d, y, 'newsensor', s) for s in opt.seeds) if f]
        m, nodes = ratios(fm, 'newsensor_method', 'new', opt.portion)
        old, _ = ratios(fm, 'newsensor_method', 'old', opt.portion)
        c, _ = ratios(fc, 'newsensor', 'new', opt.portion)
        lines += ['', '## %s (%s new sensors; %d of %d seeds)' % (x, nodes, len(fm), len(opt.seeds)), '']
        if not m or not c:
            lines.append('Not finished.')
            continue
        out = dict(nodes=nodes, seeds=len(fm), ratio={a: v[0] for a, v in m.items()}, sd={a: v[1] for a, v in m.items()}, old={a: v[0] for a, v in old.items()})
        lines += ['| History (windows) | mean | geo0 | prof0 | closed form | Best released rule at 4 times the history |', '|---|---|---|---|---|---|']
        best = {}
        for h in (0, 64, 256, 1024):
            arms = [a for a in ('c%d_%s' % (4 * h, s) for s in RELEASED) if a in c] if h else []
            best[h] = min(arms, key=lambda a: c[a][0]) if arms else None
            lines.append('| %d | %s | %s | %s | %s | %s |' % (h, cell(m, 'c%d_mean' % h) if 'c%d_mean' % h in m else cell(c, 'c%d_mean' % h),
                                                         cell(m, 'c%d_geo0' % h) if 'c%d_geo0' % h in m else cell(c, 'c%d_geo0' % h), cell(m, 'c%d_prof0' % h),
                                                         cell(m, 'c%d_%s' % (h, 'ser' if h else 'stat')), '`%s` %s' % (best[h], cell(c, best[h])) if best[h] else '-'))

        if all(a in m for a in ('c0_stat', 'c0_mean', 'c64_prof0')):
            base = [a for a in ('c0_mean', 'c0_geo0') if a in m]
            below = {a: bool(m[a][0] - m['c0_stat'][0] > 2 * pooled(m[a], m['c0_stat'])) for a in base}
            rec = (m['c0_mean'][0] - m['c0_stat'][0]) / (m['c0_mean'][0] - m['c64_prof0'][0])
            out['zero'] = dict(below=below, recovery=rec, passes=bool(all(below.values()) and rec >= .5))
            passes['zero'].append(out['zero']['passes'])
            lines += ['', 'Zero history: `c0_stat` %s. Below by more than 2 pooled seed SD: %s. Recovery of the interval `c0_mean` - `c64_prof0`: %s. Line: **%s**.' % (
                cell(m, 'c0_stat'), ', '.join('`%s` %s' % (a, 'yes' if v else 'no') for a, v in below.items()), fmt(rec, 2), 'pass' if out['zero']['passes'] else 'fail')]

        short = {}
        for h in SHORT:
            a = 'c%d_ser' % h
            if a in m and best[h]:
                short[h] = dict(ours=m[a][0], bar_arm=best[h], bar=c[best[h]][0], passes=bool(m[a][0] <= c[best[h]][0]))
        if len(short) == len(SHORT):
            out['short'] = dict(each=short, passes=all(v['passes'] for v in short.values()))
            passes['short'].append(out['short']['passes'])
            lines += ['', 'Short history: ' + '; '.join('`c%d_ser` %s against `%s` %s: %s' % (h, fmt(v['ours']), v['bar_arm'], fmt(v['bar']), 'at or below' if v['passes'] else 'above')
                                                       for h, v in short.items()) + '. Line (the two histories): **%s**.' % ('pass' if out['short']['passes'] else 'fail')]
        if all(a in m for a in ('c64_ser', 'c64_prof0')) and all(a in c for a in ('c64_proj', 'c64_tgt')):
            span = m['c64_prof0'][0] - c['c64_proj'][0]
            out['to_ceiling'] = (m['c64_prof0'][0] - m['c64_ser'][0]) / span if span else None
            lines += ['', 'At 64 windows, `c64_ser` covers %s of the interval between `c64_prof0` and the ceiling of a combination (`c64_proj` %s); the gradient fit with 2,048 windows is at %s.' % (
                fmt(out['to_ceiling'], 2), fmt(c['c64_proj'][0]), fmt(c['c64_tgt'][0]))]

        harm = {}
        for a, b in [('c%d_ser' % h, 'c%d_prof0' % h) for h in SHORT] + [('c0_stat', 'c0_mean')]:
            if a in old and b in old:
                harm[a] = dict(ours=old[a][0], base_arm=b, base=old[b][0], pooled_sd=pooled(old[a], old[b]), passes=bool(old[a][0] - old[b][0] <= pooled(old[a], old[b])))
        if harm:
            out['harm'] = dict(each=harm, passes=all(v['passes'] for v in harm.values()))
            passes['harm'].append(out['harm']['passes'])
            lines += ['', 'Established sensors: ' + '; '.join('`%s` %s against `%s` %s (pooled SD %s)' % (a, fmt(v['ours']), v['base_arm'], fmt(v['base']), fmt(v['pooled_sd'], 4))
                                                             for a, v in harm.items()) + '. Line (no harm): **%s**.' % ('pass' if out['harm']['passes'] else 'fail')]
        notes = []
        for f in fm:
            info = json.loads((f / 'e10_info.json').read_text()) if (f / 'e10_info.json').is_file() else {}
            notes.append({k: info[k] for k in info if k == 'static' or k.startswith('series@')})
        out['info'] = notes
        if notes and notes[0].get('static'):
            s = [n['static'] for n in notes if n.get('static')]
            lines += ['', 'Static map: leave-one-out error over the established sensors, relative to the mean row: %s (each seed). New sensors with static data: %d of %d.' % (
                ', '.join(fmt(v['leave_one_out_relative_error'], 2) for v in s), s[0]['new_with_static'], s[0]['new'])]
        result['periods'][x] = out
    lines += ['', '## Lines', '']
    for name, label in (('zero', 'Zero history'), ('short', 'Short history'), ('harm', 'No harm at the established sensors')):
        lines.append('- %s: pass at %d of %d periods that are finished.' % (label, sum(passes[name]), len(passes[name])))
    result['lines'] = {k: dict(passed=sum(v), finished=len(v)) for k, v in passes.items()}
    out = REPO / 'results' / 'newsensor' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    suffix = '' if opt.portion == 'test' else '_' + opt.portion
    (out / ('method%s.md' % suffix)).write_text('\n'.join(lines) + '\n')
    (out / ('method%s.json' % suffix)).write_text(json.dumps(result, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
