"""Reads the runs of pilot/newsensor_cold.py: the curve of the identity rules over the history of a new sensor, and the
ceiling of a combination of established identities (Survey/experiments/newsensor-plan.md, Sections 3.4 and 4.3).  No GPU.

  python -m pilot.newsensor_curve [--periods pems06:2020 ...] [--seeds 51 52 53] [--study newsensor] [--cohort new] [--portion test]

Measure: as in pilot.newsensor_compare (calibrated H12 MAE of an arm as a ratio to the arm `same`; seed SD of the ratio).
Writes results/newsensor/compare/curve.md and curve.json:
  the curve    arm c<h>_<rule> for each history h and each rule
  the oracle   recovery = (c64_prof0 - c64_proj) / (c64_prof0 - c64_tgt), from the seed means and for each seed
  the days     the first history at which the best rule is within 2 pooled seed SD of the gradient fit with 2,048 windows
"""
import argparse
import json
from pathlib import Path

from pilot.newsensor_compare import REPO, fmt, ours, ratios

RULES = ('same', 'mean', 'geo0', 'prof0', 'pinit')
LAST = 2048


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    p.add_argument('--seeds', type=int, nargs='+', default=[51, 52, 53])
    p.add_argument('--study', default='newsensor')
    p.add_argument('--cohort', default='new', choices=['new', 'old', 'all'])
    p.add_argument('--portion', default='test', choices=['test', 'val'])
    opt = p.parse_args()
    lines = ['# Sensors that were added to the network: the curve over the history, and the ceiling of a combination', '',
             'Measure: the calibrated H12 MAE of an arm, as a ratio to the checkpoint of the target year. Cohort: %s sensors. Portion: %s. Seeds: %s. '
             'Each cell: the ratio (seed SD). A history of h windows reads h + 24 rows of the new sensor; 288 rows are one day.' % (opt.cohort, opt.portion, ' '.join(map(str, opt.seeds)))]
    result = dict(cohort=opt.cohort, portion=opt.portion, seeds=opt.seeds, study=opt.study, periods={})
    passes = dict(oracle=[], days=[])
    for x in opt.periods:
        d, y = x.split(':')[0], int(x.split(':')[1])
        folders = [f for f in (ours(d, y, opt.study, s) for s in opt.seeds) if f]
        r, nodes = ratios(folders, opt.study, opt.cohort, opt.portion)
        each = [ratios([f], opt.study, opt.cohort, opt.portion)[0] for f in folders]
        lines += ['', '## %s (%s sensors, %d of %d seeds)' % (x, nodes, len(folders), len(opt.seeds)), '']
        if not r:
            lines.append('Not finished.')
            continue
        histories = sorted({int(a[1:].split('_')[0]) for a in r if a.startswith('c') and a[1:].split('_')[0].isdigit()})
        lines += ['| History (windows) | ' + ' | '.join(RULES) + ' |', '|---|' + '---|' * len(RULES)]
        for h in histories:
            lines.append('| %d | %s |' % (h, ' | '.join('%s (%s)' % (fmt(r[a][0]), fmt(r[a][1], 4)) if a in r else '-' for a in ('c%d_%s' % (h, s) for s in RULES))))
        out = dict(nodes=nodes, seeds=len(folders), ratio={a: v[0] for a, v in r.items()}, sd={a: v[1] for a, v in r.items()})

        need = ('c64_prof0', 'c64_tgt', 'c64_proj')
        if all(a in r for a in need):
            rec = lambda m, top: (m['c64_prof0'][0] - m[top][0]) / (m['c64_prof0'][0] - m['c64_tgt'][0])
            gap = r['c64_prof0'][0] - r['c64_tgt'][0]
            out['oracle'] = dict(gap=gap, recovery=rec(r, 'c64_proj'), recovery_each=[rec(m, 'c64_proj') for m in each if all(a in m for a in need)],
                                 recovery_all_donors=rec(r, 'c64_proja') if 'c64_proja' in r else None, passes=bool(gap > 0 and rec(r, 'c64_proj') >= .5))
            passes['oracle'].append(out['oracle']['passes'])
            lines += ['', 'Oracle, calibrator history 64 windows: `c64_prof0` %s, `c64_proj` %s, `c64_proja` %s, `c64_tgt` %s. The interval `c64_prof0` - `c64_tgt` is %.3f. '
                      'Recovery with at most 20 donors: **%s** (each seed: %s); with no limit: %s. Line (one half or more): **%s**.' % (
                          fmt(r['c64_prof0'][0]), fmt(r['c64_proj'][0]), fmt(r.get('c64_proja', (None,))[0]), fmt(r['c64_tgt'][0]), gap, fmt(out['oracle']['recovery'], 2),
                          ', '.join(fmt(v, 2) for v in out['oracle']['recovery_each']), fmt(out['oracle']['recovery_all_donors'], 2), 'pass' if out['oracle']['passes'] else 'fail')]

        top = 'c%d_pinit' % LAST
        if top in r:
            first = None
            for h in histories:
                arms = [a for a in ('c%d_%s' % (h, s) for s in RULES[1:]) if a in r]
                if not arms:
                    continue
                best = min(arms, key=lambda a: r[a][0])
                pooled = ((r[best][1] ** 2 + r[top][1] ** 2) / 2) ** .5 if len(folders) > 1 else float('nan')
                if r[best][0] - r[top][0] <= 2 * pooled:
                    first = dict(history=h, arm=best, gap=r[best][0] - r[top][0], pooled_sd=pooled)
                    break
            out['days'] = dict(first=first, passes=bool(first is None or first['history'] > 256))
            passes['days'].append(out['days']['passes'])
            lines += ['', 'Days: the best released rule is within 2 pooled seed SD of `%s` (%s) first at %s. Line (more than 256 windows): **%s**.' % (
                top, fmt(r[top][0]), 'no history of the curve' if first is None else 'a history of %d windows (`%s`, gap %.3f, pooled SD %.4f)' % (first['history'], first['arm'], first['gap'], first['pooled_sd']),
                'pass' if out['days']['passes'] else 'fail')]
        result['periods'][x] = out
    lines += ['', '## Lines', '']
    for name, label in (('oracle', 'The ceiling of a combination (O1)'), ('days', 'The room in days (Part B of the headroom)')):
        lines.append('- %s: pass at %d of %d periods that are finished.' % (label, sum(passes[name]), len(passes[name])))
    result['lines'] = {k: dict(passed=sum(v), finished=len(v)) for k, v in passes.items()}
    out = REPO / 'results' / 'newsensor' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    suffix = ('' if opt.study == 'newsensor' else '_' + opt.study) + ('' if (opt.cohort, opt.portion) == ('new', 'test') else '_%s_%s' % (opt.cohort, opt.portion))
    (out / ('curve%s.md' % suffix)).write_text('\n'.join(lines) + '\n')
    (out / ('curve%s.json' % suffix)).write_text(json.dumps(result, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
