"""Reads the test of the identity at zero history on a set of seeds, in a paired form (Survey/experiments/
newsensor-plan.md, Section 5b).  No GPU.

  python -m pilot.newsensor_zero [--periods pems06:2020 ...] [--seeds 54 55 56 57 58] [--portion test]

Reads the study `newsensor_method`.  Measure: the calibrated H12 MAE of an arm as a ratio to the arm `same` of the same
seed.  A paired difference is the difference of two ratios of one seed; its interval is one-sided, 95 %, t distribution.
Writes results/newsensor/compare/zero<_seeds>.md and .json:
  effect    c0_geo0 - c0_stat and c0_mean - c0_stat: the lower end of the interval is above zero
  size      (c0_mean - c0_stat) / (c0_mean - c64_prof0) of one half or more, from the seed means of the MAE
  no harm   established sensors: c0_stat - c0_mean has no interval above zero
  days      c<h>_prof0 - c0_stat for h = 64, 256, 1024 (reported; a negative interval says that prof0 is below)
"""
import argparse
import json
import statistics

from pilot.newsensor_compare import REPO, fmt, ours, rows_of

T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}


def paired(per, a, b):
    """a - b over the seeds: mean, SD, lower and upper end of the one-sided 95 % intervals."""
    d = [m[a] / m['same'] - m[b] / m['same'] for m in per if a in m and b in m]
    if len(d) < 2:
        return None
    mean, sd = statistics.mean(d), statistics.stdev(d)
    half = T95[len(d) - 1] * sd / len(d) ** .5
    return dict(each=d, mean=mean, sd=sd, lower=mean - half, upper=mean + half, n=len(d))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    p.add_argument('--seeds', type=int, nargs='+', default=[54, 55, 56, 57, 58])
    p.add_argument('--portion', default='test', choices=['test', 'val'])
    opt = p.parse_args()
    show = lambda r: '-' if r is None else '%s (each seed: %s; interval end %s)' % (fmt(r['mean']), ', '.join(fmt(v) for v in r['each']), fmt(r['lower']))
    lines = ['# A new sensor with zero history: the identity from static data, paired over the seeds', '',
             'Measure: the calibrated H12 MAE of an arm, as a ratio to the checkpoint of the target year of the same seed. Portion: %s. Seeds: %s. '
             'A difference is paired by seed. "Interval end" is the lower end of the one-sided 95 %% interval of the mean difference.' % (opt.portion, ' '.join(map(str, opt.seeds)))]
    result, passes = dict(portion=opt.portion, seeds=opt.seeds, periods={}), dict(effect=[], size=[], harm=[])
    for x in opt.periods:
        d, y = x.split(':')[0], int(x.split(':')[1])
        folders = [f for f in (ours(d, y, 'newsensor_method', s) for s in opt.seeds) if f]
        new = [rows_of(f, 'newsensor_method', 'new', opt.portion)[0] for f in folders]
        old = [rows_of(f, 'newsensor_method', 'old', opt.portion)[0] for f in folders]
        lines += ['', '## %s (%d of %d seeds)' % (x, len(folders), len(opt.seeds)), '']
        if len(folders) < len(opt.seeds) or not all('c0_stat' in m for m in new):
            lines.append('Not finished.')
            continue
        mean = lambda a: sum(m[a] for m in new) / sum(m['same'] for m in new)
        out = dict(ratio={a: mean(a) for a in sorted(new[0]) if all(a in m for m in new)})
        geo, avg = paired(new, 'c0_geo0', 'c0_stat'), paired(new, 'c0_mean', 'c0_stat')
        out['effect'] = dict(geo0=geo, mean=avg, passes=bool(avg and avg['lower'] > 0 and (geo is None or geo['lower'] > 0)))
        size = (mean('c0_mean') - mean('c0_stat')) / (mean('c0_mean') - mean('c64_prof0'))
        out['size'] = dict(recovery=size, passes=bool(size >= .5))
        harm = paired(old, 'c0_stat', 'c0_mean')
        out['harm'] = dict(difference=harm, passes=bool(harm['lower'] <= 0))
        out['days'] = {h: paired(new, 'c%d_prof0' % h, 'c0_stat') for h in (64, 256, 1024)}
        for k in passes:
            passes[k].append(out[k]['passes'])
        lines += ['Ratios (seed means): `c0_mean` %s, `c0_geo0` %s, `c0_stat` %s, `c64_prof0` %s.' % tuple(fmt(out['ratio'].get(a)) for a in ('c0_mean', 'c0_geo0', 'c0_stat', 'c64_prof0')), '',
                  '- Effect: `c0_geo0` - `c0_stat` %s; `c0_mean` - `c0_stat` %s. Line: **%s**.' % (show(geo), show(avg), 'pass' if out['effect']['passes'] else 'fail'),
                  '- Size: recovery %s. Line (one half or more): **%s**.' % (fmt(size, 2), 'pass' if out['size']['passes'] else 'fail'),
                  '- No harm, established sensors: `c0_stat` - `c0_mean` %s. Line (the interval end is not above zero): **%s**.' % (show(harm), 'pass' if out['harm']['passes'] else 'fail'),
                  '- Days: ' + '; '.join('`c%d_prof0` - `c0_stat` %s, upper end %s' % (h, fmt(r['mean']), fmt(r['upper'])) for h, r in out['days'].items() if r) + '.']
        result['periods'][x] = out
    lines += ['', '## Lines', ''] + ['- %s: pass at %d of %d periods that are finished.' % (label, sum(passes[k]), len(passes[k]))
                                    for k, label in (('effect', 'Effect (Z-a)'), ('size', 'Size (Z-b)'), ('harm', 'No harm (Z-c)'))]
    result['lines'] = {k: dict(passed=sum(v), finished=len(v)) for k, v in passes.items()}
    out = REPO / 'results' / 'newsensor' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    name = 'zero_s%d_%d%s' % (min(opt.seeds), max(opt.seeds), '' if opt.portion == 'test' else '_' + opt.portion)
    (out / (name + '.md')).write_text('\n'.join(lines) + '\n')
    (out / (name + '.json')).write_text(json.dumps(result, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
