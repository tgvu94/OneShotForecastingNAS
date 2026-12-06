"""Reads the identity that joins the series fit and the static data (Survey/experiments/newsensor-plan.md, Section 5d).  No GPU.

  python -m pilot.newsensor_blend --seeds 51 52 53                  the development step: the table and the choice of the arm
  python -m pilot.newsensor_blend --seeds 54 55 56 57 58 --arm mix  the confirmation: the lines on the chosen arm

Reads the study `newsensor_blend`.  Measure: the calibrated H12 MAE of an arm as a ratio to the arm `same` of the same seed,
new sensors, test portion.  R(h) is the rule of the release with the lowest seed mean at the history h, among mean, geo0,
prof0 and pinit.  A paired difference is the difference of two ratios of one seed; its interval is one-sided, 95 %, t.
  choice         the lowest mean ratio over the periods and the histories 64 and 256; below 0.002 the simpler arm wins
                 (ser, then mix, then res)
  equal history  R(h) - M(h) has an interval above zero, at 64 and 256 windows                        (3 of 4 periods)
  saving         the seed mean of M(64) is at or below the seed mean of R(256)                        (3 of 4 periods)
  no harm        established sensors: M(h) - R(h) has no interval above zero, at 64 and 256 windows  (4 of 4 periods)
Writes results/newsensor/compare/blend_s<min>_<max>.md and .json.
"""
import argparse
import json

from pilot.newsensor_compare import REPO, fmt, ours, rows_of
from pilot.newsensor_zero import paired

STUDY, RELEASED, OURS, HIST = 'newsensor_blend', ('mean', 'geo0', 'prof0', 'pinit'), ('ser', 'mix', 'res'), (64, 256, 512, 1024)
MARGIN = .002


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--arm', choices=OURS, default=None)
    opt = p.parse_args()
    lines = ['# A new sensor with a short history: the identity that joins the series fit and the static data', '',
             'Measure: the calibrated H12 MAE of an arm, as a ratio to the checkpoint of the target year of the same seed. New sensors, test portion. '
             'Seeds: %s. Each cell: the ratio of the seed means. R(h) is the rule of the release with the lowest cell at the history h. '
             'A difference is paired by seed; an interval end is that of the one-sided 95 %% interval.' % ' '.join(map(str, opt.seeds))]
    result, passes, cells = dict(seeds=opt.seeds, arm=opt.arm, periods={}), dict(equal=[], saving=[], harm=[]), {a: [] for a in OURS}
    for x in opt.periods:
        d, y = x.split(':')[0], int(x.split(':')[1])
        folders = [f for f in (ours(d, y, STUDY, s) for s in opt.seeds) if f]
        lines += ['', '## %s (%d of %d seeds)' % (x, len(folders), len(opt.seeds)), '']
        if len(folders) < len(opt.seeds):
            lines.append('Not finished.')
            continue
        new = [rows_of(f, STUDY, 'new', 'test')[0] for f in folders]
        old = [rows_of(f, STUDY, 'old', 'test')[0] for f in folders]
        has = lambda a: all(a in m for m in new)
        mean = lambda a, per=new: sum(m[a] for m in per) / sum(m['same'] for m in per) if all(a in m for m in per) else None
        best = {h: min((a for a in ('c%d_%s' % (h, r) for r in RELEASED) if has(a)), key=mean) for h in HIST}
        out = dict(ratio={a: mean(a) for a in sorted(new[0]) if has(a)}, best=best, info={})
        for f in folders[:1]:
            info = json.loads((f / 'e10_info.json').read_text()) if (f / 'e10_info.json').is_file() else {}
            out['info'] = {k: v for k, v in info.items() if k.startswith(('mix@', 'res@'))}
        lines += ['| History (windows) | ' + ' | '.join(RELEASED + OURS) + ' | R(h) |', '|---|' + '---|' * (len(RELEASED) + len(OURS) + 1)]
        lines.append('| 0 | %s | %s | - | - | `stat` %s | - | - | - |' % (fmt(mean('c0_mean')), fmt(mean('c0_geo0')), fmt(mean('c0_stat'))))
        for h in HIST:
            lines.append('| %d | ' % h + ' | '.join(fmt(mean('c%d_%s' % (h, a))) if has('c%d_%s' % (h, a)) else '-' for a in RELEASED + OURS) + ' | `%s` |' % best[h])
        for a in OURS:
            if all(has('c%d_%s' % (h, a)) for h in (64, 256)):
                cells[a] += [mean('c%d_%s' % (h, a)) for h in (64, 256)]
        gam = ['%d windows: gamma %.2f' % (int(k.split('@')[1]), v['gamma']) for k, v in sorted(out['info'].items(), key=lambda kv: int(kv[0].split('@')[1])) if k.startswith('mix@')]
        res = ['%d windows: residual %.2f of the row, leave-one-out error of its map %.2f' % (int(k.split('@')[1]), v['residual_to_row_norm'], v['leave_one_out_relative_error'])
               for k, v in sorted(out['info'].items(), key=lambda kv: int(kv[0].split('@')[1])) if k.startswith('res@')]
        lines += [''] + (['`mix` (first seed): ' + '; '.join(gam) + '.'] if gam else []) + (['`res` (first seed): ' + '; '.join(res) + '.'] if res else [])
        if opt.arm:
            M = lambda h: 'c%d_%s' % (h, opt.arm)
            eq = {h: paired(new, best[h], M(h)) for h in (64, 256)}
            hm = {h: paired(old, M(h), best[h]) for h in (64, 256)}
            out['equal'] = dict(difference=eq, passes=all(r is not None and r['lower'] > 0 for r in eq.values()))
            out['saving'] = dict(ours=mean(M(64)), released=mean(best[256]), passes=bool(mean(M(64)) <= mean(best[256])))
            out['harm'] = dict(difference=hm, passes=all(r is not None and r['lower'] <= 0 for r in hm.values()))
            for k in passes:
                passes[k].append(out[k]['passes'])
            word = lambda ok: 'pass' if ok else 'fail'
            show = lambda r: '%s (interval end %s)' % (fmt(r['mean']), fmt(r['lower']))
            lines += ['',
                      '- Equal history: ' + '; '.join('at %d windows `%s` - `%s` %s' % (h, best[h], M(h), show(r)) for h, r in eq.items()) + '. Line: **%s**.' % word(out['equal']['passes']),
                      '- Saving: `%s` %s against `%s` %s. Line: **%s**.' % (M(64), fmt(mean(M(64))), best[256], fmt(mean(best[256])), word(out['saving']['passes'])),
                      '- No harm, established sensors: ' + '; '.join('at %d windows `%s` - `%s` %s' % (h, M(h), best[h], show(r)) for h, r in hm.items()) + '. Line: **%s**.' % word(out['harm']['passes'])]
            report = []
            for h in (64, 256, 512):
                for other in ('ser',) if opt.arm != 'ser' else ():
                    r = paired(new, 'c%d_%s' % (h, other), M(h))
                    if r:
                        report.append('at %d windows `%s` - `%s` %s' % (h, 'c%d_%s' % (h, other), M(h), show(r)))
            r = paired(new, M(64), 'c0_stat')
            report += ['`%s` - `c0_stat` %s' % (M(64), show(r))] if r else []
            for h in (256, 512):
                r = paired(new, M(h), best[1024])
                report += ['`%s` - `%s` %s' % (M(h), best[1024], show(r))] if r else []
            lines += ['- Reported: ' + '; '.join(report) + '.']
            out['reported'] = report
        result['periods'][x] = out
    lines += ['', '## ' + ('Lines' if opt.arm else 'Choice'), '']
    if opt.arm:
        lines += ['- %s: pass at %d of %d periods that are finished.' % (label, sum(passes[k]), len(passes[k]))
                  for k, label in (('equal', 'Equal history (X-a)'), ('saving', 'Saving (X-b)'), ('harm', 'No harm (X-c)'))]
        result['lines'] = {k: dict(passed=sum(v), finished=len(v)) for k, v in passes.items()}
    else:
        score = {a: sum(v) / len(v) for a, v in cells.items() if v}
        chosen = None
        for a in OURS:                                            # from the simplest arm on: a later arm must be lower by the margin
            if a in score and (chosen is None or score[a] < score[chosen] - MARGIN):
                chosen = a
        lines += ['Mean ratio over the periods and the histories 64 and 256: ' + ', '.join('`%s` %s' % (a, fmt(v, 4)) for a, v in score.items()) +
                  '. Chosen arm (a later arm must be lower by %.3f): **%s**.' % (MARGIN, chosen)]
        result['choice'] = dict(score=score, chosen=chosen, cells={a: len(v) for a, v in cells.items()})
    out = REPO / 'results' / 'newsensor' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    name = 'blend_s%d_%d' % (min(opt.seeds), max(opt.seeds))
    (out / (name + '.md')).write_text('\n'.join(lines) + '\n')
    with open(out / (name + '.json'), 'w') as f:
        json.dump(result, f, indent=1, default=str)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
