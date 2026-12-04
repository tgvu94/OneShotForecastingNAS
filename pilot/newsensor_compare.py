"""Reads the EvoST runs for sensors that were added to the network and compares them with the saved records of the
upstream tree (Survey/experiments/newsensor-plan.md, Sections 3.2 to 3.4).  No GPU.

  python -m pilot.newsensor_compare [--periods pems06:2020 pems06:2025 pems03:2020 pems03:2025] [--seeds 51 52 53]

Runs: results/evost/<district>_<year>/<study>_s<seed>/ of pilot.evost_run, studies `cold` (the identity rules of a new sensor
at a history of 64 and 256 windows), `arrival` (the refit at stream window 1,024) and `budget` (the refresh of all identities
with 64 to 2,048 windows; its arms get the prefix b<budget>_).
Measure: the calibrated MAE over the steps 1 to 12 (H12) at one cohort of sensors (default: the new sensors) on one portion
(default: test).  The ratio of an arm is the mean of its MAE over the seeds, divided by the same mean of the arm `same` (the
checkpoint of the target year) in the same study.  The seed SD is the SD of the ratio of each seed.
Writes results/newsensor/compare/reproduction.md and reproduction.json: the ratios against the records, the line of the
reproduction, the room in accuracy (Part A of the headroom) and the time of each study.
A period, a study or a seed with no finished run is left out and named.
"""
import argparse
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UP = REPO.parent / 'EvoST'
RECORDS = dict(cold=('history_budget', 'cold'), arrival=('sensor_arrival', 'hnd'), budget=('history_budget', 'bud'))
BUDGETS = (64, 256, 1024, 2048)
SCHEMES = ('mean', 'rand0', 'geo0', 'prof0', 'ind', 'pinit', 'gmean', 'rand', 'prof', 'geo')
TABLE = ([('cold', 'stale5o'), ('cold', 'konly')] + [('cold', 'c%d_%s' % (h, s)) for h in (64, 256) for s in SCHEMES]
         + [('arrival', a) for a in ('c64_prof0', 's_prof0_r', 'a_prof0_r', 'x_prof0_r', 'fit_emb')]
         + [('budget', 'b%d_fit_emb' % b) for b in BUDGETS])
LINE = (('cold', 'c64_mean'), ('cold', 'c64_prof0'), ('arrival', 's_prof0_r'))     # the order of the plan: mean > prof0 > refit
TOLERANCE, NEED = 0.03, 3


def rows_of(folder, study, cohort, portion):
    """arm -> calibrated H12 MAE, and the count of sensors of the cohort."""
    out, nodes = {}, None
    files = [(folder / ('b%d' % b) / 'e3_metrics.jsonl', 'b%d_' % b) for b in BUDGETS] if study == 'budget' else [(folder / 'e3_metrics.jsonl', '')]
    for path, prefix in files:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get('portion') == portion and r.get('cohort') == cohort:
                out[prefix + r['arm']] = r['calibrated']['H12_MAE']
                nodes = r['nodes']
    return out, nodes


def ours(district, year, study, seed):
    folder = REPO / 'results' / 'evost' / ('%s_%d' % (district, year)) / ('%s_s%d' % (study, seed))
    return folder if (folder / 'completed.json').is_file() else None


def record(district, year, study, seed):
    group, tag = RECORDS[study]
    name = district.upper()
    return UP / 'results' / 'evost' / group / 'runs' / ('%s-%s-%d-s%d' % (tag, name, year, seed)) / ('%s_%d' % (name, year)) / ('seed%d' % seed)


def ratios(folders, study, cohort, portion):
    """arm -> (ratio of the seed means, seed SD of the ratio, count of seeds); the reference is `same` (b<budget>_same in `budget`)."""
    per, nodes = [], None
    for f in folders:
        m, n = rows_of(f, study, cohort, portion)
        if m:
            per.append(m)
            nodes = n
    out = {}
    for arm in sorted(set().union(*per)) if per else []:
        ref = arm.split('_')[0] + '_same' if study == 'budget' else 'same'
        pairs = [(m[arm], m[ref]) for m in per if arm in m and ref in m]
        if pairs:
            each = [a / b for a, b in pairs]
            out[arm] = (sum(a for a, _ in pairs) / sum(b for _, b in pairs), statistics.stdev(each) if len(each) > 1 else float('nan'), len(each))
    return out, nodes


def fmt(x, digits=3):
    return '-' if x is None or x != x else '%.*f' % (digits, x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    p.add_argument('--seeds', type=int, nargs='+', default=[51, 52, 53])
    p.add_argument('--cohort', default='new', choices=['new', 'old', 'all'])
    p.add_argument('--portion', default='test', choices=['test', 'val'])
    opt = p.parse_args()
    periods = [(x.split(':')[0], int(x.split(':')[1])) for x in opt.periods]
    data, missing, lines = {}, [], []
    for d, y in periods:
        key = '%s:%d' % (d, y)
        data[key] = dict(ours={}, record={}, nodes=None, seconds={})
        for study in RECORDS:
            mine = [f for f in (ours(d, y, study, s) for s in opt.seeds) if f]
            if len(mine) < len(opt.seeds):
                missing.append('%s %s: %d of %d seeds' % (key, study, len(mine), len(opt.seeds)))
            o, n = ratios(mine, study, opt.cohort, opt.portion)
            r, _ = ratios([record(d, y, study, s) for s in opt.seeds], study, opt.cohort, opt.portion)
            data[key]['ours'][study], data[key]['record'][study] = o, r
            data[key]['nodes'] = n or data[key]['nodes']
        wall = REPO / 'results' / 'evost' / ('%s_%d' % (d, y)) / 'wall.jsonl'
        if wall.is_file():
            for line in wall.read_text().splitlines():
                w = json.loads(line)
                if w['study'] in RECORDS and w['returncode'] == 0 and not w['max_windows']:
                    data[key]['seconds'].setdefault(w['study'], {})[w['seed']] = w['wall_seconds']
    keys = list(data)
    get = lambda key, side, study, arm, i=0: (data[key][side][study].get(arm) or (None, None, 0))[i]

    lines.append('# Sensors that were added to the network: our runs against the records of the release')
    lines.append('')
    lines.append('Measure: the calibrated H12 MAE of an arm, as a ratio to the checkpoint of the target year. Cohort: %s sensors. Portion: %s. '
                 'Seeds: %s. Each cell: our ratio (seed SD) / the record.' % (opt.cohort, opt.portion, ' '.join(map(str, opt.seeds))))
    if missing:
        lines += ['', 'Not finished: ' + '; '.join(missing) + '.']
    lines += ['', '| Study | Arm | ' + ' | '.join('%s (%s sensors)' % (k, data[k]['nodes']) for k in keys) + ' |', '|---|---|' + '---|' * len(keys)]
    for study, arm in TABLE:
        cells = ['%s (%s) / %s' % (fmt(get(k, 'ours', study, arm)), fmt(get(k, 'ours', study, arm, 1)), fmt(get(k, 'record', study, arm))) for k in keys]
        if any(get(k, 'ours', study, arm) is not None or get(k, 'record', study, arm) is not None for k in keys):
            lines.append('| %s | %s | %s |' % (study, arm, ' | '.join(cells)))

    result = dict(cohort=opt.cohort, portion=opt.portion, seeds=opt.seeds, missing=missing, periods={k: dict(nodes=data[k]['nodes'], seconds=data[k]['seconds'],
                  ours={s: {a: v[0] for a, v in data[k]['ours'][s].items()} for s in RECORDS}, sd={s: {a: v[1] for a, v in data[k]['ours'][s].items()} for s in RECORDS},
                  record={s: {a: v[0] for a, v in data[k]['record'][s].items()} for s in RECORDS}) for k in keys})

    lines += ['', '## Line of the reproduction', '', 'An arm passes when our ratio is within %.2f of the record at %d of %d periods.' % (TOLERANCE, NEED, len(keys)), '']
    line = {}
    for study, arm in LINE:
        diff = {k: (get(k, 'ours', study, arm) - get(k, 'record', study, arm)) if None not in (get(k, 'ours', study, arm), get(k, 'record', study, arm)) else None for k in keys}
        within = sum(v is not None and abs(v) <= TOLERANCE for v in diff.values())
        line[arm] = dict(difference=diff, within=within, passes=within >= NEED)
        verdict = 'not finished' if any(v is None for v in diff.values()) and within < NEED else 'pass' if within >= NEED else 'fail'
        lines.append('- `%s`: differences %s; within the tolerance at %d periods: **%s**.' % (arm, ', '.join('%s %s' % (k, fmt(v) if v is None else '%+.3f' % v) for k, v in diff.items()), within, verdict))
    order = {k: (lambda v: None if None in v else bool(v[0] > v[1] > v[2]))([get(k, 'ours', s, a) for s, a in LINE]) for k in keys}
    line['order'] = order
    lines.append('- The order `c64_mean` > `c64_prof0` > `s_prof0_r` holds at %d of %d periods (%s).' % (sum(v is True for v in order.values()), len(keys), ', '.join('%s %s' % kv for kv in order.items())))
    result['line'] = line

    lines += ['', '## MAE of each arm, with no reference', '', 'Mean over the seeds of the calibrated H12 MAE: ours / the record (difference in percent). '
              'The arm `same` is the reference of the ratios; a difference there moves every ratio.', '', '| Arm | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
    absolute = {}
    for study, arm in (('cold', 'same'), ('cold', 'stale5o')) + LINE + (('cold', 'c256_prof0'), ('budget', 'b2048_fit_emb')):
        cells = []
        for k in keys:
            d, y = k.split(':')[0], int(k.split(':')[1])
            mine = [rows_of(f, study, opt.cohort, opt.portion)[0].get(arm) for f in (ours(d, y, study, s) for s in opt.seeds) if f]
            rec = [rows_of(record(d, y, study, s), study, opt.cohort, opt.portion)[0].get(arm) for s in opt.seeds]
            mine, rec = [v for v in mine if v is not None], [v for v in rec if v is not None]
            if mine and rec:
                a, b = sum(mine) / len(mine), sum(rec) / len(rec)
                absolute.setdefault(arm, {})[k] = dict(ours=a, record=b, percent=100 * (a / b - 1))
                cells.append('%.3f / %.3f (%+.1f %%)' % (a, b, 100 * (a / b - 1)))
            else:
                cells.append('-')
        lines.append('| %s | %s |' % (arm, ' | '.join(cells)))
    result['absolute'] = absolute

    lines += ['', '## Room in accuracy', '', 'The ratio of `c64_prof0` (study `cold`) minus the ratio of `b2048_fit_emb` (study `budget`), against 2 pooled seed SD.', '']
    room = {}
    for k in keys:
        a, b = get(k, 'ours', 'cold', 'c64_prof0'), get(k, 'ours', 'budget', 'b2048_fit_emb')
        sa, sb = get(k, 'ours', 'cold', 'c64_prof0', 1), get(k, 'ours', 'budget', 'b2048_fit_emb', 1)
        if None in (a, b) or sa != sa or sb != sb:
            room[k] = None
            lines.append('- %s: not finished.' % k)
            continue
        pooled = ((sa ** 2 + sb ** 2) / 2) ** 0.5
        room[k] = dict(gap=a - b, pooled_sd=pooled, passes=bool(a - b > 2 * pooled))
        lines.append('- %s: gap %.3f, pooled seed SD %.4f: **%s**.' % (k, a - b, pooled, 'above' if room[k]['passes'] else 'not above'))
    done = [v for v in room.values() if v]
    if done:
        lines.append('- Above 2 pooled seed SD at %d of %d periods.' % (sum(v['passes'] for v in done), len(keys)))
    result['room'] = room

    lines += ['', '## Time of each study', '', 'Seconds of one run (mean of the seeds) on the GPU unit of the job.', '', '| Study | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
    for study in RECORDS:
        cells = [(lambda v: fmt(sum(v) / len(v), 0) if v else '-')(list(data[k]['seconds'].get(study, {}).values())) for k in keys]
        lines.append('| %s | %s |' % (study, ' | '.join(cells)))

    out = REPO / 'results' / 'newsensor' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    suffix = '' if (opt.cohort, opt.portion) == ('new', 'test') else '_%s_%s' % (opt.cohort, opt.portion)
    (out / ('reproduction%s.md' % suffix)).write_text('\n'.join(lines) + '\n')
    (out / ('reproduction%s.json' % suffix)).write_text(json.dumps(result, indent=1) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
