import argparse
import json
from pathlib import Path

from pilot.citytraffic_read import read_run

PUBLISHED = {'l_speed': 3.454}
LINE_C_HOURS = 3.5


def history(folder):
    lines = next(Path(folder).rglob('history.jsonl')).read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r for r in rows if r.get('eligible', True) and r['validation_metric'] is not None]


def warm_reading(root, seed, runs, scratch, warm):
    base, run = runs.get(scratch), runs.get(warm)
    if not base or not run or 'test' not in base:
        return None
    folder = root / f'{warm}_s{seed}'
    map_file = next(folder.rglob('map.json'), None)
    seconds_at_city = json.loads(map_file.read_text())['seconds_at_city'] if map_file else 0.0
    target = 1.01 * base['val_best']
    reached = [h['elapsed_seconds'] for h in history(folder) if h['validation_metric'] <= target]
    t = (min(reached) + seconds_at_city) / 3600 if reached else None
    return {'scratch': scratch, 'target_val': target, 'seconds_at_city': seconds_at_city, 't_h': t,
            'saving': None if t is None else 1 - t / base['t_1pct_h'], 'val_best': run['val_best'],
            'no_harm': run['val_best'] <= target, 'complete': 'test' in run}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='results/citytransfer/l_speed')
    p.add_argument('--target', default='l_speed')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    root = Path(a.root)
    names = ('S', 'R', 'R_warm', 'S_warm', 'R_map')
    runs = {n: read_run(root / f'{n}_s{a.seed}') for n in names if (root / f'{n}_s{a.seed}').exists()}
    out = {'root': a.root, 'seed': a.seed, 'runs': runs}
    s, r = runs.get('S'), runs.get('R')
    if s and 'test' in s:
        gap = s['test'] / PUBLISHED[a.target] - 1
        out['line_R_L'] = {'published': PUBLISHED[a.target], 'ours': s['test'], 'gap': gap,
                           'verdict': 'pass' if gap <= 0.02 else 'stop' if gap > 0.05 else 'between'}
    if s and r and 'test' in s and 'test' in r:
        if abs(r['val_best'] / s['val_best'] - 1) <= 0.01:
            bar = min(('S', 'R'), key=lambda k: runs[k]['t_1pct_h'])
        else:
            bar = min(('S', 'R'), key=lambda k: runs[k]['val_best'])
        t = runs[bar]['t_1pct_h']
        out['line_C_L'] = {'bar': bar, 't_1pct_h': t, 'verdict': 'pass' if t >= LINE_C_HOURS else 'stop',
                           'lower_bound': runs[bar]['t_best_h'] > runs[bar]['charged_h'] - 1}
        warm = warm_reading(root, a.seed, runs, bar, f'{bar}_warm')
        if warm:
            out['line_W'] = warm
        mapped = warm_reading(root, a.seed, runs, 'R', 'R_map')
        warm_r = warm_reading(root, a.seed, runs, 'R', 'R_warm')
        if mapped and warm_r and mapped['complete'] and warm_r['complete']:
            s_map, s_w = mapped['saving'], warm_r['saving'] or 0.0
            passes = s_map is not None and s_map >= 0.5 and s_map >= s_w + 0.2 and mapped['no_harm']
            out['line_M'] = dict(mapped, saving_warm=warm_r['saving'], verdict='pass' if passes else 'stop')
    compare = root.parent / 'compare'
    compare.mkdir(parents=True, exist_ok=True)
    (compare / f'LINES_{a.target}_s{a.seed}.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'runs'}, indent=1))
    for name, row in runs.items():
        if row:
            print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != 'curve'})


if __name__ == '__main__':
    main()
