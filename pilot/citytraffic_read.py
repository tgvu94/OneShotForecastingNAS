import argparse, json
from pathlib import Path

PUBLISHED = {'m_speed': 3.098, 'm_volume': 0.673, 'l_speed': 3.454, 'l_volume': 1.847}


def read_run(folder):
    results = list(Path(folder).rglob('result.json'))
    histories = list(Path(folder).rglob('history.jsonl'))
    if not histories:
        return None
    hist = [json.loads(line) for line in histories[0].read_text().splitlines() if line.strip()]
    hist = [h for h in hist if h.get('eligible', True) and h['validation_metric'] is not None]
    best = min(h['validation_metric'] for h in hist)
    t_best = min(h['elapsed_seconds'] for h in hist if h['validation_metric'] == best)
    t_1 = min(h['elapsed_seconds'] for h in hist if h['validation_metric'] <= 1.01 * best)
    row = {'passes': len(hist), 'val_best': best, 't_best_h': t_best / 3600, 't_1pct_h': t_1 / 3600,
           'curve': [[round(h['elapsed_seconds'] / 3600, 3), h['validation_metric']] for h in hist]}
    if results:
        r = json.loads(results[0].read_text())
        row.update(test=r['test_metric'], steps=r['optimizer_steps'], charged_h=r['charged_seconds'] / 3600,
                   stop_reason=r['stop_reason'], hardware=r['hardware'])
    return row


def read_ratio(base, card, epoch_steps=871):
    def hist(folder):
        lines = next(Path(folder).rglob('history.jsonl')).read_text().splitlines()
        return {h['step']: h for h in map(json.loads, filter(str.strip, lines)) if h.get('eligible', True)}
    a, b = hist(base), hist(card)
    ends = [k for k in sorted(b) if k % epoch_steps == 0 and k in a]
    k = ends[-1]
    span = lambda h: h[k]['elapsed_seconds'] - h[epoch_steps]['elapsed_seconds']
    hardware = json.loads(next(Path(card).rglob('result.json')).read_text())['hardware']
    return {'card_root': str(card), 'hardware': hardware, 'k': k, 'r': span(a) / span(b),
            'val_gap': {s: b[s]['validation_metric'] / a[s]['validation_metric'] - 1 for s in ends}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='results/citytraffic/m_speed')
    p.add_argument('--target', default='m_speed')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--ratio', help='root of a timing run of the bar arm on another card')
    a = p.parse_args()
    runs = {arm: read_run(Path(a.root) / f'{arm}_s{a.seed}') for arm in ('S', 'R')}
    out = {'root': a.root, 'runs': runs}
    s, r = runs['S'], runs['R']
    if s and 'test' in s:
        gap = s['test'] / PUBLISHED[a.target] - 1
        out['line_R'] = {'published': PUBLISHED[a.target], 'ours': s['test'], 'gap': gap,
                         'verdict': 'pass' if gap <= 0.02 else 'stop' if gap > 0.05 else 'between'}
    if s and r and 'test' in s and 'test' in r:
        if abs(r['val_best'] / s['val_best'] - 1) <= 0.01:
            bar = min(('S', 'R'), key=lambda k: runs[k]['t_1pct_h'])
        else:
            bar = min(('S', 'R'), key=lambda k: runs[k]['val_best'])
        t = runs[bar]['t_1pct_h']
        out['line_C'] = {'bar': bar, 't_1pct_h': t, 'verdict': 'pass' if t >= 3 else 'stop',
                         'weak': 2 <= t <= 5}
        if a.ratio:
            ratio = read_ratio(Path(a.root) / f'{bar}_s{a.seed}', Path(a.ratio) / f'{bar}_s{a.seed}')
            t_card = t / ratio['r']
            out['line_C_card'] = dict(ratio, t_1pct_h=t_card, verdict='pass' if t_card >= 3 else 'stop')
        out['line_G'] = {'R_over_S': r['test'] / s['test'] - 1, 'within_1pct': abs(r['test'] / s['test'] - 1) <= 0.01}
    compare = Path(a.root).parent / 'compare'
    compare.mkdir(parents=True, exist_ok=True)
    (compare / f'LINES_{a.target}.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'runs'}, indent=1))
    for arm, row in runs.items():
        if row:
            print(arm, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != 'curve'})


if __name__ == '__main__':
    main()
