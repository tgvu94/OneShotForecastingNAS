import argparse
import json
from pathlib import Path

TARGET = 3.4375
STEPS_R = 20912


def history(run):
    files = list(Path(run).glob('*/run_01/run_1/history.jsonl'))
    if len(files) != 1:
        raise SystemExit(f'{run}: expected one history.jsonl, found {len(files)}')
    rows = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda h: h['step'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--transfer', default='results/citytransfer/l_speed')
    p.add_argument('--root', default='results/embedstart/l_speed')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    runs = {n: Path(a.transfer) / f'{n}_s{a.seed}' for n in ('R_warm', 'R_map', 'R_shuf')}
    runs['R_zero'] = Path(a.root) / f'R_zero_s{a.seed}'
    curves = {n: history(r) for n, r in runs.items()}
    passes = {n: c[1:5] for n, c in curves.items()}
    if any(len(c) < 4 for c in passes.values()):
        raise SystemExit('a run has fewer than 5 validation passes')
    gain = {n: sum(w['validation_metric'] - x['validation_metric'] for w, x in zip(passes['R_warm'], passes[n])) / 4
            for n in ('R_map', 'R_shuf', 'R_zero')}
    share = gain['R_zero'] / gain['R_map']
    first = next((h['step'] for h in curves['R_zero'] if h['validation_metric'] <= TARGET), None)
    out = {'passes': {n: [(h['step'], round(h['validation_metric'], 4)) for h in c] for n, c in passes.items()},
           'gain': gain, 'share_zero': share, 'share_shuf': gain['R_shuf'] / gain['R_map'],
           'verdict': 'zero is enough' if share >= 0.75 else 'zero loses the gain' if share <= 0.25 else 'both',
           'first_step_at_target_zero': first, 's_zero': None if first is None else 1 - first / STEPS_R,
           'last_pass_zero': (curves['R_zero'][-1]['step'], curves['R_zero'][-1]['validation_metric'])}
    lines = ['# embedstart: the zero start of the node embeddings at L, line Z', '',
             f"- share_zero = G_zero / G_map = {share:.3f} ({out['verdict']}); share_shuf = {out['share_shuf']:.3f}",
             '- gains over R_warm, passes 2 to 5: ' + ', '.join(f'{n} {g:.4f}' for n, g in gain.items()),
             f"- first step of R_zero at {TARGET} or lower: {first}; s_zero = {out['s_zero']}", '',
             '| Pass | ' + ' | '.join(passes) + ' |', '|---' * (len(passes) + 1) + '|']
    for i in range(4):
        lines.append(f'| {i + 2} | ' + ' | '.join(f'{c[i][0]}, {c[i][1]:.4f}' for c in out['passes'].values()) + ' |')
    compare = Path(a.root).parent / 'compare'
    compare.mkdir(parents=True, exist_ok=True)
    (compare / f'EMBED_START_s{a.seed}.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
