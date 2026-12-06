"""MoGERNN with its released code as the bar for a sensor with zero history (Survey/experiments/newsensor-plan.md, Section 5c).

Run this file by its path with the Python of the MoGERNN venv; the released tree is $MOGERNN_UPSTREAM (default: MoGERNN beside
the repo).  The model class and the epoch function are those of the release.  The loader is ours, because the released loader
for added sensors accepts 207 or 325 sensors only.

  python pilot/newsensor_bar.py metrla [--seed 32]
      the reproduction: the released training script at METR-LA, then the released test with added sensors
  python pilot/newsensor_bar.py run --district pems06 --year 2025 --graph dataset|kernel --seed 32 [--cut N] [--device cpu]
      training on the first rows of the year 5 years before, on the sensors of that year; test on the test rows of the
      target year with every sensor of the target year, with no new training
  python pilot/newsensor_bar.py read
      the bar against the arm c0_stat (uncalibrated H12 MAE, new sensors, test): results/newsensor/compare/bar.md

Graphs.  dataset: the adjacency file of EvoXXLTraffic, with a diagonal of 1 as in the files of the release.  kernel: Eq. 1 of
the paper on the geographic distance, exp(-d^2 / sigma^2) kept at 0.1 or more as in the METR-LA file of the release; sigma is
set so that the mean count of neighbours (the sensor included) is that of the METR-LA file, 8.3.
A value of zero or less is "missing", as in the release.  The validation set is the training set, as in the release.
"""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
UP = Path(os.environ.get('MOGERNN_UPSTREAM', REPO.parent / 'MoGERNN'))
DATA = Path(os.environ.get('NAS_DATA_ROOT', REPO.parent.parent / 'all_datasets'))
OUT = REPO / 'results' / 'newsensor' / 'bar'
DEGREE = 8.3                      # mean count of neighbours in the METR-LA file of the release, the sensor included
FLOOR = 0.1                       # smallest weight in that file
REFERENCE_NODES = 325             # the release tests with batch 256 at 325 sensors or fewer; a larger graph gets a smaller batch
ARGS = dict(model='MoGERNN', d_model=64, k_hop=1, e_layers=2, d_layers=1, mean_expert=True, weight_expert=True, max_expert=True,
            min_expert=True, diffusion_expert=True, num_used_experts=3, num_experts=5, t_mark=False, pos_mark=False, loss='mse',
            lr=0.001, weight_decay=0.0001, patience=10, max_epoch=200, batch_size=64, input_len=12, pred_len=12, look_back=0,
            slide_step=12, target_features='q', input_features='q', c_out=1, enc_in=1, enc_mark_in=0, log_interval=100,
            stop_based='val_mask', activation='gelu')
RELEASED = ['--model', 'MoGERNN', '--max_epoch', '200', '--lr', '0.001', '--input_features', 'v', '--target_features', 'v', '--d_model', '64',
            '--input_len', '12', '--pred_len', '12', '--look_back', '0', '--dloader_name', 'METRLA', '--batch_size', '64', '--loss', 'mse',
            '--data_path', './data/METR-LA/raw_data.pkl', '--num_workers', '8', '--patience', '10', '--k_hop', '1',
            '--unknown_nodes_path', './data/METR-LA/unknown_nodes.npy', '--slide_step', '12', '--scheduler', 'None', '--mean_expert',
            '--weight_expert', '--max_expert', '--min_expert', '--diffusion_expert', '--stop_based', 'val_mask', '--num_used_experts', '3']


def upstream_commit():
    return subprocess.run(['git', '-C', str(UP), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- the reproduction at METR-LA

def metrla(opt):
    work = OUT / 'metrla' / ('s%d' % opt.seed)
    if (work / 'completed.json').is_file():
        print('skip metrla seed %d' % opt.seed, flush=True)
        return 0
    source = DATA / 'mogernn_release' / 'METR-LA'
    assert (source / 'raw_data.pkl').is_file(), 'no released data at %s' % source
    for sub in ('data', 'check_points', 'predictions', 'logs', 'figures'):
        (work / sub).mkdir(parents=True, exist_ok=True)
    link = work / 'data' / 'METR-LA'
    if not link.exists():
        link.symlink_to(source)
    began, env = time.time(), dict(os.environ, WANDB_MODE='disabled')
    base = [sys.executable, '-u', str(UP / 'main.py')] + RELEASED + ['--seed', str(opt.seed)]
    for name, extra in (('train', []), ('added', ['--test_for_changed'])):
        with open(work / (name + '.log'), 'w') as log:
            code = subprocess.run(base + extra, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print('%s: return code %d, %.0f s' % (name, code, time.time() - began), flush=True)
        if code != 0:
            print((work / (name + '.log')).read_text()[-3000:], flush=True)
            return 1
    lines = [l.strip() for l in (work / 'results.txt').read_text().splitlines() if 'exp_id' in l]
    with open(work / 'completed.json', 'w') as f:
        json.dump(dict(seed=opt.seed, wall_seconds=time.time() - began, upstream=upstream_commit(), host=os.uname().nodename,
                       job=os.environ.get('SLURM_JOB_ID'), lines=lines), f, indent=1)
    print('\n'.join(lines[-4:]), flush=True)
    return 0


# ---------------------------------------------------------------- the data of one period

def positions(district, ids):
    """lat, lon of each sensor id from the metadata snapshots; the first snapshot that holds the sensor gives it."""
    folder = DATA / 'evoxxl' / 'metadata_snapshots' / ('d' + district[-2:])
    files = sorted(folder.glob('d%s_text_meta_*.txt' % district[-2:]), key=lambda f: tuple(int(v) for v in f.stem.split('_')[-3:]))
    assert files, 'no metadata snapshot in %s' % folder
    place = {}
    for path in files:
        with open(path, newline='', encoding='latin-1') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                key = (row.get('ID') or '').strip()
                if key and key not in place:
                    try:
                        place[key] = (float(row['Latitude']), float(row['Longitude']))
                    except (TypeError, ValueError):
                        pass
    return np.array([place.get(str(s), (np.nan, np.nan)) for s in ids], dtype=np.float64)


def kernel_graph(place):
    """Eq. 1 of the paper on the geographic distance; a sensor with no position keeps its own edge only."""
    n, known = len(place), np.isfinite(place).all(1)
    lat, lon = np.radians(place[:, 0]), np.radians(place[:, 1])
    a = np.sin((lat[:, None] - lat[None]) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    dist[~known] = np.inf
    dist[:, ~known] = np.inf
    np.fill_diagonal(dist, 0.0)
    count = lambda sigma: float((np.exp(-dist ** 2 / sigma ** 2) >= FLOOR).sum(1).mean())
    low, high = 1e-3, 1e3
    for _ in range(60):
        mid = math.sqrt(low * high)
        low, high = (mid, high) if count(mid) < DEGREE else (low, mid)
    sigma = high
    weight = np.exp(-dist ** 2 / sigma ** 2)
    weight[weight < FLOOR] = 0.0
    return weight.astype(np.float32), dict(sigma_km=sigma, mean_neighbours=count(sigma), no_position=int((~known).sum()))


def dataset_graph(district, year):
    adj = np.load(DATA / 'evoxxl' / district / 'graph' / ('%d_adj.npz' % year))['x'].astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    return adj, dict(mean_neighbours=float((adj > 0).sum(1).mean()))


def sensor_ids(district, year):
    with open(DATA / 'evoxxl' / 'sensor_metadata' / district / str(year) / 'sensor_metadata.csv', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['sensor_index']))
    return [r['node_id'].strip() for r in rows]


def period(district, year, graph, cut=0):
    old = year - 5
    bundle = np.load(REPO / 'results' / 'evost' / district / 'data' / 'bundles' / 'stae_more' / ('%s_%d.npz' % (district.upper(), year)), allow_pickle=True)
    lengths = json.loads(str(bundle['meta_json']))['split_lengths']
    train = np.load(DATA / 'evoxxl' / district / 'RawData' / ('%d.npz' % old))['x'][:lengths['train']].astype(np.float32)
    year_rows = np.load(DATA / 'evoxxl' / district / 'RawData' / ('%d.npz' % year))['x']
    start = lengths['train'] + lengths['val']
    test = bundle['raw_test'].astype(np.float32)
    assert np.array_equal(test, year_rows[start:start + lengths['test']]), 'the test rows of the bundle are not the rows of the year file'
    ids_old, ids_new = sensor_ids(district, old), [str(s) for s in bundle['sensor_ids']]
    assert len(ids_old) == train.shape[1] and ids_new == sensor_ids(district, year), 'sensor order'
    new = bundle['new_mask/y%d' % old].astype(bool)
    if graph == 'dataset':
        (adj_old, note_old), (adj_new, note_new) = dataset_graph(district, old), dataset_graph(district, year)
    else:
        (adj_old, note_old), (adj_new, note_new) = kernel_graph(positions(district, ids_old)), kernel_graph(positions(district, ids_new))
    assert adj_old.shape[0] == train.shape[1] and adj_new.shape[0] == test.shape[1]
    if cut:                                             # a check on a CPU: the first sensors only
        keep_new = np.r_[np.where(~new)[0][:cut], np.where(new)[0][:max(2, cut // 4)]]
        train, adj_old = train[:800, :cut], adj_old[:cut, :cut]
        test, adj_new, new = test[:200, keep_new], adj_new[np.ix_(keep_new, keep_new)], new[keep_new]
    return dict(train=train, test=test, adj_old=adj_old, adj_new=adj_new, new=new, old_year=old,
                note=dict(old=note_old, target=note_new, train_rows=int(train.shape[0]), train_sensors=int(train.shape[1]),
                          test_rows=int(test.shape[0]), test_sensors=int(test.shape[1]), new_sensors=int(new.sum())))


# ---------------------------------------------------------------- one training and its test

def run(opt):
    target = OUT / ('%s_%d' % (opt.district, opt.year)) / ('%s_s%d' % (opt.graph, opt.seed))
    if (target / 'completed.json').is_file() and not opt.cut:
        print('skip %s %d %s seed %d' % (opt.district, opt.year, opt.graph, opt.seed), flush=True)
        return 0
    sys.path.insert(0, str(UP))
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from experiments.inductive_epoch import shared_step
    from model.MoGERNN import Model
    from utils.evaluation import SlitPhyLoss

    began = time.time()
    p = period(opt.district, opt.year, opt.graph, opt.cut)
    print(json.dumps(p['note']), flush=True)
    raw = p['train'].copy()
    raw[raw <= 0] = np.nan
    mean, std = float(np.nanmean(raw)), float(np.nanstd(raw))
    scaled = ((raw - mean) / std)[..., None]

    class Windows(Dataset):
        def __init__(self, data, adj, step):
            self.data, self.adj, self.step = data, adj, step

        def get_adj_and_pos_mark(self):
            return self.adj, None

        def get_know_unknow_nodes(self):
            return list(range(self.data.shape[1])), [], [], []

        def inverse_transform(self, y):
            return y * std + mean

        def __len__(self):
            return (len(self.data) - 24) // self.step + 1

        def __getitem__(self, index):
            i = index * self.step
            return self.data[i:i + 12], self.data[i + 12:i + 24], np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)

    args = argparse.Namespace(device=opt.device, **ARGS)
    if opt.cut:
        args.max_epoch = 3
    random.seed(opt.seed)                                # pytorch_lightning.seed_everything of the release sets these three
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)
    batch_of = lambda nodes: max(2, min(256, int(256 * REFERENCE_NODES ** 2 / nodes ** 2)))
    workers = 0 if opt.cut else 8
    loaders = dict(train=DataLoader(Windows(scaled, p['adj_old'], 1), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=workers),
                   val=DataLoader(Windows(scaled, p['adj_old'], args.slide_step), batch_size=batch_of(scaled.shape[1]), shuffle=False, num_workers=workers))
    criterions = {'mse': nn.MSELoss(), 'split_phy_loss': SlitPhyLoss(features='q')}
    model = Model(args).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    target.mkdir(parents=True, exist_ok=True)
    best, best_epoch, wait, history = 1e10, -1, 0, []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.max_epoch + 1):           # the loop of experiments/train.py, with no test at each epoch
        t0, row = time.time(), dict(epoch=epoch)
        for mode in ('train', 'val'):
            model, metrics, _ = shared_step(model, loaders[mode], optimizer, criterions, args, mode, True, epoch)
            row[mode + '_mask'], row[mode + '_total'] = float(metrics[1]['mse']), float(metrics[0]['mse'])
        row['seconds'] = time.time() - t0
        history.append(row)
        if row['val_mask'] < best:
            best, best_epoch = row['val_mask'], epoch
            torch.save(model.state_dict(), target / 'best_val.pth')
        wait = 0 if (best_epoch == epoch or epoch < 20) else wait + 1
        print('epoch %d: val_mask %.5f best %.5f at %d, wait %d, %.0f s' % (epoch, row['val_mask'], best, best_epoch, wait, row['seconds']), flush=True)
        if wait == args.patience:
            break
    train_seconds = time.time() - began
    model.load_state_dict(torch.load(target / 'best_val.pth'))
    model.to(opt.device).eval()

    def forecast(rows, adj):
        """Forecasts of every window at stride 1, in the unit of the data; a value of zero or less is no input and no target."""
        x = rows.copy()
        x[x <= 0] = np.nan
        z = torch.from_numpy(np.nan_to_num((x - mean) / std, nan=0.0)[..., None])
        graph, count, out = torch.from_numpy(adj).float().to(opt.device), len(rows) - 23, []
        with torch.no_grad():
            for i in range(0, count, batch_of(rows.shape[1])):
                index = torch.arange(i, min(i + batch_of(rows.shape[1]), count))
                x_enc = torch.stack([z[j:j + 12] for j in index]).float().to(opt.device)
                out.append((model(graph, x_enc, None, None, None, None, 0) * std + mean).squeeze(-1).cpu().numpy())
        pred = np.concatenate(out)                                                    # [windows, 12, sensors]
        truth = np.stack([x[j + 12:j + 24] for j in range(count)])
        return pred, truth

    t0 = time.time()
    pred, truth = forecast(p['test'], p['adj_new'])
    valid, err = np.isfinite(truth), np.abs(pred - np.nan_to_num(truth))
    cohorts = dict(new=p['new'], old=~p['new'], all=np.ones_like(p['new']))
    count = pred.shape[0]
    spans = dict(all=slice(0, count), first=slice(0, count - 1), last=slice(1, count))    # the metric rows of EvoST hold one window fewer
    metrics = {}
    for span, s in spans.items():
        for cohort, mask in cohorts.items():
            v, e = valid[s][:, :, mask], err[s][:, :, mask]
            metrics['%s/%s' % (span, cohort)] = dict(windows=int(v.shape[0]), nodes=int(mask.sum()), valid_targets=int(v.sum()),
                                                      Avg_MAE=float(e[v].mean()), H3_MAE=float(e[:, 2][v[:, 2]].mean()),
                                                      H6_MAE=float(e[:, 5][v[:, 5]].mean()), H12_MAE=float(e[:, 11][v[:, 11]].mean()))
    np.savez_compressed(target / 'forecast_h12.npz', pred=pred[:, 11].astype(np.float32), new=p['new'])
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    done = dict(district=opt.district, year=opt.year, old_year=p['old_year'], graph=opt.graph, seed=opt.seed, cut=opt.cut, note=p['note'],
                best_val_mask=best, best_epoch=best_epoch, epochs=len(history), train_seconds=train_seconds, test_seconds=time.time() - t0,
                seconds_per_epoch=float(np.mean([h['seconds'] for h in history])), peak_gib=peak, mean=mean, std=std, metrics=metrics,
                history=history, upstream=upstream_commit(), host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), device=opt.device)
    with open(target / ('check.json' if opt.cut else 'completed.json'), 'w') as f:
        json.dump(done, f, indent=1)
    print('done %s %d %s seed %d: %d epochs, %.0f s, H12 MAE new %.3f old %.3f, peak %s GiB' % (
        opt.district, opt.year, opt.graph, opt.seed, len(history), time.time() - began, metrics['all/new']['H12_MAE'],
        metrics['all/old']['H12_MAE'], '%.1f' % peak if peak is not None else '-'), flush=True)
    return 0


# ---------------------------------------------------------------- the read

T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def welch(a, b):
    """Mean of a minus mean of b, with the two ends of the one-sided 95 % intervals (Welch)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1.0
    lo, hi = max(1, int(math.floor(df))), min(10, max(1, int(math.ceil(df))))
    t = T95[lo] + (T95[hi] - T95[lo]) * (df - lo) if hi > lo else T95[lo]             # linear between whole degrees of freedom
    diff = a.mean() - b.mean()
    return diff, diff - t * se, diff + t * se, df


def ours(district, year, seeds):
    """Uncalibrated and calibrated H12 MAE of each arm of the method study, test portion, by cohort."""
    out = {}
    for seed in seeds:
        path = REPO / 'results' / 'evost' / ('%s_%d' % (district, year)) / ('newsensor_method_s%d' % seed) / 'e3_metrics.jsonl'
        if not path.is_file():
            continue
        for line in open(path):
            r = json.loads(line)
            if r['portion'] == 'test':
                out.setdefault((r['arm'], r['cohort']), {})[seed] = (r['uncalibrated']['H12_MAE'], r['calibrated']['H12_MAE'], r['uncalibrated']['valid_targets'])
    return out


def read(opt):
    lines, table, verdicts = ['# The published bar at a sensor with zero history: MoGERNN against the identity from static data', '',
                              'Measure: MAE at horizon 12 in vehicles per 5 minutes, test portion of the target year. MoGERNN: its released model '
                              'and epoch function, trained on the first rows of the year 5 years before, with no new training (seeds %s). '
                              'Ours: the arms of the method study on the checkpoint of that older year (evaluation seeds %s). '
                              'The line reads the uncalibrated pair. An interval end is that of the one-sided 95 %% Welch interval.'
                              % (' '.join(map(str, opt.seeds)), ' '.join(map(str, opt.eval_seeds))), ''], {}, {}
    for x in opt.periods:
        d, year = x.split(':')[0], int(x.split(':')[1])
        runs = {}
        for g in ('dataset', 'kernel'):
            for s in opt.seeds:
                path = OUT / ('%s_%d' % (d, year)) / ('%s_s%d' % (g, s)) / 'completed.json'
                if path.is_file():
                    runs.setdefault(g, {})[s] = json.load(open(path))
        if not runs:
            continue
        mine = ours(d, year, opt.eval_seeds)
        stat = mine.get(('c0_stat', 'new'), {})
        full = [g for g in runs if len(runs[g]) == len(opt.seeds)]
        val = {g: float(np.mean([r['best_val_mask'] for r in runs[g].values()])) for g in runs}
        chosen = min(full or runs, key=lambda g: val[g])
        target_count = next(iter(stat.values()))[2] if stat else None
        any_run = next(iter(runs[chosen].values()))
        span = next((k for k in ('all', 'first', 'last') if any_run['metrics'][k + '/new']['valid_targets'] == target_count), 'all')
        lines += ['## %s (%d new sensors)' % (x, any_run['note']['new_sensors']), '']
        lines += ['Windows: `%s` (%d windows; valid targets at the new sensors %d, EvoST %s).' % (
            span, any_run['metrics'][span + '/new']['windows'], any_run['metrics'][span + '/new']['valid_targets'], target_count), '']
        lines += ['| MoGERNN, graph | Seeds | Masked validation MSE | Epochs | Time of one training (s) | Peak (GiB) | H12 MAE, new sensors (seed SD) | H12 MAE, established sensors |', '|---|---|---|---|---|---|---|---|']
        for g in runs:
            r = list(runs[g].values())
            new, old = [q['metrics'][span + '/new']['H12_MAE'] for q in r], [q['metrics'][span + '/old']['H12_MAE'] for q in r]
            lines.append('| %s%s (%.1f neighbours) | %d | %.4f | %.0f | %.0f | %s | %.3f (%.3f) | %.3f |' % (
                g, ' **(the bar)**' if g == chosen else '', r[0]['note']['target']['mean_neighbours'], len(r), val[g], np.mean([q['epochs'] for q in r]),
                np.mean([q['train_seconds'] for q in r]), '%.1f' % max(q['peak_gib'] or 0 for q in r), np.mean(new), np.std(new, ddof=1) if len(new) > 1 else 0.0, np.mean(old)))
        lines += ['', '| Ours, arm | Seeds | H12 MAE uncalibrated, new sensors (seed SD) | calibrated | H12 MAE uncalibrated, established sensors |', '|---|---|---|---|---|']
        for arm in ('same', 'stale5o', 'c0_mean', 'c0_geo0', 'c0_stat', 'c64_prof0'):
            n, o = mine.get((arm, 'new'), {}), mine.get((arm, 'old'), {})
            if n:
                u = [v[0] for v in n.values()]
                lines.append('| `%s` | %d | %.3f (%.3f) | %.3f | %s |' % (arm, len(u), np.mean(u), np.std(u, ddof=1) if len(u) > 1 else 0.0, np.mean([v[1] for v in n.values()]),
                                                                  '%.3f' % np.mean([v[0] for v in o.values()]) if o else '-'))
        bar = [q['metrics'][span + '/new']['H12_MAE'] for q in runs[chosen].values()]
        entry = dict(chosen=chosen, span=span, validation=val, bar=bar, c0_stat=[v[0] for v in stat.values()])
        if len(bar) > 1 and len(stat) > 1:
            diff, low, high, df = welch(bar, [v[0] for v in stat.values()])
            verdict = 'pass' if low > 0 else ('MoGERNN is at or below `c0_stat`' if high <= 0 else 'level')
            entry.update(difference=diff, low=low, high=high, df=df, verdict=verdict)
            verdicts[x] = verdict
            lines += ['', 'MoGERNN minus `c0_stat`, uncalibrated: %.3f (interval ends %.3f and %.3f; %.1f degrees of freedom). Line Z-d: **%s**.' % (diff, low, high, df, verdict)]
        table[x] = entry
        lines.append('')
    done = sorted((OUT / 'metrla').glob('s*/completed.json')) if (OUT / 'metrla').is_dir() else []
    for path in done:
        r = json.load(open(path))
        lines += ['## Reproduction at METR-LA (seed %d, %.0f s)' % (r['seed'], r['wall_seconds']), '', 'The paper gives MAE 4.04 at the 20 added sensors (mean of the horizons, Table 5). Lines of the release:', '']
        lines += ['    ' + l for l in r['lines'][-4:]] + ['']
    passed = sum(v == 'pass' for v in verdicts.values())
    below = sum(v.startswith('MoGERNN') for v in verdicts.values())
    lines += ['## Line', '', '- Z-d: `c0_stat` is below MoGERNN at %d of %d periods; MoGERNN is at or below `c0_stat` at %d; level at %d.' % (
        passed, len(verdicts), below, len(verdicts) - passed - below)]
    out = REPO / 'results' / 'newsensor' / 'compare'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bar.md').write_text('\n'.join(lines) + '\n')
    with open(out / 'bar.json', 'w') as f:
        json.dump(dict(periods=table, verdicts=verdicts), f, indent=1)
    print('\n'.join(lines), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('metrla')
    p.add_argument('--seed', type=int, default=32)
    p = sub.add_parser('run')
    p.add_argument('--district', required=True)
    p.add_argument('--year', type=int, required=True)
    p.add_argument('--graph', choices=('dataset', 'kernel'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cut', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p = sub.add_parser('read')
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    p.add_argument('--seeds', type=int, nargs='+', default=[32, 33, 34])
    p.add_argument('--eval-seeds', type=int, nargs='+', default=[54, 55, 56, 57, 58])
    opt = ap.parse_args()
    sys.exit(dict(metrla=metrla, run=run, read=read)[opt.mode](opt))


if __name__ == '__main__':
    main()
