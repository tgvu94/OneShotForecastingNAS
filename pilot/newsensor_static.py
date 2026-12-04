"""The static data of each sensor of a bundle, from the metadata snapshots of the public dataset (Survey/experiments/
newsensor-plan.md, Section 4.2, part 1).  No GPU.

  python -m pilot.newsensor_static --snapshots DIR [--periods pems06:2020 ...]

DIR holds d<district>/d<district>_text_meta_<year>_<month>_<day>.txt (tab-separated; fields ID, Fwy, Dir, County, Abs_PM,
Latitude, Longitude, Length, Type, Lanes).  Rule against look-ahead: a sensor reads the latest snapshot that is dated
before the target year.  A sensor that this snapshot does not hold reads the first snapshot of the target year that
holds it (the snapshot of its installation); the file records which rule each sensor used.

Writes results/evost/<district>/data/bundles/static/<DATASET>_<year>.npz beside the model bundles:
  sensor_ids [n]; found [n] bool; first_seen [n] bool (the second rule); snapshot [n] the name of the file that was read
  lat, lon, abs_pm, length, lanes [n] float64 (NaN = not given); fwy, dir, type, county [n] str
"""
import argparse
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
NUM = dict(lat='Latitude', lon='Longitude', abs_pm='Abs_PM', length='Length', lanes='Lanes')
CAT = dict(fwy='Fwy', dir='Dir', type='Type', county='County')


def read(path):
    with open(path, newline='', encoding='latin-1') as f:
        return {row['ID'].strip(): row for row in csv.DictReader(f, delimiter='\t') if row.get('ID')}


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float('nan')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snapshots', required=True)
    p.add_argument('--periods', nargs='+', default=['pems06:2020', 'pems06:2025', 'pems03:2020', 'pems03:2025'])
    opt = p.parse_args()
    for x in opt.periods:
        d, year = x.split(':')[0], int(x.split(':')[1])
        bundles = REPO / 'results' / 'evost' / d / 'data' / 'bundles'
        name = '%s_%d.npz' % (d.upper(), year)
        ids = [str(s) for s in np.load(bundles / 'stae' / name, allow_pickle=True)['sensor_ids']]
        folder = Path(opt.snapshots) / ('d' + d[-2:])
        files = sorted(folder.glob('d%s_text_meta_*.txt' % d[-2:]))
        stamp = lambda f: tuple(int(v) for v in f.stem.split('_')[-3:])
        before = [f for f in files if stamp(f) < (year, 1, 1)]
        inside = [f for f in files if stamp(f)[0] == year]
        assert before, 'no snapshot before %d in %s' % (year, folder)
        base = read(before[-1])
        row, source, first = {}, {}, set()
        for s in ids:
            if s in base:
                row[s], source[s] = base[s], before[-1].name
        missing = [s for s in ids if s not in row]
        for f in inside:
            if not missing:
                break
            table = read(f)
            for s in list(missing):
                if s in table:
                    row[s], source[s] = table[s], f.name
                    first.add(s)
                    missing.remove(s)
        out = dict(sensor_ids=np.array(ids), found=np.array([s in row for s in ids]), first_seen=np.array([s in first for s in ids]),
                   snapshot=np.array([source.get(s, '') for s in ids]))
        for k, field in NUM.items():
            out[k] = np.array([number(row[s][field]) if s in row else float('nan') for s in ids])
        for k, field in CAT.items():
            out[k] = np.array([(row[s][field] or '').strip() if s in row else '' for s in ids])
        (bundles / 'static').mkdir(exist_ok=True)
        np.savez(bundles / 'static' / name, **out)
        print('%s: %d sensors, %d found (%d by the first snapshot that holds them), base %s; types %s; freeways %d; lanes given %d, length given %d' % (
            x, len(ids), int(out['found'].sum()), len(first), before[-1].name, dict(zip(*np.unique(out['type'], return_counts=True))),
            len(set(out['fwy'])), int(np.isfinite(out['lanes']).sum()), int(np.isfinite(out['length']).sum())), flush=True)


if __name__ == '__main__':
    main()
