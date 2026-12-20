import json
import time
import zipfile
from pathlib import Path

import numpy as np

PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BLOCK_SEGMENTS = 1024


def segment_blocks(npz_path):
    with zipfile.ZipFile(npz_path) as archive, archive.open('targets.npy') as f:
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran_order, dtype = read_header(f)
        if not fortran_order or len(shape) != 2:
            raise ValueError(f'targets.npy of {npz_path} is not a Fortran-order 2-D array')
        for start in range(0, shape[1], BLOCK_SEGMENTS):
            count = min(BLOCK_SEGMENTS, shape[1] - start)
            yield start, np.frombuffer(f.read(count * shape[0] * dtype.itemsize), dtype).reshape(count, shape[0]).T


def descriptors(npz_path):
    data = np.load(npz_path)
    names = data['spatial_node_feature_names'].tolist()
    numerical = set(data['num_feature_names'].tolist())
    categorical = set(data['cat_feature_names'].tolist())
    kept = [n for n in names if n not in categorical]
    static = data['spatial_node_features'][0][:, [names.index(n) for n in kept]].astype(np.float64)
    for col, name in enumerate(kept):
        if name in numerical:
            sd = np.nanstd(static[:, col])
            static[:, col] = (static[:, col] - np.nanmean(static[:, col])) / (sd if sd > 0 else 1.0)
    static = np.nan_to_num(static)
    train_rows = data['train_timestamps']
    hour_of_row = np.eye(24)[(data['unix_timestamps'][train_rows] // 3600) % 24]
    nodes = static.shape[0]
    total, squares, observed = np.zeros(nodes), np.zeros(nodes), np.zeros(nodes)
    hour_total, hour_observed = np.zeros((24, nodes)), np.zeros((24, nodes))
    for start, block in segment_blocks(npz_path):
        segments = slice(start, start + block.shape[1])
        observed_now = ~np.isnan(block[train_rows])
        values = np.where(observed_now, block[train_rows], 0.0)
        total[segments] = values.sum(0)
        squares[segments] = (values ** 2).sum(0)
        observed[segments] = observed_now.sum(0)
        hour_total[:, segments] = hour_of_row.T @ values
        hour_observed[:, segments] = hour_of_row.T @ observed_now
    mean = total / np.maximum(observed, 1)
    sd = np.sqrt(np.maximum(squares / np.maximum(observed, 1) - mean ** 2, 0))
    hourly = np.where(hour_observed > 0, hour_total / np.maximum(hour_observed, 1), mean)
    profile = (hourly / np.where(mean > 0, mean, 1.0)).T
    stats = np.stack([mean, sd, 1 - observed / len(train_rows)], axis=1)
    return static, stats, profile, kept


def city_shift(source_profile, target_profile):
    source_mean, target_mean = source_profile.mean(0), target_profile.mean(0)
    return max(range(24), key=lambda k: np.corrcoef(source_mean, np.roll(target_mean, -k))[0, 1])


def ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def fit_map(x, y, seed=0):
    mean_x, sd_x = x.mean(0), x.std(0)
    sd_x[sd_x == 0] = 1.0
    xs, mean_y = (x - mean_x) / sd_x, y.mean(0)
    centered = y - mean_y
    folds = np.random.default_rng(seed).permutation(len(x)) % 5
    scores = {}
    for c in PENALTIES:
        error = 0.0
        for k in range(5):
            fit, held = folds != k, folds == k
            error += ((xs[held] @ ridge(xs[fit], centered[fit], c * fit.sum()) - centered[held]) ** 2).sum()
        scores[c] = 1 - error / (centered ** 2).sum()
    best = max(scores, key=scores.get)
    weights = ridge(xs, centered, best * len(x))
    return lambda z: ((z - mean_x) / sd_x) @ weights + mean_y, best, scores


def map_embeddings(source_npz, target_npz, source_embeddings, out_dir, shuffle_seed=None):
    t0 = time.perf_counter()
    static_s, stats_s, profile_s, names_s = descriptors(source_npz)
    t1 = time.perf_counter()
    static_t, stats_t, profile_t, names_t = descriptors(target_npz)
    if names_t != names_s:
        raise ValueError('the two cities have different spatial features')
    shift = city_shift(profile_s, profile_t)
    profile_t = np.roll(profile_t, -shift, axis=1)
    t2 = time.perf_counter()
    predict, penalty, scores = fit_map(np.hstack([static_s, stats_s, profile_s]), source_embeddings.astype(np.float64))
    t3 = time.perf_counter()
    embeddings = predict(np.hstack([static_t, stats_t, profile_t])).astype(np.float32)
    if shuffle_seed is not None:
        embeddings = embeddings[np.random.default_rng(shuffle_seed).permutation(len(embeddings))]
    t4 = time.perf_counter()
    record = {'source_npz': str(source_npz), 'target_npz': str(target_npz),
              'descriptor_width': static_s.shape[1] + stats_s.shape[1] + profile_s.shape[1],
              'shift_hours': int(shift), 'penalty_per_segment': penalty, 'cv_r2': {str(c): s for c, s in scores.items()},
              'embedding_sd_source': float(source_embeddings.std()), 'embedding_sd_mapped': float(embeddings.std()),
              'embedding_sd_mapped_of_mean': float(embeddings.mean(0).std()),
              'embedding_sd_mapped_within': float((embeddings - embeddings.mean(0)).std()), 'shuffle_seed': shuffle_seed,
              'seconds_source': (t1 - t0) + (t3 - t2), 'seconds_at_city': (t2 - t1) + (t4 - t3)}
    (Path(out_dir) / 'map.json').write_text(json.dumps(record, indent=1) + '\n')
    return embeddings, record
