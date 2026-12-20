import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
import run_single_experiment as rse  # noqa: E402
from citytransfer_map import map_embeddings  # noqa: E402

EMBEDDINGS = 'features_preparator.node_embeddings.weight'
INPUT = 'input_linear.weight'


def encoded_spatial_names(dataset_name):
    data = np.load(Path('data') / f'{dataset_name}.npz')
    names = data['spatial_node_feature_names'].tolist()
    categorical = set(data['cat_feature_names'].tolist())
    features = data['spatial_node_features'][0]
    encoded, one_hot = [], set()
    for i, name in enumerate(names):
        columns = [f'{name}_{v}' for v in np.unique(features[:, i])] if name in categorical else [name]
        encoded += columns
        one_hot.update(columns if name in categorical else [])
    return encoded, one_hot


def input_column_map(source_dataset, dataset, source_width, target_width):
    target_names, _ = encoded_spatial_names(dataset.name)
    if target_names != list(dataset.spatial_feature_names):
        raise ValueError('the replica of the spatial feature names differs from the names of the release')
    source_names, one_hot = encoded_spatial_names(source_dataset)
    start = (dataset.past_targets_features_dim * (1 + bool(dataset.add_nan_indicators_to_targets_for_features))
             + dataset.temporal_features.shape[-1])
    tail = source_width - start - len(source_names)
    if target_width - start - len(target_names) != tail:
        raise ValueError('the input layers differ outside the block of the spatial features')
    # A categorical code is not shown to mean the same value at both cities, so its one-hot columns keep their own start.
    moved = [(source_names.index(n), target_names.index(n)) for n in source_names if n in target_names and n not in one_hot]
    columns = list(range(start)) + [start + i for i, _ in moved] + list(range(source_width - tail, source_width))
    targets = list(range(start)) + [start + j for _, j in moved] + list(range(target_width - tail, target_width))
    return columns, targets


def train_from(init_path, train, use_map=''):
    state = torch.load(init_path, map_location='cpu', weights_only=True)['model_state']
    source = {k: v for k, v in state.items() if k != EMBEDDINGS}
    source_dataset = yaml.safe_load((Path(init_path).parents[1] / 'args.yaml').read_text())['dataset']

    def train_with_source_weights(model, *args, dataset, state_handler, **kwargs):
        # A resumed run gets its weights from state.pt inside train(), so the source acts at the first start only.
        if not Path(state_handler.checkpoint_file_path).exists():
            target = model.state_dict()
            missing = set(target) - set(source) - {EMBEDDINGS}
            unknown = set(source) - set(target)
            reshaped = {k for k in set(source) & set(target) if source[k].shape != target[k].shape}
            if missing or unknown or reshaped - {INPUT}:
                raise ValueError(f'source weights do not fit: missing {sorted(missing)}, unknown {sorted(unknown)}, '
                                 f'reshaped {sorted(reshaped)}')
            weights = {k: v for k, v in source.items() if k not in reshaped}
            note, columns = '', []
            if INPUT in reshaped:
                columns, targets = input_column_map(source_dataset, dataset, source[INPUT].shape[1], target[INPUT].shape[1])
                merged = target[INPUT].clone()
                merged[:, targets] = source[INPUT][:, columns]
                weights[INPUT] = merged
                note = (f'; {INPUT}: {len(columns)} of {target[INPUT].shape[1]} input columns from the source, '
                        f'the other {target[INPUT].shape[1] - len(columns)} keep their own initial value')
            if use_map == 'zero':
                weights[EMBEDDINGS] = torch.zeros_like(target[EMBEDDINGS])
            elif use_map:
                embeddings, record = map_embeddings(Path('data') / f'{source_dataset}.npz', Path('data') / f'{dataset.name}.npz',
                                                    state[EMBEDDINGS].numpy(), state_handler.checkpoint_dir,
                                                    shuffle_seed=0 if use_map == 'shuffle' else None)
                if embeddings.shape != tuple(target[EMBEDDINGS].shape):
                    raise ValueError(f'mapped embeddings {embeddings.shape} do not fit {tuple(target[EMBEDDINGS].shape)}')
                weights[EMBEDDINGS] = torch.from_numpy(embeddings)
                print(f'mapped embeddings: {record}', flush=True)
            model.load_state_dict(weights, strict=False)
            from_source = sum(v.numel() for k, v in weights.items() if k != INPUT)
            from_source += weights[INPUT].shape[0] * len(columns) if INPUT in reshaped else 0
            print(f'warm start from {init_path} ({source_dataset}): {len(weights)} tensors, '
                  f'{from_source} weights from the source{note}; '
                  f'{EMBEDDINGS}: {"keeps its own initial value" if not use_map else "zero" if use_map == "zero" else "from the map, rows permuted" if use_map == "shuffle" else "from the map"} '
                  f'({target[EMBEDDINGS].numel()} weights)', flush=True)
        return train(model, *args, dataset=dataset, state_handler=state_handler, **kwargs)

    return train_with_source_weights


if __name__ == '__main__':
    init_path, separator, *release_args = sys.argv[1:]
    if separator != '--':
        sys.exit('usage: citytransfer_warm.py INIT -- <arguments of run_single_experiment.py>')
    sys.argv = ['run_single_experiment.py', *release_args]
    use_map = os.environ.get('MAP', '0')
    if use_map not in ('0', '1', 'shuffle', 'zero'):
        sys.exit(f'MAP must be 0, 1, shuffle or zero, not {use_map}')
    rse.train = train_from(init_path, rse.train, use_map='' if use_map == '0' else use_map)
    rse.main()
