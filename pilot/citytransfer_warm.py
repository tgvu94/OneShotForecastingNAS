import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.getcwd())
import run_single_experiment as rse  # noqa: E402

EMBEDDINGS = 'features_preparator.node_embeddings.weight'


def train_from(init_path, train):
    state = torch.load(init_path, map_location='cpu', weights_only=True)['model_state']
    source = {k: v for k, v in state.items() if k != EMBEDDINGS}

    def train_with_source_weights(model, *args, state_handler, **kwargs):
        # A resumed run gets its weights from state.pt inside train(), so the source acts at the first start only.
        if not Path(state_handler.checkpoint_file_path).exists():
            target = model.state_dict()
            missing = set(target) - set(source) - {EMBEDDINGS}
            unknown = set(source) - set(target)
            reshaped = {k for k in set(source) & set(target) if source[k].shape != target[k].shape}
            if missing or unknown or reshaped:
                raise ValueError(f'source weights do not fit: missing {sorted(missing)}, unknown {sorted(unknown)}, '
                                 f'reshaped {sorted(reshaped)}')
            model.load_state_dict(source, strict=False)
            print(f'warm start from {init_path}: {len(source)} tensors, {sum(v.numel() for v in source.values())} '
                  f'weights; {EMBEDDINGS} keeps its own initial value ({target[EMBEDDINGS].numel()} weights)', flush=True)
        return train(model, *args, state_handler=state_handler, **kwargs)

    return train_with_source_weights


if __name__ == '__main__':
    init_path, separator, *release_args = sys.argv[1:]
    if separator != '--':
        sys.exit('usage: citytransfer_warm.py INIT -- <arguments of run_single_experiment.py>')
    sys.argv = ['run_single_experiment.py', *release_args]
    rse.train = train_from(init_path, rse.train)
    rse.main()
