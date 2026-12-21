"""Traffic cities as tasks of AgentNAS, under the protocol of BasicTS (Survey/experiments/llmsearch-plan.md).

    python pilot/agentnas_traffic.py prepare --basicts $NAS_ROOT/BasicTS --city pems08 --out results/agentnas/pems08_in12_out12/data

A task has 12 input steps of (flow, time of day, day of week) at every sensor and 12 output steps of flow.  The split
is that of BasicTS in time steps (6:2:2, no window across two parts).  The flow is standardised with the mean and the
deviation of the first 60 % of the steps.  The loss and the metric are the masked MAE in the raw unit: a raw flow of 0
is an absent record.  The road graph is not in the task, because an architecture of AgentNAS has one input tensor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

STEPS_IN, STEPS_OUT = 12, 12
CITIES = {
    "pems08": {"folder": "PEMS08", "sensors": 170, "sota": 13.46, "place": "district 8 of the California freeway network"},
}
README = """# {name}: traffic flow forecasting

**Task Type:** Spatio-temporal forecasting (a multivariate time series on a sensor network)
**Domain:** Road traffic. Loop detectors at {sensors} sensors of {place} count the vehicles, one record every 5 minutes.
**Problem:** Dense regression. From the last 12 steps (1 hour) at all sensors, predict the flow of the next 12 steps (1 hour) at all sensors.
**Metric:** Masked MAE in vehicles per 5 minutes, mean over the 12 output steps and all sensors (lower is better)

## Data Format

- `train.npy`: float32, shape ({train}, {sensors}, 3). The first 60 % of the time steps.
- `valid.npy`: float32, shape ({valid}, {sensors}, 3). The next 20 % of the time steps.
- `scaler.json`: the mean and the standard deviation of the flow over the training steps.

(The last 20 % of the time steps are the held-out test part. It is not accessible from this directory.)

The axes are (time step, sensor, feature). The steps are consecutive, 5 minutes apart. The features are:

| Index | Feature | Values |
|-------|---------|--------|
| 0 | traffic flow, raw | vehicles per 5 minutes; 0 marks an absent record |
| 1 | time of day | step of the day / 288, in [0, 1) |
| 2 | day of week | day index / 7, in [0, 1) |

No road graph is given. The order of the sensors on the sensor axis is fixed.

## Loading

```python
import json
import numpy as np

train = np.load('train.npy')   # ({train}, {sensors}, 3)
valid = np.load('valid.npy')   # ({valid}, {sensors}, 3)
scaler = json.load(open('scaler.json'))   # {{"mean": ..., "std": ...}}
```

## Preprocessing (benchmark convention)

- A sample is a window of 24 consecutive steps inside one part: 12 input steps, then 12 target steps.
- Model input: shape (12, {sensors}, 3). Feature 0 is the flow standardised with the training mean and standard deviation; features 1 and 2 are as in the files.
- Model output: shape (12, {sensors}), the flow of the next 12 steps in the same standardised unit.
- The targets with a raw flow of 0 are left out of the loss and of the metric.
- Before a training, the harness checks an architecture with a random normal tensor of the input shape. An architecture that makes an index from feature 1 or 2 must clamp the index to its valid range.

## Splits (in this directory)

- Training: {train_windows} windows from `train.npy`
- Validation: {valid_windows} windows from `valid.npy`

Loss: masked MAE.
"""


class Windows(Dataset):
    def __init__(self, parts):
        self.parts = [torch.from_numpy(p) for p in parts]
        self.ends = np.cumsum([len(p) - STEPS_IN - STEPS_OUT + 1 for p in self.parts])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        k = int(np.searchsorted(self.ends, index, side="right"))
        i = index - (int(self.ends[k - 1]) if k else 0)
        part = self.parts[k]
        return part[i:i + STEPS_IN], part[i + STEPS_IN:i + STEPS_IN + STEPS_OUT, :, 0]


class MaskedMAE(torch.nn.Module):
    def __init__(self, null, scale):
        super().__init__()
        self.null, self.scale = null, scale

    def forward(self, pred, target):
        mask = (target - self.null).abs() > 1e-4
        return ((pred - target).abs() * mask).sum() / mask.sum().clamp(min=1) * self.scale


def city_benchmark(city):
    from agentnas.benchmarks.base import BaseBenchmark
    from agentnas.benchmarks.registry import register_benchmark

    spec = CITIES[city]

    @register_benchmark(city)
    class City(BaseBenchmark):
        loss_name = "masked_mae"
        metric_name = "mae"
        sota_metric = spec["sota"]
        sota_description = f"Published SOTA test MAE = {spec['sota']} vehicles per 5 minutes"
        data_subdir = city
        explorer_allowed_files = ("train.npy", "valid.npy", "scaler.json")

        def __init__(self, data_root):
            super().__init__(data_root, city)
            self._dir = Path(data_root) / city
            self._cache = {}

        def _scaler(self):
            if "scaler" not in self._cache:
                self._cache["scaler"] = json.loads((self._dir / "scaler.json").read_text())
            return self._cache["scaler"]

        def _part(self, name):
            if name not in self._cache:
                scaler, x = self._scaler(), np.load(self._dir / f"{name}.npy").astype(np.float32)
                x[..., 0] = (x[..., 0] - np.float32(scaler["mean"])) / np.float32(scaler["std"])
                self._cache[name] = x
            return self._cache[name]

        def _loss(self):
            scaler = self._scaler()
            null = float((np.float32(0) - np.float32(scaler["mean"])) / np.float32(scaler["std"]))
            return MaskedMAE(null, float(scaler["std"]))

        def _loader(self, names, batch_size, num_workers, shuffle):
            return DataLoader(Windows([self._part(n) for n in names]), batch_size=batch_size, shuffle=shuffle,
                              num_workers=num_workers, pin_memory=True)

        def get_search_loaders(self, batch_size, num_workers=4):
            return (self._loader(["train"], batch_size, num_workers, True),
                    self._loader(["valid"], batch_size, num_workers, False))

        def get_final_loaders(self, batch_size, num_workers=4):
            return (self._loader(["train", "valid"], batch_size, num_workers, True),
                    self._loader(["test"], batch_size, num_workers, False))

        def loss_fn(self):
            return self._loss()

        def compute_metric(self, all_preds, all_targets, all_extras=None):
            return float(self._loss()(torch.cat(all_preds).float(), torch.cat(all_targets).float()))

        def input_shape(self):
            return (STEPS_IN, spec["sensors"], 3)

        def output_spec(self):
            return {"output_shape": (STEPS_OUT, spec["sensors"])}

        def explorer_readme(self):
            sizes = {n: len(np.load(self._dir / f"{n}.npy", mmap_mode="r")) for n in ("train", "valid")}
            return README.format(name=spec["folder"], sensors=spec["sensors"], place=spec["place"], train=sizes["train"],
                                 valid=sizes["valid"], train_windows=sizes["train"] - STEPS_IN - STEPS_OUT + 1,
                                 valid_windows=sizes["valid"] - STEPS_IN - STEPS_OUT + 1)

    return City


def prepare(basicts, city, out):
    folder = Path(basicts) / "datasets" / CITIES[city]["folder"]
    desc = json.loads((folder / "desc.json").read_text())
    ratio = desc["regular_settings"]["TRAIN_VAL_TEST_RATIO"]
    data = np.memmap(folder / "data.dat", dtype="float32", mode="r", shape=tuple(desc["shape"]))
    steps = len(data)
    valid_len, test_len = int(steps * ratio[1]), int(steps * ratio[2])
    train_len = steps - valid_len - test_len
    flow = data[:int(steps * ratio[0]), :, 0]
    target = Path(out) / city
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "train.npy", np.asarray(data[:train_len]))
    np.save(target / "valid.npy", np.asarray(data[train_len:train_len + valid_len]))
    np.save(target / "test.npy", np.asarray(data[train_len + valid_len:]))
    (target / "scaler.json").write_text(json.dumps({"mean": float(np.mean(flow)), "std": float(np.std(flow))}))
    print(f"{city}: train {train_len} valid {valid_len} test {test_len} steps, sensors {data.shape[1]}, "
          f"scaler {(target / 'scaler.json').read_text()} -> {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--basicts", required=True)
    parser.add_argument("--city", required=True, choices=sorted(CITIES))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prepare(args.basicts, args.city, args.out)
else:
    for _city in CITIES:
        city_benchmark(_city)
