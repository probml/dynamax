"""Sample the benchmark's datasets with lindermanlab/ssm, from the models of ssm's two SLDS notebooks."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def path(name, num_timesteps):
    return os.path.join(HERE, "..", "..", "scratch_data", f"{name}_T{num_timesteps}.npz")


SEQUENCE_LENGTH = {"slds": 1000, "rslds": 10000}
SIZES = {"slds": [1000, 10000, 100000, 1000000, 10000000], "rslds": [10000, 100000, 1000000, 10000000]}


def sample(model, name, num_timesteps):
    length = SEQUENCE_LENGTH[name]
    assert num_timesteps % length == 0, f"num_timesteps must be a multiple of {length} for {name}"
    zs, xs, ys = zip(*(model.sample(length) for _ in range(num_timesteps // length)))
    for i, x in enumerate(xs):
        assert name != "rslds" or np.abs(x).max() < 15, f"sequence {i} left the track: max|x| = {np.abs(x).max():.2f}"
    return np.concatenate(zs), np.concatenate(xs), np.stack(ys)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "..", "..", "dynamax", "slds", "fixtures"))
    from export_ssm_fixtures import NOTEBOOKS, natural_params
    for name, sizes in SIZES.items():
        for num_timesteps in sizes:
            model = NOTEBOOKS[name][0]()[0]
            z, x, y = sample(model, name, num_timesteps)
            out = {"y": np.asarray(y, dtype=np.float64), "z": np.asarray(z), "x": np.asarray(x, dtype=np.float64),
                   **{f"true/{k}": np.asarray(v) for k, v in natural_params(model).items()}}
            os.makedirs(os.path.dirname(path(name, num_timesteps)), exist_ok=True)
            np.savez(path(name, num_timesteps), **{f"recovery/{name}/{k}": v for k, v in out.items()})
            print(path(name, num_timesteps), y.shape, "finite:", bool(np.isfinite(y).all()),
                  "max|x|:", float(np.abs(x).max()), "states:", np.bincount(np.asarray(z)).tolist())
