"""Time and score dynamax's fits of the benchmark's datasets, on CPU or GPU."""
import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
parser.add_argument("--model", choices=["slds", "rslds"], help="fit only this model's datasets (default: both)")
parser.add_argument("--name", help="the machine's name, to go into the results files' names (default: none)")
ARGS = parser.parse_args()
DEVICE = ARGS.device
PREFIX = f"{DEVICE}_{ARGS.name}" if ARGS.name else DEVICE
os.environ["JAX_PLATFORMS"] = {"cpu": "cpu", "gpu": "cuda"}[DEVICE]   # read when jax is imported

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from dynamax.slds.ssm_recovery_test import MODELS, natural_params, recovery

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_data import SIZES, path

NUM_ITERS = 100


def results(name):
    return os.path.join(HERE, "results", f"{PREFIX}_dynamax_{name}.jsonl")


def timed(fn):
    start = time.perf_counter()
    out = jax.block_until_ready(fn())
    return out, time.perf_counter() - start


def bench(name, num_timesteps, num_iters=NUM_ITERS):
    jax.clear_caches()   # so the fit compiles in full each time
    saved = np.load(path(name, num_timesteps))
    emissions = jnp.asarray(saved[f"recovery/{name}/y"])
    model = MODELS[name]()
    key = jr.PRNGKey(4)

    init = jax.jit(model.initialize, static_argnames=("method",))
    init_exe, init_compile = timed(lambda: init.lower(key, method="pca_arhmm", emissions=emissions).compile())
    (params, props), init_run = timed(lambda: init_exe(key, emissions=emissions))

    fit = jax.jit(model.fit_em, static_argnames=("num_iters", "verbose", "return_posterior"))
    fit_exe, fit_compile = timed(lambda: fit.lower(params, props, emissions, num_iters=num_iters, verbose=False,
                                                   return_posterior=True).compile())
    (fitted, _, posterior), fit_run = timed(lambda: fit_exe(params, props, emissions))

    z_hat = jax.vmap(lambda y, q: model.most_likely_states(fitted, y, q))(emissions, posterior)
    x_hat = np.asarray(posterior.continuous.smoothed_means)
    scores = recovery(name, natural_params(fitted), x_hat.reshape(-1, x_hat.shape[-1]),
                      np.asarray(z_hat).reshape(-1), saved)

    row = {"library": "dynamax", "dataset": name, "num_timesteps": num_timesteps, "num_iters": num_iters,
           "init_compile_s": init_compile, "init_s": init_run, "fit_compile_s": fit_compile, "fit_s": fit_run,
           "recovery": scores}
    if DEVICE == "gpu":
        row["gpu"] = jax.devices()[0].device_kind
    return row


if __name__ == "__main__":
    names = [ARGS.model] if ARGS.model else list(SIZES)
    for name in names:
        open(results(name), "w").close()
    grid = sorted((T, name) for name in names for T in SIZES[name])
    num_timesteps, name = grid[0]
    bench(name, num_timesteps, num_iters=2)   # not saved: pays the node's one-time setup price
    for num_timesteps, name in grid:
        try:
            row = bench(name, num_timesteps)
        except Exception as error:
            print(f"dynamax {name:6s} T={num_timesteps:<8d} FAILED: {type(error).__name__}: {str(error)[:300]}",
                  flush=True)
            continue
        with open(results(name), "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"dynamax {name:6s} T={num_timesteps:<8d} init {row['init_s']:7.2f}s  fit {row['fit_s']:8.2f}s  "
              f"discrete state recovery {row['recovery']['discrete state recovery']:.3f}", flush=True)
