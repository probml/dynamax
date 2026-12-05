We benchmark SLDS and rSLDS fitting in Dynamax against [`lindermanlab/ssm`](https://github.com/lindermanlab/ssm): speed, and recovery of the true states and parameters.

To reproduce the results, run the following from the repository root on each machine, with its name passed as `--name` (shown for the EPYC 8224P and the H200):

```bash
# environment with Dynamax and ssm (the same one as dynamax/slds/fixtures/README.md)
conda create -n dyna_dev_ssm python=3.10 -y && conda activate dyna_dev_ssm
pip install -e '.[dev]'
pip install cython
pip install --no-build-isolation "git+https://github.com/lindermanlab/ssm.git@eb6c8aa"
pip install "jax[cuda12]"                 # optional: GPU support, for bench_dynamax.py --device gpu

python benchmarks/slds_vs_ssm/make_data.py                               # samples the nine datasets with ssm
python benchmarks/slds_vs_ssm/bench_ssm.py --name epyc_8224p             # writes results/cpu_epyc_8224p_ssm_*.jsonl
python benchmarks/slds_vs_ssm/bench_dynamax.py --name epyc_8224p         # writes results/cpu_epyc_8224p_dynamax_*.jsonl
python benchmarks/slds_vs_ssm/bench_dynamax.py --device gpu --name h200  # writes results/gpu_h200_dynamax_*.jsonl
```

To plot the results run [`plot.ipynb`](plot.ipynb).
