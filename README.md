# WS₂ Replay

**Which three gate voltages would you measure twice?** Pick them yourself on a simulated transistor, then compare your Schottky barrier estimate with a neural network’s choice.

[**Try the interactive demo ↗**](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=en#49) · [中文说明](README.zh-CN.md) · [Project map](docs/README.md) · [Data & attribution](DATA.md) · [Benchmark CSV](results/interval/comparison.csv) · [Paper reproduction](REPRODUCTION.md)

[![Interactive replay for device 49. With six extra readings the absolute barrier error falls from 69.39 to 31.23 meV. Open the demo to try another selection.](docs/web/replay-preview.png)](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=en#49)

Try [a device that improves](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=en#49), [one that gets worse](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=en#75), or [one that stops after eight readings](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=en#39). The browser replays precomputed results for 100 devices. The Python version runs the models locally.

## What this project does

This repository combines an independent, partial reproduction of [Bennett et al., *Research* (2026)](https://doi.org/10.34133/research.1103) with a new study of **adaptive measurements on monolayer WS₂ transistors**. Both use the authors’ [published Sentaurus TCAD simulations](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193). All additional measurements and noise are simulated.

A current sweep gives clues about how easily carriers enter the semiconductor. The reproduction estimates eight device parameters from two sweeps. The extension focuses on one parameter, the effective Schottky barrier, and asks where extra measurements are most useful.

1. **Measure eight currents.** Read four gate voltages at two drain biases, 0.1 V and 1 V. A tree ensemble estimates whether eight more readings would help.
2. **Stop or expand the sweep.** Devices that stop use eight readings. For the others, a neural network estimates the barrier from 16 currents using log current and the log ratio between drain biases.
3. **Repeat the most sensitive readings.** Perturb each input in software and see how much the prediction moves. Revisit the three highest-scoring gate voltages at both biases. Average the two log readings at each repeated point and estimate the barrier again.

## Results on 25,000 simulated devices

With independent repeat noise and the same measurement budget, **per-device selection reduced large errors by 7.35%** compared with the best single fixed triple among all 56 possibilities. A large error means an absolute barrier error above 100 meV. The table reports mean counts per run across eight noise draws on the **same** devices.

| Three voltages to repeat | All 25,000 | 170–400 meV subset (11,479) |
|---|---:|---:|
| Random, without replacement | 803.00 | 148.50 |
| Highest three gate voltages | 803.63 | 136.88 |
| Best fixed triple for the full set | 716.00 | 128.25 |
| Best fixed triple for the subset | 743.63 | 123.75 |
| **Per-device sensitivity** | **663.38** | **120.25** |

The fixed winners were selected after scoring. Each strategy used the same 8 or 22 readings per device within a run, averaging 15.22 readings across the pool. We raised the reporting floor to five times the original value and used 0.01-decade log-current noise.

**The benefit depends on noise.** At repeat-error correlation 0.8, the full-set comparison narrowed to 854.13 vs 846.38 large errors. In the 170–400 meV subset, the difference fell to 0.125 devices per run. This study does not establish instrument time savings or performance on fabricated devices.

[All 56 combinations](results/interval/fixed_triples.csv) · [Per-run results](results/interval/repeats.csv) · [Why some barriers are underestimated](docs/interval.md) · [Experimental design](docs/plans/repeat_plan.md)

## Run it locally

The replay needs only NumPy. Python 3.10 was used for the published runs. From a clean environment, run

```sh
git clone https://github.com/sherrowvetschkb392/bennett-tcad-reproduction.git
cd bennett-tcad-reproduction
python -m pip install numpy==1.26.4
python repeat_meter.py --device 49
```

```text
Repeated Vgs (V) at both biases [10.3 21.1 -0.5]
Device 00049, 22 readings, 5F, independent repeat
Estimates 175.736 -> 213.894 meV, TCAD reference 245.124 meV
Absolute error 69.388 -> 31.230 meV
```

Choose IDs 0–99 or add `--count 1` to repeat one pair. For the offline browser version, open [docs/index.html](docs/index.html) in your local checkout.

### Verify the benchmark

[![Verify replay](https://github.com/sherrowvetschkb392/bennett-tcad-reproduction/actions/workflows/verify.yml/badge.svg)](https://github.com/sherrowvetschkb392/bennett-tcad-reproduction/actions/workflows/verify.yml)

```sh
python -m pip install -r requirements/study.txt
python -m unittest discover -q
python -m ws2.measurement.repeat_audit
```

These checks use the committed predictions, tables and numeric weights. To recompute the benchmark from the pinned upstream archive, run `python -m ws2.paper.fetch` (127 MB), then `python -m ws2.measurement.interval`, `python -m ws2.measurement.repeat` and `python -m ws2.measurement.repeat_audit`. These commands rewrite the corresponding result tables. [Data splits, file map and checksums](DATA.md) · [Full reproduction protocol](docs/protocol.md)

## How far did the paper reproduction get?

On one 500-device split, synthetic pretraining followed by fine-tuning reduced median barrier error from **31.07 to 16.18 meV** on the authors’ 1,000 test devices. The fifth percentile of forward-reconstructed current R² increased from 0.97748 to 0.98415. This experiment uses different networks and splits from the adaptive study.

We matched 16 published summary statistics in supplementary Fig. S4. Three Fig. S3 quantiles remain unmatched. The full sample-size sweep, repeated splits and experimental-device evaluation are still open. [Reproduction record](REPRODUCTION.md) · [Training comparison](docs/inverse_500.md) · [S3 audit](results/s3.csv) · [S4 audit](results/s4_released.csv)

## Credit and contributions

The source paper is [*Deep Learning to Automate Parameter Extraction and Model Fitting of Two-Dimensional Transistors*](https://doi.org/10.34133/research.1103) by R. K. A. Bennett and colleagues. Please cite it when using the upstream data or models. [Upstream MIT notice](LICENSE.upstream) · [Provenance and citation](DATA.md)

If you use this benchmark, a GitHub star helps other device researchers find it. Have a better selection rule? [Open an issue](https://github.com/sherrowvetschkb392/bennett-tcad-reproduction/issues/new) with your read budget, noise assumptions and per-seed results so we can compare on equal terms.
