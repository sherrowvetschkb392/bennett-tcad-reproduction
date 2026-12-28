# Data provenance · 数据来源

[English overview](README.md) · [中文介绍](README.zh-CN.md) · [完整复现记录](REPRODUCTION.md)

**原始数据由 Bennett 等人使用 Sentaurus TCAD 仿真生成。** 本项目使用作者发布的 26,000 颗单层 WS₂ 晶体管的仿真数据。论文复现使用其中的 1,000 颗指定测试器件。自适应测量只用其余 25,000 颗做三折轮换。演示中的噪声、补测和复测由本项目模拟，没有新增实验室测量。原始数据包和作者发布的 Keras 权重由下载脚本按固定版本获取。

## Primary sources

| Resource | Origin and use |
|---|---|
| Paper | R. K. A. Bennett et al., [*Deep Learning to Automate Parameter Extraction and Model Fitting of Two-Dimensional Transistors*](https://doi.org/10.34133/research.1103), *Research* 9 (2026). [Published PDF with supplements](https://poplab.stanford.edu/pdfs/Bennett-DeepLearningModelFitting2D-res26.pdf) · [Preprint v2 used for figure checks](https://arxiv.org/abs/2507.05134v2) |
| Raw device simulations | [Author repository, pinned data directory](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193/data). Sentaurus transfer sweeps and input parameters. |
| Author models | [Model notes and training sizes](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/models/README.md). Public forward and inverse Keras checkpoints used for rescoring and diagnostics. [Individual hashes](results/audit.json) |
| Author code | [Pinned source tree](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193/src) · [Device configuration](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/config.json) · [Original MIT notice](LICENSE.upstream) |

The simulation data, upstream software and published weights are credited to the original authors. The independent replication, adaptive policies, added noise and replay tables are work from this repository. The upstream license text is preserved verbatim in [LICENSE.upstream](LICENSE.upstream). The raw archive and original Keras models are excluded from Git.

## Fetch and verify

Run `python -m pip install -r requirements.txt` followed by `python -m ws2.paper.fetch`. The [fetcher](ws2/paper/fetch.py) verifies the SHA-256 of the ZIP before use. It accepts an existing verified file at the repository root. If the bytes differ, verify the source and contents before updating any digest.

| Field | Value |
|---|---|
| Git commit | [908a185c6dca960c1c7be411957a174d902a2193](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/commit/908a185c6dca960c1c7be411957a174d902a2193) |
| Archive | [Bennett-908a185.zip](https://codeload.github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/zip/908a185c6dca960c1c7be411957a174d902a2193) · 127,227,195 bytes |
| SHA-256 | `fbecd8279b84bef01a577e0dd519b79c31bbf1c24a213c18c6c2daa09450fbb8` |

## Device records and units

Each `data/raw/<device>/` directory contains `variables.csv`, `IdVg_Vds=0.1.csv` and `IdVg_Vds=1.0.csv`. The eight parameters are mobility, electron affinity (chi0), effective density of states, donor peak concentration, donor energy, donor width, band-tail concentration and band-tail width. [Conversion factors and units](ws2/paper/inverse.py) map the raw parameters to the reported quantities.

- The [preprocessor](ws2/paper/recheck.py) sorts sweeps by gate voltage and interpolates at 32 gate voltages from −5.9 to 49.9 V inclusive, spaced 1.8 V apart. There are 64 current positions across two drain biases per device.
- The original scoring convention reports the barrier in meV as 5000 − 1000 × chi0. The sampling extension uses 5010 − 1000 × chi0, based on the 5.01 eV work function in the [supplement, p. 14](https://poplab.stanford.edu/pdfs/Bennett-DeepLearningModelFitting2D-res26.pdf#page=14). A consistent 10 meV translation leaves absolute errors unchanged but can change membership of a fixed interval.
- F denotes the original reporting floor, 5 × 10⁻¹¹ on the raw numerical scale. The [paper, supplement p. 18](https://poplab.stanford.edu/pdfs/Bennett-DeepLearningModelFitting2D-res26.pdf#page=18) describes the width-normalized floor. The demo uses 5F and shows log₁₀(I/F). A clipped reading only identifies a limit.
- For the [repeat study](ws2/measurement/repeat.py), the code interpolates log₁₀|I| before clipping, adds simulated Gaussian log noise with standard deviation 0.01 decade, then clips. The two errors at a repeated location have correlation 0 or 0.8 before clipping. Every other measurement location has independent noise. See the [seeds and assumptions](docs/plans/repeat_plan.md).

## Which devices enter each result?

| Study | Fitting and selection | Evaluation |
|---|---|---|
| Paper reproduction | From IDs 00000–24999, the [500-device experiment](docs/inverse_500.md) uses 425 training and 75 validation devices. Its forward surrogate generates 100,000 synthetic examples for one training path. | IDs TEST_25000–TEST_25999. The upstream scaling convention uses global extrema from all 26,000 devices, including two extrema from test devices. See the [scaling control](REPRODUCTION.md). |
| Adaptive extension | Three rotating splits of 00000–24999. Per fold, 12,500 fit the regressors, 1,000 select checkpoints and 3,166 or 3,167 fit the policy and set its threshold. [Splits](ws2/measurement/adaptive_fit.py) · [Policy](ws2/measurement/adaptive_export.py) | The remaining 8,333 or 8,334 devices per fold each contribute once per draw. The upstream TEST set is excluded from this benchmark. The pool has been reused for exploratory analyses. Eight noise draws are repeated measurements of the same 25,000 simulated devices. |

## What ships here?

| Artifact | How it was produced |
|---|---|
| [Paper checks](results) and [training records](results/inverse_500) | [Step-by-step protocol](docs/protocol.md). Includes failed checks and differences from published values. |
| [Compact eight-output weights](models/ws2_w176.npz) | Locally trained reduced-width estimator. [Scope and limitations](docs/compact.md) |
| [Adaptive models](models/adaptive) and [readout models](models/readout) | Numeric arrays exported with [adaptive_export.py](ws2/measurement/adaptive_export.py), [readout_fit.py](ws2/measurement/readout_fit.py), [readout_recovery.py](ws2/measurement/readout_recovery.py) and [repeat.py](ws2/measurement/repeat.py). Includes noisy examples for device IDs 00000–00099. |
| [Web replay](docs/web/examples.js) | [build_demo.py](ws2/replay/build_demo.py) evaluates the frozen policy on those 100 examples. Of these, 49 stop after eight measurements. For the other 51, it stores all 56 three-gate outcomes using the independent repeat from seed 1222 and its paired repeat seed. The policy ranks voltage choices before repeats. Outcomes and reference values are displayed for inspection. |
| [Measurement study](results/interval) | [interval.py](ws2/measurement/interval.py), [repeat.py](ws2/measurement/repeat.py), [repeat_audit.py](ws2/measurement/repeat_audit.py). [Detailed column definitions](docs/repeat.md) and [bias analysis](docs/interval.md). |

## Citation

Please cite the original authors when using their data, models or methods. If using this extension, also identify this repository and the exact commit you ran.

```bibtex
@article{Bennett2026,
  author = {Bennett, Robert K. A. and Uslu, Jan-Lucas and Gault, Harmon F. and
            Khan, Asir Intisar and Hoang, Lauren and Peña, Tara and Neilson, Kathryn and
            Song, Young Suh and Zhang, Zhepeng and Mannix, Andrew J. and Pop, Eric},
  title = {Deep Learning to Automate Parameter Extraction and Model Fitting
           of Two-Dimensional Transistors},
  journal = {Research},
  year = {2026},
  volume = {9},
  doi = {10.34133/research.1103}
}
```
