# WS₂ Replay · 项目导航 / Project map

[中文首页](../README.zh-CN.md) · [English](../README.md) · [数据与许可 / Data & license](../DATA.md) · [复现记录 / Reproduction log](../REPRODUCTION.md)

想看第 49 号器件为什么选这三个电压？先打开[互动演示](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=zh#49)，再看[选点代码](../ws2/replay/repeat_meter.py)和[全部 56 种固定组合](../results/interval/fixed_triples.csv)。

To check the headline result across devices, start with the [comparison table](../results/interval/comparison.csv), then trace it to the [audit code](../ws2/measurement/repeat_audit.py) and [experiment plan](plans/repeat_plan.md).

## 从问题找到代码和结果 / Studies

| 问题 / Question | 实验记录 / Notes (中文) | 代码 / Code | 结果 / Outputs |
| --- | --- | --- | --- |
| 论文数值能复现吗？ / Paper reproduction | [训练步骤](protocol.md) · [逆向模型](inverse.md) · [500 组训练](inverse_500.md) | [paper](../ws2/paper/) | [S3](../results/s3.csv) · [S4](../results/s4_released.csv) · [500](../results/inverse_500/) |
| 哪些参数影响势垒估计？ / Barrier sensitivity | [参数替换](barrier.md) · [局部灵敏度](sensitivity.md) | [probe_barrier](../ws2/paper/probe_barrier.py) · [sensitivity](../ws2/paper/sensitivity.py) | [替换 / Swaps](../results/barrier_swaps.csv) · [灵敏度 / Sensitivity](../results/sensitivity.csv) |
| 网络能缩小多少？ / Network width | [宽度](width.md) · [基准](width_bench.md) · [验证](width_validation.md) · [延长预训练](extension.md) · [小模型](compact.md) | [width](../ws2/width/) | [Benchmark](../results/width_bench.csv) · [Validation](../results/width_validation.csv) |
| 首轮测哪些点？ / Initial sampling | [采样对照](sampling.md) · [电流比](ratio.md) · [逐次选点](increment.md) | [design](../ws2/design/) | [Sampling](../results/sampling/) · [Ratios](../results/ratio/) |
| 哪些器件需要补测？ / Adaptive measurement | [自适应补测](adaptive.md) · [读数下限](readout.md) | [measurement](../ws2/measurement/) | [Adaptive](../results/adaptive/) · [Readout](../results/readout/) |
| 复测哪三个栅压？ / Repeated measurements | [误差诊断](interval.md) · [复测对照](repeat.md) | [repeat](../ws2/measurement/repeat.py) · [replay](../ws2/replay/) | [Per run](../results/interval/repeats.csv) · [Summary](../results/interval/comparison.csv) |

## 运行入口 / Running the code

在仓库根目录执行命令。演示保留原来的快捷命令，实验脚本用 `python -m` 启动。下例使用仓库内的现成结果，无需下载原始 TCAD 数据。

Run these commands from the repository root. The demo keeps its original shortcut. Experiments now use module names, so the old `python repeat_audit.py` becomes `python -m ws2.measurement.repeat_audit`.

```sh
python -m pip install -r requirements/study.txt
python repeat_meter.py --device 49
python -m ws2.measurement.repeat_audit
python -m unittest discover -q
```

[实验计划 / Plans](plans/) · [网页资源 / Web assets](web/) · [模型权重 / Weights](../models/) · [测试 / Tests](../tests/) · [依赖 / Dependencies](../requirements/)
