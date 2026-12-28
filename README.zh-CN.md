# WS₂ Replay · 让模型挑选晶体管复测点

**再给你六次电流测量机会，你会把它们用在哪三个栅压上？** 选一颗仿真晶体管试试，看你选的位置和模型选的位置，谁能更准确地估计肖特基势垒。

[**打开中文互动演示 ↗**](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=zh#49) · [English](README.md) · [项目导航](docs/README.md) · [数据来源与引用](DATA.md) · [论文复现记录](REPRODUCTION.md) · [结果总表](results/interval/comparison.csv)

[![第 49 号仿真晶体管的真实回放截图，复测三个栅压后，势垒绝对误差从 69.39 降至 31.23 meV。点击打开中文互动演示。](docs/web/replay-preview.png)](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=zh#49)

可以先看[第 49 号，误差变小](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=zh#49)，再看[第 75 号，误差变大](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=zh#75)和[第 39 号，初测即停](https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/?lang=zh#39)。网页版回放 100 颗仿真器件的预计算结果，Python 版在本地运行模型。

## 这个项目在研究什么

给晶体管施加不同电压，能得到一系列电流读数。我们想用这些读数推测电子从金属进入半导体时要跨过多高的能量门槛，也就是有效肖特基势垒。

项目从 [Bennett 等人发表于 *Research* 的论文](https://doi.org/10.34133/research.1103)出发。**论文复现**研究如何从两条转移曲线估计八个器件参数。**自适应测量**是本项目的扩展，先专注于势垒一个参数，研究哪些电流最值得测第二次。两部分都使用[作者公开的 Sentaurus TCAD 数据](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193)，读数误差和复测过程由软件模拟。

1. **初测 8 次。** 选 4 个栅压，每个栅压分别在 0.1 V 和 1 V 漏压下读电流。树模型评估再测 8 次能否帮忙减少大误差。
2. **决定是否补测。** 一部分器件测到这里就停止。另一部分再测 4 个栅压，累计 16 个电流。网络用低漏压对数电流和同一栅压下的对数电流比估算势垒。
3. **挑三个位置复测。** 在软件里把已读到的电流逐个微调，看看哪个栅压最影响网络的判断。挑出前三个，各复测两个漏压，将两次读数在对数域取平均，再计算势垒。入选器件共读 22 次。

## 最有用的结果

我们在同一批 25,000 颗 WS₂ 仿真器件上，重抽了 8 轮读数噪声。表中是每轮势垒绝对误差**超过 100 meV** 的平均器件数，越少越好。两次误差独立，每轮对各方案使用完全相同的补测名单和读数预算，平均每颗测 15.22 次。

| 复测三个栅压的方法 | 全体 25,000 颗 | 170–400 meV 范围的 11,479 颗 |
|---|---:|---:|
| 随机挑选 | 803.00 | 148.50 |
| 挑最高的三个栅压 | 803.63 | 136.88 |
| 全体表现最好的固定组合 | 716.00 | 128.25 |
| 中间区间表现最好的固定组合 | 743.63 | 123.75 |
| **模型逐颗选点** | **663.38** | **120.25** |

把八个栅压中所有 56 种三点组合跑完后，全体表现最好的固定组合是 4.9、10.3、33.7 V。相比这套事后挑出的固定组合，逐颗选点的严重超差数减少约 **7.35%**。就算每轮重新挑一次最佳固定组合，逐颗选点在全体上也赢了八轮。单看 170–400 meV 这组只赢了四轮。

**复测是否值得，取决于两次读数的误差有多相似。** 误差相关系数提高到 0.8 后，全体平均超差从最佳固定方案的 854.13 颗降到 846.38 颗，中段平均只差 0.125 颗。本实验的报告下限设为原来的 5 倍，对数噪声标准差为 0.01 decade。没有验证真实仪器耗时、实物器件或其他材料体系。

[逐轮结果](results/interval/repeats.csv) · [56 种组合](results/interval/fixed_triples.csv) · [实验计划](docs/plans/repeat_plan.md) · [完整实验](docs/repeat.md) · [为什么部分器件会被低估](docs/interval.md)

## 自己运行

建议在 Python 3.10 虚拟环境中运行。单颗演示只依赖 NumPy，不用下载原始数据包。

```sh
git clone https://github.com/sherrowvetschkb392/bennett-tcad-reproduction.git
cd bennett-tcad-reproduction
python -m pip install numpy==1.26.4
python repeat_meter.py --device 49
```

第 49 号的势垒设定值是 245.124 meV。模型先估出 175.736 meV，再选 10.3、21.1、−0.5 V 复测，重新估出 213.894 meV。可将编号替换为 0–99，也可以加 `--count 1` 只复测一个栅压。下载仓库后，双击 [docs/index.html](docs/index.html) 也能离线打开交互版。

核对已归档的指标、测量预算和程序行为可以执行以下命令。

[![自动核验](https://github.com/sherrowvetschkb392/bennett-tcad-reproduction/actions/workflows/verify.yml/badge.svg)](https://github.com/sherrowvetschkb392/bennett-tcad-reproduction/actions/workflows/verify.yml)

```sh
python -m pip install -r requirements/study.txt
python -m unittest discover -q
python -m ws2.measurement.repeat_audit
```

从原始数据重新计算则继续运行 `python -m ws2.paper.fetch`、`python -m ws2.measurement.interval`、`python -m ws2.measurement.repeat` 和 `python -m ws2.measurement.repeat_audit`。首次下载约 127 MB，复跑会更新相应结果文件。[数据版本、划分与校验](DATA.md) · [完整训练步骤](docs/protocol.md)

## 原论文复现到了哪一步

在一次固定的 500 颗器件划分上，合成数据预训练再微调后，1,000 颗测试器件的势垒绝对误差中位数从 **31.07 降至 16.18 meV**，电流回代 R² 第 5 百分位从 0.97748 升至 0.98415。我们核对了补充图 S4 的 16 个数值，S3 的三个分位数仍存在差异。尚未完成全部样本规模、重复划分和实测器件验证。

| 想了解的问题 | 实验记录 |
|---|---|
| 怎样复现论文，哪些数值还没对上？ | [复现总览](REPRODUCTION.md) · [逆向训练](docs/inverse_500.md) · [小模型](docs/compact.md) |
| 只测少量电流够不够？ | [采样对照](docs/sampling.md) · [电流比](docs/ratio.md) · [逐次选点](docs/increment.md) |
| 怎样决定给哪颗器件补测？ | [自适应补测](docs/adaptive.md) · [读数下限](docs/readout.md) |
| 增加六次读数该怎么用？ | [误差诊断](docs/interval.md) · [复测策略](docs/repeat.md) |

使用原始数据或作者模型时，请引用[原论文](https://doi.org/10.34133/research.1103)并保留[上游许可声明](LICENSE.upstream)。如果这个项目对你有帮助，欢迎点个 Star。也欢迎[提交新的选点方案](https://github.com/sherrowvetschkb392/bennett-tcad-reproduction/issues/new)，附上读数预算、噪声条件和逐轮结果，便于公平比较。
