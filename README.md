# 二维晶体管参数提取论文复现

**每颗器件该复测哪三个栅压？**　[逐颗选点与全部 56 种固定组合](docs/repeat.md)。同一批 25,000 颗仿真器件、同样的读数预算下，假设两次误差独立，逐颗选点的八轮平均严重超差为 663.4 颗，最佳固定组合为 716 颗。在作者实验估计的 170–400 meV 区间，差距缩至 3.5 颗，误差高度相关时进一步缩小。运行 `python repeat_meter.py --device 49` 看一次决策。[为什么部分器件被低估](docs/interval.md) · [复测方案](docs/repeat_plan.md) · [结果表](results/interval/comparison.csv)

**当低电流读数触及下限**　[第 39 号器件和 25,000 颗器件的对照](docs/readout.md)。把模拟报告下限提高到 5 倍，使用相同的 303,216 个读数，按新下限重训让势垒误差超过 100 meV 的器件从 1,266 颗降到 883 颗。旧网络保留读到的电流比、只修正低漏压输入时有 847 颗超差。两种方法在 170–400 meV 子组均增加了超差。用 `python readout_meter.py --device 39 --level 5` 查看单颗回放。[原计划](docs/readout_plan.md) · [追加对照](docs/readout_recovery_plan.md) · [结果表](results/readout)

**自适应测量演示**　[先测 8 个电流，再决定是否补测](docs/adaptive.md)。同样 30 万个读数，按补测收益分配后，势垒误差超过 100 meV 的器件从 1,015 颗降至 879 颗，中位误差从 10.68 升至 11.53 meV。使用已有仿真曲线与假设噪声。在装有 NumPy 的环境运行 `python adaptive_meter.py --device 22` 可直接回放单颗器件。[实验计划](docs/adaptive_plan.md) · [结果表](results/adaptive)

[按预测增益逐次选点](docs/increment.md)　16 个电流读数下，均匀取点保留优势。缩减到 8 个读数后，考虑噪声的增量方案减少了严重超差，同时提高了典型误差。结果来自已有仿真库和假设噪声。[预设方案](docs/increment_plan.md) · [分组汇总](results/ratio/increment_summary.csv)

**研究进展**　[电流比与栅压选点对照](docs/ratio.md)显示，将 8 个栅压集中到势垒关联最强的区间后，势垒绝对误差中位数由 8.38 升至 12.94 meV。这里用的是已有仿真曲线和单输出网络。[对照方案](docs/ratio_plan.md) · [数据表](results/ratio)

> 本分支单独记录 [WS₂ 采样与势垒提取实验](docs/sampling.md)。同样取 16 个读数，显式计算两漏压的对数电流比能降低干净仿真曲线上的预测误差，效果会随噪声相关性变化。这里的单输出小网络和采样策略属于项目扩展。[预设方案](docs/sampling_plan.md) · [逐项结果](results/sampling)

Bennett 等，[Deep Learning to Automate Parameter Extraction and Model Fitting of Two-Dimensional Transistors](https://doi.org/10.34133/research.1103)，Research，2026。本文对照[预印本 v2](https://arxiv.org/pdf/2507.05134v2)和[作者仓库 908a185](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193)。

**部分复现。** 在同一批 500 组仿真数据上，我们分别训练了直接提取参数的逆向网络和使用 10 万组合成数据预训练再微调的逆向网络。后者在 1,000 颗测试器件上的回代 R² 第 5 百分位从 0.97748 提升到 0.98415，八个参数的绝对误差中位数均下降。这是固定划分下两套完整训练方案的比较。论文图 4A 的五次重采样、全部样本规模和实测验证尚未完成，补充图 S3 的三个分位数仍有差异。

[逐步运行与核验](docs/protocol.md) · [500 组逆向训练对照](docs/inverse_500.md) · [公开权重复测](docs/inverse.md) · [势垒替换实验](docs/barrier.md) · [局部灵敏度](docs/sensitivity.md)

## 宽度实验与可运行模型

我们将逆向网络的两层隐藏层从 2,048 缩到 176，训练参数量从 5,005,448 降到 100,808。预训练加微调后，回代 R² 第 5 百分位为 0.98215，原网络为 0.98415。但迁移率、势垒和有效态密度的绝对误差中位数分别上升了 13.2%、17.0% 和 12.4%，超过预先约定的 10% 增幅上限。保留原模型作为基准，小模型用于研究推理成本和参数误差。

[实验计划](docs/width_plan.md) · [全部指标与训练步骤](docs/width.md) · [单线程计时](docs/width_bench.md) · [验证损失核对](docs/width_validation.md) · [使用自己的两条扫描曲线](docs/compact.md)

[第 100 轮后的续训对照](docs/extension.md)中，接下来 5 轮的合成验证损失均未改善，模型按原早停规则保留了第 100 轮。重启后直接微调的对照路径重现全部 144 行微调日志和 8,000 项测试预测。

仓库中有一份已完成微调的[八输出权重](models/ws2_w176.npz)，约 284 KiB。用仓库根目录的 Python 3.10 环境执行以下命令即可尝试作者的第一个测试器件，无需 TensorFlow。

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py fetch.py
& $py compact.py --device TEST_25000
```

该示例针对论文中的 WS₂ 结构和偏压条件。预处理和模型输出均按作者代码定义。未在实测器件上验证。

## 500 组逆向实验

| 指标 | 直接训练 | 预训练完成、微调前 | 预训练后微调 |
|---|---:|---:|---:|
| 回代 R² 中位数 | 0.99636 | 0.99616 | 0.99751 |
| 回代 R² 第 5 百分位 | 0.97748 | 0.98194 | 0.98415 |
| 迁移率绝对误差中位数，cm²/(V·s) | 1.218 | 0.726 | 0.688 |
| 势垒绝对误差中位数，meV | 31.07 | 21.59 | 16.18 |

**曲线拟合改善并不保证个别参数更准。** 单独观察最后的微调，按原始势垒低于 2 kBT 分组，103 颗低势垒器件中有 70 颗出现回代 R² 上升、势垒误差同时增大的情况。分界由本项目选定。[逐组核对](results/inverse_500/barrier_groups.csv) · [全部指标和配对区间](results/inverse_500/contrasts.csv)

## 复现范围

| 对照项 | 实际执行 | 如何判读 |
|---|---|---|
| 补充图 S2，正向模型 | 固定种子，500 组中 425 组训练、75 组验证。4 个学习率阶段，1,428 轮 | 单次实验。没有重复整条样本量曲线和多次重采样 |
| 补充图 S3，充分训练的正向模型 | 作者的 NN_forward_well_trained.keras，1,000 组测试 | 数值不吻合，见下表 |
| 补充图 S4、S5，公开逆向模型 | 8 个参数的绝对误差中位数和标准差均与图 S4 一致，图 S5 所述的异号误差比例为 77.2% | [核对 16 个数值](results/s4_released.csv)。公开模型标注训练规模 1,000 组，论文写 500 组，仍无法确认训练历史 |
| 单独替换肖特基势垒，本项目新增 | 保持其余七项预测参数不变，换回原始势垒后 774/1,000 颗器件回代 R² 下降 | 与误差补偿相符。[四组输入组合](docs/barrier.md)均使用代理模型 |
| [局部灵敏度](docs/sensitivity.md)，本项目新增 | 从 TCAD 设定值出发，上下扰动势垒 5 meV，保留 963 颗器件 | 其余组灵敏度中位数约为低势垒组的 10.8 倍。步长减半得到相近结果，未以 TCAD 验证导数 |
| [图 4 的 500 组条件](docs/inverse_500.md) | 直接训练 956 轮，另一组预训练 40 轮、微调 198 轮 | 两组共享初始权重和 425/75 划分。基于 25,000 组训练的公开正向模型回代 |
| 图 5，实测器件 | 未运行 | 本工作使用作者已有的 Sentaurus 数据，没有重新运行 TCAD。论文[方法部分](https://arxiv.org/pdf/2507.05134v2#page=16)说明实测收集 52 颗，排除 1 颗后评估 51 颗 |

## 运行入口

需要 Python 3.10。以下命令从仓库根目录执行，适用于 Windows PowerShell。数据和原权重来自固定版本的上游 ZIP，首次下载约 127 MB。项目直接读取压缩包。推荐在新的工作副本中运行，重跑会更新对应结果文件。

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-win-py310.lock
& $py fetch.py
& $py recheck.py
& $py inverse.py
& $py paper_checks.py
& $py probe_barrier.py
& $py sensitivity.py
& $py audit.py
& $py verify_keras.py
& $py train_forward.py --size 500 --seed 19700101 --scaling upstream
& $py train_forward.py --size 500 --seed 19700101 --scaling train
& $py train_inverse.py --smoke
& $py train_inverse.py --direct
& $py train_inverse.py
& $py score_inverse.py
& $py compare_inverse.py
& $py -m unittest discover -v
```

如果只需复核本次训练的分数，安装 requirements.txt，运行 `python fetch.py`、`python score_inverse.py --replay` 和 `python compare_inverse.py` 即可。直接运行离线测试无需下载上游数据。CPU 线程设置、各步输入输出及局限见[实验步骤](docs/protocol.md)。

## 正向网络重训对照

同一随机种子、同一组 425 个训练器件和 75 个验证器件，在相同 1,000 个器件上测试。P5 采用线性插值。0.95 是本项目用于计数的参考值。

| 计算缩放边界所用的样本 | 训练轮数 | 中位 R² | P5 | R² < 0.95 |
|---|---:|---:|---:|---:|
| [沿用上游的全部 26,000 组](results/upstream-500-19700101/metrics.json) | 1,428 | 0.996411 | 0.964574 | 38 |
| [仅 425 组训练器件](results/train-500-19700101/metrics.json) | 1,496 | 0.995313 | 0.957631 | 44 |

上游处理方式让两个测试器件参与确定输入参数的缩放边界。第二次实验同时排除了验证集、测试集和未参与训练的其余器件。两次结果只说明这个划分下的敏感性，无法把差值完全归因于测试集，也不能替代多次重采样。

## S3 数值差异排查

采用作者脚本的计分方法，每条电流曲线和每条对数电流曲线分别计算 R²，四项等权平均。按升序排列 1,000 个器件。表中 ID 是本次取到的器件，不足以确认和论文作图选用的是同一个器件。

| 分位位置 | 顺序 | 本次器件 | [S3 原值](https://arxiv.org/pdf/2507.05134v2#page=30) | 本次 | 本次减原值 |
|---|---:|---|---:|---:|---:|
| 0.5% | 6 | TEST_25797 | 0.9915 | 0.998508 | +0.007008 |
| 1% | 11 | TEST_25177 | 0.9970 | 0.998990 | +0.001990 |
| 2.5% | 26 | TEST_25950 | 0.9973 | 0.999447 | +0.002147 |

三个检查缩小了排查范围。

- 当前最小 R² 为 **0.996963**，高于原文的 0.9915。仅靠改变排序下标或常规分位插值无法得到原文第一个数。[分位数明细](results/s3.csv)
- 重新用 SciPy 插值、TensorFlow/Keras 推理后，和 NumPy 实现的逐器件分数最大绝对差约为 2.6 × 10⁻⁷。[交叉检查](results/keras_check.json)
- 把独立对数通道换成从线性通道重新取对数，分数明显变化，仍与 S3 不符。[敏感性分析](results/audit.json)

目前无法确认作图时的权重、测试样本或预处理版本与公开包完全相同。没有据此判定原文错误，也没有通过挑选样本或调整评分方式去匹配论文。

## 数据与许可

原始数据、Keras 权重和训练函数以固定版本从作者仓库获取。引用和改写上游代码的许可见 [LICENSE.upstream](LICENSE.upstream)。仓库包含代码、环境版本、方法、数值记录及本项目训练的八输出推理权重。原始 ZIP、训练检查点和中间张量保留在本地。
