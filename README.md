# 二维晶体管参数提取论文复现

Bennett 等，[Deep Learning to Automate Parameter Extraction and Model Fitting of Two-Dimensional Transistors](https://doi.org/10.34133/research.1103)，Research，2026。本文对照[预印本 v2](https://arxiv.org/pdf/2507.05134v2)和[作者仓库 908a185](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193)。

**结论为部分复现。** 公开正向模型在 1,000 个留出器件上表现接近论文描述，但补充图 S3 的三个数值均未精确复现。按作者示例从头训练了一次 500 组的正向模型，测试集 R² 中位数为 0.99641。公开逆向权重的电流回代中位 R² 为 0.99621，参数误差需单独评价。

[逐步运行与核验](docs/protocol.md) · [逆向参数提取](docs/inverse.md) · [势垒替换实验](docs/barrier.md) · [每个器件的分数](results/scores.csv) · [训练日志](results/upstream-500-19700101/epochs.csv)

## 复现范围

| 对照项 | 实际执行 | 如何判读 |
|---|---|---|
| 补充图 S2，正向模型 | 固定种子，500 组中 425 组训练、75 组验证。4 个学习率阶段，1,428 轮 | 单次实验。没有重复整条样本量曲线和多次重采样 |
| 补充图 S3，充分训练的正向模型 | 作者的 NN_forward_well_trained.keras，1,000 组测试 | 数值不吻合，见下表 |
| 补充图 S4、S5，公开逆向模型 | 8 个参数的绝对误差中位数和标准差均与图 S4 一致，图 S5 所述的异号误差比例为 77.2% | [核对 16 个数值](results/s4_released.csv)。公开模型标注训练规模 1,000 组，论文写 500 组，仍无法确认训练历史 |
| 单独替换肖特基势垒，本项目新增 | 保持其余七项预测参数不变，换回原始势垒后 774/1,000 颗器件回代 R² 下降 | 与误差补偿相符。[四组输入组合](docs/barrier.md)均使用代理模型 |
| [局部灵敏度](docs/sensitivity.md)，本项目新增 | 从 TCAD 设定值出发，上下扰动势垒 5 meV，保留 963 颗器件 | 其余组灵敏度中位数约为低势垒组的 10.8 倍。步长减半得到相近结果，未以 TCAD 验证导数 |
| 逆向预训练和微调 | 原作者训练函数，512 组合成数据，预训练和微调各 1 轮，完成 1,000 次回代 | 仅检查流水线。未完成 100,000 组合成数据的完整训练 |
| 图 5，实测器件 | 未运行 | 本工作使用作者已有的 Sentaurus 数据，没有重新运行 TCAD 或用实测器件验证 |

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
& $py -m unittest discover -v
```

如果只需复核公开权重的评分，可安装 requirements.txt 并执行 fetch.py、recheck.py、inverse.py 和 audit.py。完整训练环境、各命令的输入与输出、测试说明和已知限制见[复现实验步骤](docs/protocol.md)。

## 重训对照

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

原始数据、Keras 权重和训练函数以固定版本从作者仓库获取。引用和改写上游代码的许可见 [LICENSE.upstream](LICENSE.upstream)。仓库只跟踪文本代码、环境版本、方法和数值结果。原始 ZIP、训练检查点和中间张量保留在本地。
