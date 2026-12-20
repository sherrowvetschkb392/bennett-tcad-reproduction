# 复现实验步骤与验收依据

本记录以 [Bennett 等人的预印本 v2](https://arxiv.org/pdf/2507.05134v2) 为数值对照版本。分数保留到小数点后六位用于阅读，计算使用未舍入的浮点数。完整原始输出见 [results](../results)。

## 1. 固定运行环境

在 Windows PowerShell 中执行。GitHub 的私有仓库需要具有读取权限的 Git 登录凭据。

```powershell
git clone https://github.com/sherrowvetschkb392/bennett-tcad-reproduction.git
Set-Location -LiteralPath .\bennett-tcad-reproduction
git rev-parse HEAD
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-win-py310.lock
& $py -m pip check
```

本次运行使用 Windows、CPU、Python 3.10、TensorFlow 2.17.1、Keras 3.6.0、NumPy 1.26.4、SciPy 1.11.4、h5py 3.13.0。依赖检查通过。训练打开确定性运算，默认算子内 8 线程、算子间 2 线程。不同 CPU 指令、设备与库版本仍可能改变浮点数及早停时刻。

非 Windows 环境可按 requirements-tf.txt 安装主要依赖。仅运行纯 NumPy 评分时用 requirements.txt。正、逆向 NumPy 重算默认在导入依赖前将 OpenBLAS 线程数设为 3，已有的环境变量优先。第一次运行会写入 results，建议在独立克隆中运行，便于用 git diff 与本次记录比较。

## 2. 下载并验证上游输入

```powershell
& $py fetch.py
```

上游固定到 [908a185c6dca960c1c7be411957a174d902a2193](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193)。ZIP 的 SHA-256 为 `fbecd8279b84bef01a577e0dd519b79c31bbf1c24a213c18c6c2daa09450fbb8`。如果 GitHub 重新打包导致散列改变，应先检查提交与文件内容。下载脚本不会覆盖校验失败的已有文件。权重的独立散列见 [audit.json](../results/audit.json)。

| 每器件文件 | 内容 | 期望数量 |
|---|---|---:|
| variables.csv | 8 个物理参数 | 26,000 |
| IdVg_Vds=0.1.csv | 0.1 V 漏压下的转移特性 | 26,000 |
| IdVg_Vds=1.0.csv | 1 V 漏压下的转移特性 | 26,000 |

数据由作者使用 Sentaurus 生成。00000–24999 属于训练和开发池，TEST_25000–TEST_25999 仅用来计算测试指标。作者的全局归一化额外使用了测试集极值，见第 5 步。

## 3. 预处理、正向推理与 S3 评分

```powershell
& $py recheck.py
Get-Content -LiteralPath .\results\s3.csv
```

1. 按器件目录名排序，对每个漏压按栅压顺序读入扫描点。使用 [config.json](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/config.json) 的 −5.9 至 49.9 V，共 32 点，间隔 1.8 V。论文中的 −6 至 50 V 是概述范围。
2. 分别对 Iᴅ 和 log₁₀|Iᴅ| 按栅压做一维线性插值。两个通道各自施加噪声下限，线性通道下限按原始数值为 5 × 10⁻¹¹。四个通道依次为 0.1 V 线性、0.1 V 对数、1 V 线性、1 V 对数。原始数据说明对电流单位的标注和作者画图时的 10⁶ 倍换算有歧义。本项目直接使用原始数值及作者代码中的下限，不推断绝对电流单位。
3. 逐输入参数、逐输出通道缩放到 [−1,1]。从 .keras 内的 HDF5 读权重。输入 8 维参数，经全连接 1,024、重排为 32 × 32、512 单元 GRU、层归一化和 4 通道输出层，产生 32 × 4 个预测。反缩放后评分。
4. 对器件 i 的每个通道 c 计算 R²，再取四个通道的平均。每个通道使用该器件自身 32 个点的均值。这样不会用大电流曲线的方差替代小电流曲线的方差。

$$
r_{ic}=1-\frac{\sum_{j=1}^{32}(y_{icj}-\hat y_{icj})^2}{\sum_{j=1}^{32}(y_{icj}-\bar y_{ic})^2},
\qquad R_i^2=\frac{1}{4}\sum_{c=1}^4 r_{ic}.
$$

5. 生成 [scores.csv](../results/scores.csv)、[summary.json](../results/summary.json)、[scaling.json](../results/scaling.json)、[s3.csv](../results/s3.csv) 和本地 curves.npz。分位点采用作者绘图脚本的零基下标 int(Nq)，另用 NumPy 线性插值做对照。

| 权重文件 | 作者标注的样本量 | 中位 R² | P5，线性插值 | 最低 R² |
|---|---:|---:|---:|---:|
| NN_forward.keras | 1,000 | 0.994361 | 0.945297 | −8.463770 |
| NN_forward_well_trained.keras | 25,000 | 0.999970 | 0.999646 | 0.996963 |

这里的训练规模来自[作者说明](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/models/README.md)。大模型经过额外训练和学习率衰减，不能把差值全部归因于样本量。负 R² 会保留，意味着该通道或该器件的分数低于常数均值预测所对应的基准。

## 4. 逆向权重与回代

```powershell
& $py inverse.py
Get-Content -LiteralPath .\results\inverse_parameters.csv
```

[逆向实验记录](inverse.md)说明了输入梯度、参数换算、八项误差以及电流与导数评价的区别。主要结果为电流回代 R²，导数仅作附加诊断。

## 5. 核查缩放、分数定义和独立实现

```powershell
& $py audit.py
& $py verify_keras.py
```

- 26,000 个八维参数向量均不同。全体样本的 DOSpeak 最小值来自 TEST_25064，DonorEmid 最大值来自 TEST_25543。数据池没有完全重复的参数向量，仍不能排除相近参数样本。
- 作者正向脚本使用四个独立输出。改为在插值后的线性通道上重新取对数时，两边都重算得到第 0.5 百分位约 0.9240。只在预测端重算得到约 0.9145。两种替代定义均未解释 0.9915。详细结果见 [audit.json](../results/audit.json)。
- 第二条命令用 SciPy 重新插值全部 1,000 个测试器件，按网络结构用 TensorFlow/Keras 加载权重，并和 NumPy 实现逐器件比较。小正向、大正向、逆向回代的 R² 最大绝对差分别约为 9.40 × 10⁻⁶、2.55 × 10⁻⁷ 和 2.83 × 10⁻⁶。逆向参数逐项最大差异按取值全距归一化约为 1.21 × 10⁻⁶。两实现共享归一化极值与原始权重，不能借此证明模型版本相同。

## 6. 从随机权重重训正向网络

```powershell
& $py train_forward.py --size 500 --seed 19700101 --scaling upstream
& $py train_forward.py --size 500 --seed 19700101 --scaling train
```

训练脚本先校验 ZIP，再从中取出固定的五个 Python 模块及配置到临时目录。使用作者的网络、损失和训练函数，只将原本用于打印的回调换成逐轮日志。每轮都记录训练和验证损失，权重按验证损失选择。脚本没有用测试分数决定停止时间。

- NumPy 以 19700101 打乱 25,000 个下标。前 425 个用来优化参数，接下来的 75 个用于验证。两个 split.csv 内容完全相同。
- 正向网络有 850,948 个可训练参数。损失为电流张量、一阶差分、二阶差分三项均方误差之和。差分沿栅压轴，针对缩放后的四个通道。
- 使用 Adam，批量 128，初始学习率 0.001，四阶段每次乘 0.35。阶段间重新初始化优化器，验证损失持续 50 轮未改善则早停。当前阶段未超过此前最优表现时保留此前权重。
- upstream 沿用上游所有 26,000 组样本的缩放范围。train 只用 425 组训练器件计算极值。后者不裁剪超出训练范围的样本。该对照同时排除了未抽中的开发池器件、验证集和测试集，无法单独量化测试集泄漏造成的影响。

每个实验目录中 split.csv 为训练与验证 ID，epochs.csv 为逐轮记录，test.csv 为测试器件四通道及平均分，metrics.json 为设置和汇总。训练检查点在本地 .models 目录下。

## 7. 验证逆向训练流程

```powershell
& $py train_inverse.py --smoke
```

先加载第 6 步的 upstream 本地权重，重新推理并核对 1,000 个测试得分。再用该正向网络合成 512 个样本，调用上游预训练、微调函数各 1 轮，最后用公开的大正向网络回代。只检查形状与有限性。该命令的结果不作为论文定量结论。见 [运行记录](../results/inverse_smoke.json)。

如要继续完整的单次逆向训练，可在已经运行第 6 步后执行 `python train_inverse.py`。该模式把合成规模恢复为 100,000，按 85% 和 15% 划分，使用作者的两个预训练学习率阶段和三个微调阶段。合成和微调延续本项目保存的正向检查点，随机数状态与作者一次性运行整个 demo 可能不同。输出在 .models/inverse-500。此次没有执行这一长训练，也没有重复多次重采样、重新生成 TCAD 数据或复现实测部分。

## 8. 离线验收

```powershell
& $py -m unittest -v test_reproduction
```

检查等权评分、正向分数、S3 排序与预印本数字、逆向汇总、数据审计、双实现差异和两次训练记录。离线测试基于仓库随附结果，不能代替从原始 CSV 运行第 2 至 7 步。
