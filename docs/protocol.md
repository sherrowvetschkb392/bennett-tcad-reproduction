# 复现实验步骤与验收依据

本记录以 [Bennett 等人的预印本 v2](https://arxiv.org/pdf/2507.05134v2) 为数值对照版本。分数保留到小数点后六位用于阅读，计算使用未舍入的浮点数。完整原始输出见 [results](../results)。

## 1. 固定运行环境

以下命令在 Windows PowerShell 中执行。克隆仓库后，从项目根目录运行脚本。

```powershell
git clone https://github.com/sherrowvetschkb392/bennett-tcad-reproduction.git
Set-Location -LiteralPath .\bennett-tcad-reproduction
git rev-parse HEAD
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements/win-py310.lock
& $py -m pip check
```

本次运行使用 Windows、CPU、Python 3.10、TensorFlow 2.17.1、Keras 3.6.0、NumPy 1.26.4、SciPy 1.11.4、h5py 3.13.0。依赖检查通过。训练打开确定性运算，默认算子内 8 线程、算子间 2 线程。不同 CPU 指令、设备与库版本仍可能改变浮点数及早停时刻。

非 Windows 环境可按 requirements/tf.txt 安装主要依赖。仅运行纯 NumPy 评分时用 requirements.txt。正、逆向 NumPy 重算默认在导入依赖前将 OpenBLAS 线程数设为 3，已有的环境变量优先。第一次运行会写入 results，建议在独立克隆中运行，便于用 git diff 与本次记录比较。

## 2. 下载并验证上游输入

```powershell
& $py -m ws2.paper.fetch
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
& $py -m ws2.paper.recheck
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
& $py -m ws2.paper.inverse
& $py -m ws2.paper.paper_checks
& $py -m ws2.paper.probe_barrier
& $py -m ws2.paper.sensitivity
Get-Content -LiteralPath .\results\inverse_parameters.csv
```

[逆向实验记录](inverse.md)说明了输入梯度、参数换算、八项误差以及电流与导数评价的区别。主要结果为电流回代 R²，导数仅作附加诊断。第二条命令从第一条保存的逐器件误差复算补充图 S4、S5。后两条分别做[势垒替换](barrier.md)与[固定步长的局部灵敏度分析](sensitivity.md)，这两项是本项目增加的诊断。

## 5. 核查缩放、分数定义和独立实现

```powershell
& $py -m ws2.paper.audit
& $py -m ws2.paper.verify_keras
```

- 26,000 个八维参数向量均不同。全体样本的 DOSpeak 最小值来自 TEST_25064，DonorEmid 最大值来自 TEST_25543。数据池没有完全重复的参数向量，仍不能排除相近参数样本。
- 作者正向脚本使用四个独立输出。改为在插值后的线性通道上重新取对数时，两边都重算得到第 0.5 百分位约 0.9240。只在预测端重算得到约 0.9145。两种替代定义均未解释 0.9915。详细结果见 [audit.json](../results/audit.json)。
- 第二条命令用 SciPy 重新插值全部 1,000 个测试器件，按网络结构用 TensorFlow/Keras 加载权重，并和 NumPy 实现逐器件比较。小正向、大正向、逆向回代的 R² 最大绝对差分别约为 9.40 × 10⁻⁶、2.55 × 10⁻⁷ 和 2.83 × 10⁻⁶。逆向参数逐项最大差异按取值全距归一化约为 1.21 × 10⁻⁶。两实现共享归一化极值与原始权重，不能借此证明模型版本相同。

## 6. 从随机权重重训正向网络

```powershell
& $py -m ws2.paper.train_forward --size 500 --seed 19700101 --scaling upstream
& $py -m ws2.paper.train_forward --size 500 --seed 19700101 --scaling train
```

训练脚本先校验 ZIP，再从中取出固定的五个 Python 模块及配置到临时目录。使用作者的网络、损失和训练函数，只将原本用于打印的回调换成逐轮日志。每轮都记录训练和验证损失，权重按验证损失选择。脚本没有用测试分数决定停止时间。

- NumPy 以 19700101 打乱 25,000 个下标。前 425 个用来优化参数，接下来的 75 个用于验证。两个 split.csv 内容完全相同。
- 正向网络有 850,948 个可训练参数。损失为电流张量、一阶差分、二阶差分三项均方误差之和。差分沿栅压轴，针对缩放后的四个通道。
- 使用 Adam，批量 128，初始学习率 0.001，四阶段每次乘 0.35。阶段间重新初始化优化器，验证损失持续 50 轮未改善则早停。当前阶段未超过此前最优表现时保留此前权重。
- upstream 沿用上游所有 26,000 组样本的缩放范围。train 只用 425 组训练器件计算极值。后者不裁剪超出训练范围的样本。该对照同时排除了未抽中的开发池器件、验证集和测试集，无法单独量化测试集泄漏造成的影响。

每个实验目录中 split.csv 为训练与验证 ID，epochs.csv 为逐轮记录，test.csv 为测试器件四通道及平均分，metrics.json 为设置和汇总。训练检查点在本地 .models 目录下。

## 7. 训练与比较逆向网络

```powershell
& $py -m ws2.paper.train_inverse --smoke
```

先加载第 6 步的 upstream 本地权重，重新推理并核对 1,000 个测试得分。再用该正向网络合成 512 个样本，调用上游预训练、微调函数各 1 轮，最后用公开的大正向网络回代。只检查形状与有限性。该命令的结果不作为论文定量结论。见 [运行记录](../results/inverse_smoke.json)。

正式训练只需第 6 步的 upstream 检查点。以下命令可顺序执行。为复现本次两次运行的 CPU 设置，在各进程启动前设置算子内线程数，运行后恢复原值。

```powershell
$oldThreads = $env:TF_NUM_INTRAOP_THREADS
try {
    $env:TF_NUM_INTRAOP_THREADS = "6"
    & $py -m ws2.paper.train_inverse --direct
    if ($LASTEXITCODE) { throw "Direct training failed" }
    $env:TF_NUM_INTRAOP_THREADS = "10"
    & $py -m ws2.paper.train_inverse
    if ($LASTEXITCODE) { throw "Augmented training failed" }
} finally {
    $env:TF_NUM_INTRAOP_THREADS = $oldThreads
}
& $py -m ws2.paper.score_inverse
& $py -m ws2.paper.compare_inverse
```

- 两组都先验证划分 ID 和正向检查点。按作者示例构建两个逆向网络，均取第二个的初始权重。记录其权重数组和正向数组的 SHA-256，结束后核实正向参数没有变动。分阶段加载正向权重，随机状态与连续运行上游 demo 可能有差别。
- [论文 Methods 第 16 页](https://arxiv.org/pdf/2507.05134v2#page=16)和 [config.json](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/config.json) 给出各阶段设置。使用 Adam，批量 256。每个学习率阶段重新初始化优化器，保留验证损失最好的权重。直接训练用 10 个阶段，初始学习率 0.001，每阶段乘 0.8，耐心值 40 轮。预训练用 2 个阶段，初始学习率 0.00025，乘 0.6，耐心值 5 轮。原代码只有提前停止，另按论文增加每个预训练阶段 50 轮上限。微调用 3 个阶段，初始学习率 0.00002，乘 0.9，耐心值 40 轮。
- 预训练使用本地 500 组正向网络生成 100,000 组合成数据，前 85,000 组训练，后 15,000 组验证。微调和直接训练都用原始 425/75 划分。沿用上游的全数据归一化。作者对合成数据在栅压边界采用二阶单边差分，对原始曲线采用一阶单边差分。
- 上游逆向损失为参数均方误差的平方根乘以曲线损失的平方根。曲线损失包含电流、一次差分、二次差分的均方误差。公开实现先将四通道顺序拼接为 128 项，再沿整行差分，所以有 3 个跨通道一阶差分和 6 个跨通道二阶差分。[补充公式 S3、S4](https://arxiv.org/pdf/2507.05134v2#page=26)写的是通道内差分。本次保留上游训练实现。最终评分仍逐通道计算。
- 本地权重及日志位于 `.models/inverse-{direct,augmented}-500-19700101`。最终采用上游训练函数返回的权重，若某阶段没有改善则可回退。评分脚本以 NumPy 从权重重算两个终态的归一化预测，要求与 Keras 输出的最大绝对差不超过 0.00002。额外保存预训练结束、微调前的预测，以区分预训练与微调的表现。

## 8. 从预测值复核评分

若只希望核验本仓库保存的正向回代和物理量误差，可在下载数据后直接运行下面两条命令，只需 requirements.txt 中的基础依赖。

```powershell
& $py -m ws2.paper.score_inverse --replay
& $py -m ws2.paper.compare_inverse
```

脚本读取 [inverse_500](../results/inverse_500) 各目录中的 estimates.csv。文件列名与物理参数一致，数值为网络的八个归一化输出。势垒列存的是对应的归一化 chi0 坐标，换算为 meV 后才取差值。回代评分始终使用公开的 25,000 组正向网络。test.csv 中四个通道列是各通道的 R²，error 列为物理单位下的参考值减预测值。数字复核容许 R² 相差 0.00001，误差列绝对容差为 1e−9。此流程不重跑训练，也不要求上传大模型文件。

两套方案和中间阶段的数值对照见[逆向训练记录](inverse_500.md)，区间只反映测试器件抽样的不确定性。

## 9. 离线验收

```powershell
& $py -m unittest discover -v
```

检查等权评分、S3 排序、S4 和 S5 误差、归一化、两种推理实现、训练记录、势垒扰动及配对对照。离线测试基于仓库随附结果，不能代替从原始 CSV 运行第 2 至 8 步。
