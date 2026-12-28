# 用两条转移曲线提取八项参数

仓库附带一个已经完成预训练和微调的 [176 单元模型](../models/ws2_w176.npz)。文件只含数值数组和缩放边界，读取时禁用 pickle。它针对 Bennett 等人设定的单层 WS₂ 场效应晶体管结构和偏压条件。普通硅 NMOS、其他栅介质厚度或漏压条件都没有验证。请勿把输出当作独立测得的物理真值。

## 试一个已知样本

在克隆的仓库目录用 Python 3.10 运行。只需 NumPy 和 h5py。第一条示例使用作者的压缩包，下载过就可以跳过 fetch。

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m ws2.paper.fetch
& $py -m ws2.width.compact --device TEST_25000
```

将编号改成 `TEST_25000` 到 `TEST_25999` 中任一编号即可换样本。输入只读取两条曲线，不读取对应的变量真值文件。可在[逐器件误差表](../results/inverse_w176_500/augmented/test.csv)查该编号。将相应的有符号误差加到输出值上即可还原原始仿真设定值，允许末位浮点误差。

该示例的迁移率估计约为 29.36 cm²/(V·s)，仿真设定值为 29.46。肖特基势垒估计约为 53.73 meV，仿真设定值为 35.02 meV。两者对应的是同一颗器件，回代 R² 达到 0.99944。这个例子说明为什么需要逐项检查物理量。

## 输入自己的两份 CSV

不需要下载上游数据。将文件名换成自己的路径。先传 VDS = 0.1 V 的扫描，再传 VDS = 1.0 V 的扫描。

```powershell
& $py -m ws2.width.compact --csv ".\IdVg_Vds=0.1.csv" ".\IdVg_Vds=1.0.csv"
```

每份 CSV 要有一行表头，随后为两列逗号分隔的数值。第一列是栅压 VGS，单位 V，第二列是漏极电流 ID，数值标尺必须与[上游原始数据](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/tree/908a185c6dca960c1c7be411957a174d902a2193/data/raw/TEST_25000)一致。上游的标注和换算存在单位歧义，脚本不自动猜测电流单位或器件宽度。两条扫描各自要覆盖 −5.9 至 49.9 V，允许升序或降序，不允许重复栅压、来回扫描拼接或外推。单个序列可用不等间隔栅压。

程序对线性电流和对数电流分别插值并应用噪声下限，按栅压求梯度，按训练时的全局范围缩放。输出包含八个带单位的估计值和 `outside_global_feature_bounds` 标志。若为 true，至少一个特征已超出缩放范围。即使全部在范围内，也不能保证结构和物理假设匹配。势垒换算沿用作者脚本的 5.00 eV 参考值，和文中 5.01 eV 的差别见[势垒分析](sensitivity.md)。

## 核验模型

```powershell
& $py -m ws2.width.export_compact --verify
```

命令需要作者的原始压缩包。它从 2,000 份扫描文件重新开始，把每颗单独推理和 1,000 颗一起推理的结果分别与 Keras 的八维归一化预测比较，绝对容差 0.00002。它还检查分发文件的 SHA-256。[核验记录](../results/inverse_w176_500/compact.json)给出该次误差和文件大小。数值一致性只说明导出和预处理实现正确，不衡量参数预测的物理精度。

训练用的 136 个输出中，损失函数仅读取前八项，因此导出时删除末层其余 128 列权重和偏置。部署模型保留 78,152 个网络参数。需要从本地检查点重新导出时，先按[宽度实验](width.md)完成训练和评分，再运行 `python -m ws2.width.export_compact`。这会更新模型文件和核验记录。
