# 同一份权重为什么会有两个验证损失？

把逆向网络的两层隐藏层从 2,048 缩到 176 时，沿用了作者的权重选择逻辑。我们另外取出各模型已保存的权重，在相同的 75 颗验证器件上统一重算损失。这项诊断不改权重、不重新挑选训练轮次，也不涉及测试集上的拟合排名。

## 如何复算

本地需要上游压缩包、500 组正向模型，以及两种宽度下直接训练和预训练加微调的检查点。按[训练说明](protocol.md)准备环境后，在仓库根目录运行以下命令。

```powershell
& .\.venv\Scripts\python.exe -m ws2.width.width_validation
& .\.venv\Scripts\python.exe -m unittest -v test_width_validation
```

[脚本](../ws2/width/width_validation.py)核对原[验证器件顺序](../results/upstream-500-19700101/split.csv)及训练用正向网络的权重摘要。加上 `--width 2048` 或 `--width 176` 可单独预览某个宽度，不会改动完整的[六行结果表](../results/width_validation.csv)。没有本地权重时仍可以执行第二条命令，核验归档结果和公式。

## 两个数值的来源

对于一批器件，记八个归一化参数的均方误差为 $P$。曲线项 $C$ 是电流、一次差分和二次差分的均方误差之和。与[上游损失函数](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/src/transistor_extract/utils_training.py#L396-L419)一致，曲线先按通道拼接成 128 项，再计算差分。使用训练时固定的 500 组正向模型，沿用原有的全数据缩放范围。

单批联合损失为 $\sqrt{PC}$。在本次固定的 Keras 3.6.0 环境中，`fit` 未单独指定验证批大小，因而沿用训练的 256，75 颗器件一次完成。单独调用 `evaluate` 时，数组输入的默认批大小为 32，验证集分为 32、32、11 三批。Keras 以每批实际样本数作为权重平均各批标量损失。

$$
L_{75}=\sqrt{\left(\sum_b w_b P_b\right)\left(\sum_b w_b C_b\right)},\qquad
L_{32}=\sum_b w_b\sqrt{P_b C_b},\qquad w_b=n_b/75.
$$

由柯西不等式，固定预测结果时 $L_{32}\le L_{75}$。因此同一组权重仅改变分批方式，报告的验证损失就可能降低。这里先用 NumPy 推理一次，再对相同的逐器件误差做两种聚合，以隔离分批本身的影响。

## 这会影响哪里？

上游对每次调用 `train_inverse_NN` 执行两种判断。

1. [每个学习率阶段](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/src/transistor_extract/utils_training.py#L134-L185)开始和结束时都调用 `evaluate`，两次比较的分批方式一致。若阶段结束时更差则恢复该阶段初始权重，否则加载保存的最佳检查点。控制台的 “current val_loss” 打印的是累计最小的 `fit` 验证损失，不能直接从这条提示判断是否回退。
2. [整次训练调用结束时](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/src/transistor_extract/utils_training.py#L187-L193)比较最初的 `evaluate` 损失与此次调用中最小的 `fit` 验证损失。此处存在分批差异。如果微调前的 $L_{32}$ 严格小于微调中最好的 $L_{75}$，而微调前的 $L_{75}$ 又高于该最优值，原逻辑就可能放弃按统一口径有效的改善。

以宽度 2,048 为例，微调前的 $L_{32}$ 为 0.00874436，$L_{75}$ 为 0.00882828，微调期间最小的单批验证损失为 0.00696044。两种起点都高于这个最小值，微调保留权重的判断在这组数据下相同。

宽度 176 的微调前损失分别为 0.00850138 和 0.00854898，微调最小损失为 0.00765016。两种口径也都支持保留微调结果。因此这里发现了评价方法的差别，但没有看到它改变两套模型的微调取舍。

## 读取结果

在每个宽度内，比较 `synthetic` 和 `augmented` 两行的 `loss_75` 就能判断同一网络微调前后的整体变化。`loss_32` 记录分批重算值，`gap` 为两者之差。`parameter_mse` 和 `curve_loss` 可帮助判断变化来自哪一项。

`fit_min_75` 是直接训练或微调时的最小验证损失，来自训练日志。预训练使用 15,000 个合成验证样本，与这 75 颗原始 TCAD 器件不同，因此 `synthetic` 行该列留空。此处只核查保存的三个状态，没有重新生成每轮权重。验证集已参与早停和权重选择，泛化能力仍需看独立测试结果。
