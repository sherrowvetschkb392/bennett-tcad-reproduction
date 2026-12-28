# 逆向参数提取与电流回代

## 研究问题

给定一个器件的两条转移曲线，网络能否反推出生成它们的物理参数？把反推的参数送回正向代理模型之后，电流曲线能否恢复？这两个问题需要分开评价。同样的曲线可能对应不同的参数组合，电流拟合优度不能替代参数误差。

本实验对应[论文图 4 和补充图 S4 的评价流程](https://arxiv.org/pdf/2507.05134v2#page=11)。[作者权重说明](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/models/README.md)把公开逆向权重标为以 1,000 组数据训练，图 4C–H 和补充图 S4 对应 500 组条件。复测统计量吻合，权重的训练样本量仍有待确认。

## 运行

在仓库根目录、已安装依赖的 Python 环境中执行。

```shell
python -m ws2.paper.fetch
python -m ws2.paper.inverse
python -m ws2.paper.paper_checks
```

| 环节 | 具体操作 | 可检查的量 |
|---|---|---|
| 读入 | 每个漏压下分别插值电流和对数电流，映射噪声下限 | 26,000 × 32 × 4 |
| 特征 | 对四个通道按栅压作数值梯度，拼在原通道后面 | 26,000 × 32 × 8 |
| 变换 | 逐通道按全数据极值缩放，截取最后 1,000 个器件 | 1,000 × 32 × 8 |
| 反推 | 展平后经过两个 2,048 单元的全连接层，中间有层归一化 | 136 个输出中前 8 个是参数 |
| 评价参数 | 反缩放并换算单位，逐个参数与生成数据时的真值对照 | 每个参数有 1,000 个有符号误差 |
| 回代 | 把八个归一化预测参数送入 NN_forward_well_trained.keras | 1,000 × 32 × 4 |
| 评价电流 | 和原始 TCAD 数据预处理后的四条曲线比较 | 每器件四个 R² 的均值 |

## 参数误差

误差定义为参考值减预测值。主列采用绝对误差的中位数，与[上游参数脚本](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/demo/test_inverse/test_inverse_1_param-extract.py)一致。另列出绝对误差均值，以免把两者都写成 MAE。单位沿用脚本，浓度或能量密度按表内倍率换算。

| 参数 | 单位 | 绝对误差中位数 | 绝对误差均值 |
|---|---|---:|---:|
| 迁移率 | cm²/(V·s) | 0.8747 | 1.2885 |
| 肖特基势垒高度 | meV | 18.3960 | 31.6173 |
| 有效态密度 | 10¹³ cm⁻² | 0.1242 | 0.1535 |
| 施主峰值密度 | 10¹³ cm⁻² eV⁻¹ | 0.3025 | 0.3777 |
| 施主能级中点 | meV | 26.7882 | 32.0922 |
| 施主能级宽度 | meV | 36.8158 | 39.6516 |
| 受主带尾峰值密度 | 10¹³ cm⁻² eV⁻¹ | 0.5246 | 0.6112 |
| 受主带尾能量宽度 | meV | 41.6566 | 47.5700 |

源字段依次为 mobility、chi0、DOSpeak、DonorConc、DonorEmid、DonorEsig、bandtailconc、bandtailwidth。换算见 [inverse.py 的 PARAMETERS](../ws2/paper/inverse.py)。其中势垒高度为 5000 − 1000 × chi0，单位 meV。不同单位之间不能直接用绝对误差值比较难度。

## 直接核对补充图 S4、S5

[补充图 S4](https://arxiv.org/pdf/2507.05134v2#page=31) 中的散点只展示 250 颗器件，误差统计用全部 1,000 颗。[核对脚本](../ws2/paper/paper_checks.py)从逐器件误差重算每一列绝对误差的中位数和有符号误差的总体标准差。按图中显示的三位小数核对，[16 项全部一致](../results/s4_released.csv)。以势垒高度为例，两者分别为 18.396 和 47.144 meV。该结果强烈支持公开权重与图中数据有关，但汇总数值无法单独证明权重来源或训练划分。

[补充材料第 32 页和图 S5](https://arxiv.org/pdf/2507.05134v2#page=32) 讨论受主带尾峰值密度与能量宽度的误差补偿。按同一器件两项误差的乘积小于零计数，我们得到 [772/1,000](../results/s4_s5_released.json)，按整百分数取整与原文 77% 一致。误差的 Pearson 相关系数为 −0.692。这项关联不提供某个参数导致另一个参数提取错误的因果证据。

另见我们在同一批器件上做的[势垒替换实验](barrier.md)。它直接比较固定七项参数、仅替换第八项时，代理输出的变化。

## 回代结果

| 评价对象 | 中位 R² | 第 5 百分位，线性插值 | 低于 0.95 的器件数 |
|---|---:|---:|---:|
| 电流与对数电流 | 0.996212 | 0.984474 | 7 |
| 上述四个通道的一阶差分 | 0.964043 | 0.866672 | 352 |

[上游测试入口](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction/blob/908a185c6dca960c1c7be411957a174d902a2193/demo/test_inverse/test_inverse_0_save-fits.py)显式指定 deriv_error=False。第一行是主要结果，第二行是另做的诊断。后者也包含对数电流的导数，不能直接解释为跨导精度。0.95 是本项目用于计数的参考阈值。

回代使用代理模型，没有把 1,000 组预测参数重新送入 Sentaurus。结果同时受到正向代理误差和逆向提取误差影响。

[参数汇总](../results/inverse_parameters.csv) · [逐器件结果](../results/inverse_scores.csv) · [缩放范围及统计](../results/inverse_summary.json)
