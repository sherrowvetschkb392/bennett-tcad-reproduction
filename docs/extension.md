# 小网络延长预训练后，验证损失是否继续下降？

**本次没有。** 从 176 单元网络的第 100 轮恢复，最多允许再训练 50 轮。第 101 至 105 轮的合成验证损失都高于第 100 轮，连续 5 轮未改善，按原耐心值停止。最终用于微调的仍是第 100 轮。仓库分发的轻量模型保持不变。

这是看到[初次宽度实验](width.md)结果后追加的诊断。它没有改变预先设定的比较和判定。原论文每阶段最多 50 轮，本次额外训练超出了论文方案。

## 比较起点

原小网络两阶段各跑满 50 轮，第二阶段最后一轮的验证损失最低。先恢复该检查点，核对文件摘要、训练用正向网络、10 万组合成参数的抽样序列和 Adam 的 18 个状态变量。按每批 256 组重算相同 15,000 组合成验证数据的损失，得到 0.00622602459，与原始日志一致。

Adam 在第二阶段开始时已重建，故起始步数为每轮 333 批乘 50 轮，即 16,650。恢复时保留动量和二阶矩，学习率固定为 0.00015。新进程没有保存原数据迭代器状态，所以附加轮次使用种子 19700102 重新打乱原有 85,000 组训练数据。它与一直不中断地跑到第 105 轮可能产生不同结果。

## 逐轮记录

| 预训练累计轮次 | 训练损失 | 合成验证损失 |
|---:|---:|---:|
| 100，原始最佳 | 0.006053 | 0.006226 |
| 101 | 0.006053 | 0.006539 |
| 102 | 0.006060 | 0.006549 |
| 103 | 0.006045 | 0.006601 |
| 104 | 0.006032 | 0.006599 |
| 105 | 0.006013 | 0.006547 |

附加训练中验证损失最低的一轮是第 101 轮。以第 100 轮为候选起点，按合成验证集选权重，测试集不参与选择。[原始日志](../results/inverse_w176_500/augmented/epochs.csv)记录 1 至 100 轮。[附加日志](../results/inverse_w176_extended/augmented/epochs.csv)中 pretraining 里的 1 至 5 对应上表的 101 至 105。

## 排查重启带来的变化

设置一条不更新预训练权重的对照路径，从同一检查点恢复后直接微调。两条路径在微调前都重设原随机种子 19700101，按作者设置重建 Adam 并执行三个微调阶段。验证时保留原始 425/75 的器件划分。

本机对照重现了原来的 64、40、40 轮微调，144 行训练和验证日志逐行相同。1,000 颗测试器件的八项归一化输出也逐项相同。[重启核对](../results/inverse_w176_extended/restart_check.json)还记录了附加路径在原始 75 颗验证器件上的单批损失，从微调前 0.008549 降至微调后 0.007650。

附加路径最后选择了原检查点。相同起点得到相同的微调结果，因此[测试差值为零](../results/inverse_w176_extended/comparisons.csv)是预期结果，不能算一次独立重训验证。这里不能排除更小学习率、更长等待或不同初始化下的改善，也没有用测试分数重新挑选轮次。想区分网络容量、优化和器件可辨识性仍需新的对照。

## 复核

只复查归档结果时，在仓库根目录使用基础依赖和已校验的作者数据。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m ws2.paper.fetch
& $py -m ws2.paper.score_inverse --width 176 --extended --replay
& $py -m ws2.width.compare_extension
& $py -m unittest -v test_extension
```

完整运行需要[原小网络的本地训练检查点](width.md)，包含 Adam 状态。发布的八维推理文件仅用于预测。若重训后最佳轮次发生变化，程序会明确提示第 100 轮恢复条件不成立，不能用不同的检查点冒充本记录的起点。

```powershell
$old = $env:TF_NUM_INTRAOP_THREADS
try {
    $env:TF_NUM_INTRAOP_THREADS = "10"
    & $py -m ws2.paper.train_inverse --width 176 --restart-control
    if ($LASTEXITCODE) { throw "Restart control failed" }
    & $py -m ws2.paper.train_inverse --width 176 --extend
    if ($LASTEXITCODE) { throw "Continuation failed" }
} finally {
    $env:TF_NUM_INTRAOP_THREADS = $old
}
& $py -m ws2.paper.score_inverse --width 176 --extended
& $py -m ws2.width.compare_extension --record
& $py -m unittest discover -v
```

[权重恢复与选轮](../ws2/width/continue_pretraining.py) · [重启和比较脚本](../ws2/width/compare_extension.py) · [训练记录](../results/inverse_w176_extended/augmented/training.json)
