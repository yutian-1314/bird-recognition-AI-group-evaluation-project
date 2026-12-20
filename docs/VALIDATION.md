# 验证记录

## 冒烟测试

- 数据：40 张 train、8 张 test，20 类。
- 模型：ResNet18，随机初始化，1 epoch，batch size 8。
- 结果：数据加载、训练、CSV 日志、曲线、checkpoint、预测生成均成功。
- 注意：冒烟模型未使用预训练权重，Accuracy 不构成科研结论。

## 正式数据划分

- 清洗后样本：2,387。
- Train：1,901。
- Val：486。
- Test：1,600。
- Train/Val 类别覆盖：200/200。
- Train/Val group 重叠：0。
- Test 清单标签：全部为空，防止误用。

## 护栏测试

`python -m unittest discover -s tests -v`

- 测试标签隔离：通过。
- 划分可复现：通过。
- Train/Val 分组无泄漏：通过。
- 日志字段完整：通过。

## 正式实验结果（3 seeds）

| 架构 | Val Acc | Train Acc | 最佳 epoch |
|---|---:|---:|---|
| ResNet18 | 55.14% ± 0.62% | 90.06% | 23/29/28 |
| ViT-Tiny | 68.04% ± 1.21% | 98.74% | 24/10/21 |

- 学习率调度：峰值 9.99e-5，余弦衰减到 1e-6，三 seed 全部正常。
- 早停机制：ViT seed 1 在 epoch 10 峰值后触发早停，工作正常。
- 划分哈希：6 次训练全部一致，无泄漏。

## 协议 bug 修复记录

1. **LR 调度口径**：原按 epoch step 但 total_steps 按 batch 计算，LR 仅达配置值 1/5。改为按 batch step。修复后基线收敛正常。
2. **Macro-F1 低估**：原逐 batch 计算再平均，真实 0.55 记为 0.04。改为累积全部 logits 一次性计算。修复后 `vit_tiny_seed42` 的 Macro-F1 = 0.5463，与诊断脚本一致；Acc 不变。

## 最终测试评估

- 模型：ViT-Tiny seed 42 最佳权重（基于验证集选定）。
- 读取测试标签：仅一次，在所有模型选择冻结后。
- 结果：Test Acc 52.00%，Test Macro-F1 49.67%。
- `predictions.csv`：1600 行，格式与模板一致。

## 拓展实验

- 验证集分布诊断：2 架构 × 3 种子，均衡化后 Acc 一致下降 10–14pp。
- 详见 `results/distribution_report.md`。
