# 剪枝实验：三因素消融与假设判定

## 实验设计

- 框架：显著性度量(Magnitude/Taylor/Random) × 跨层分配(Global/Per-layer) × 恢复(None/Fine-tune)
- 稀疏度：50% / 70% / 90%（非结构化 Mask），分类头不剪
- 所有剪枝点从同一 dense checkpoint 出发，控制变量
- 实际稀疏度与目标误差见下表（H6）

## 消融总表

| 架构 | 度量 | 分配 | 稀疏度 | 恢复 | One-shot Acc | 恢复后 Acc | 相对dense | 实际稀疏 |
|---|---|---|---:|---|---:|---:|---:|---:|
| vit_tiny | taylor | global | 50% | finetune | 0.5041 | 0.6235 | -0.0432 | 0.5000 |
| vit_tiny | taylor | per_layer | 50% | finetune | 0.5185 | 0.6214 | -0.0453 | 0.5000 |
| vit_tiny | taylor | global | 50% | finetune | 0.5144 | 0.6255 | -0.0597 | 0.5000 |
| vit_tiny | taylor | per_layer | 50% | finetune | 0.5185 | 0.6337 | -0.0514 | 0.5000 |
| vit_tiny | magnitude | global | 50% | finetune | 0.0988 | 0.5700 | -0.1193 | 0.5000 |
| vit_tiny | magnitude | global | 50% | none | 0.0988 | — | -0.5905 | 0.5000 |
| vit_tiny | magnitude | global | 70% | finetune | 0.0247 | 0.5041 | -0.1852 | 0.7000 |
| vit_tiny | magnitude | global | 70% | none | 0.0247 | — | -0.6646 | 0.7000 |
| vit_tiny | magnitude | global | 90% | none | 0.0062 | — | -0.6831 | 0.9000 |
| vit_tiny | magnitude | per_layer | 50% | finetune | 0.2490 | 0.6111 | -0.0782 | 0.5000 |
| vit_tiny | magnitude | per_layer | 50% | none | 0.2490 | — | -0.4403 | 0.5000 |
| vit_tiny | magnitude | per_layer | 70% | finetune | 0.0206 | 0.5514 | -0.1379 | 0.7000 |
| vit_tiny | magnitude | per_layer | 70% | none | 0.0206 | — | -0.6687 | 0.7000 |
| vit_tiny | magnitude | per_layer | 90% | none | 0.0103 | — | -0.6790 | 0.9000 |
| vit_tiny | random | global | 50% | none | 0.0103 | — | -0.6790 | 0.5000 |
| vit_tiny | random | global | 70% | none | 0.0000 | — | -0.6893 | 0.7000 |
| vit_tiny | random | global | 90% | none | 0.0000 | — | -0.6893 | 0.9000 |
| vit_tiny | random | per_layer | 50% | none | 0.0123 | — | -0.6770 | 0.5000 |
| vit_tiny | random | per_layer | 70% | none | 0.0000 | — | -0.6893 | 0.7000 |
| vit_tiny | random | per_layer | 90% | none | 0.0000 | — | -0.6893 | 0.9000 |
| vit_tiny | taylor | global | 50% | finetune | 0.5494 | 0.6399 | -0.0494 | 0.5000 |
| vit_tiny | taylor | global | 50% | none | 0.5494 | — | -0.1399 | 0.5000 |
| vit_tiny | taylor | global | 70% | finetune | 0.0844 | 0.5658 | -0.1235 | 0.7000 |
| vit_tiny | taylor | global | 70% | none | 0.0844 | — | -0.6049 | 0.7000 |
| vit_tiny | taylor | global | 90% | none | 0.0082 | — | -0.6811 | 0.9000 |
| vit_tiny | taylor | per_layer | 50% | finetune | 0.5247 | 0.6481 | -0.0412 | 0.5000 |
| vit_tiny | taylor | per_layer | 50% | none | 0.5247 | — | -0.1646 | 0.5000 |
| vit_tiny | taylor | per_layer | 70% | finetune | 0.0638 | 0.5967 | -0.0926 | 0.7000 |
| vit_tiny | taylor | per_layer | 70% | none | 0.0638 | — | -0.6255 | 0.7000 |
| vit_tiny | taylor | per_layer | 90% | none | 0.0062 | — | -0.6831 | 0.9000 |

## 预注册假设判定（seed 42，当前配置）

- **H6 实际稀疏度与目标一致（误差≤1%）**：命中，最大误差 0.0000（n=30）。
- **H1 Fine-tune 提升精度**：命中，增益范围 [+0.0741, +0.5329]，均值 +0.2857（n=12）。
- **H2 90% 稀疏下策略间差异**：不同(度量,分配,恢复)组合的最终 Acc 极差 0.0103（n=6），用于比较分配与度量的相对影响力。

## 核心配置 3 种子复核（Taylor 50% + Fine-tune）

| 分配 | seed42 | seed1 | seed2 | 均值±标准差 | 相对 dense |
|---|---:|---:|---:|---:|---:|
| global | 0.6399 | 0.6235 | 0.6255 | 0.6296±0.0090 | -0.0508 |
| per_layer | 0.6481 | 0.6214 | 0.6337 | 0.6344±0.0134 | -0.0460 |
- **H5 分配策略稳定性（3 种子）**：方向不一致，per_layer−global 逐种子差（seed42/1/2）['+0.0082', '-0.0021', '+0.0082']。差异在种子噪声范围内，不下强结论。

## 说明

- seed 42 为完整网格；核心配置（Taylor 50% finetune）已做 3 种子复核。
- One-shot=剪枝后直接评测，未微调指标方差较大，alone 结论需谨慎。
- 最终结果以 Fine-tune 恢复后 Acc 为主要判据。
- 非结构化剪枝不保证真实推理加速；实际加速需 N:M/通道剪枝。
