# 代码指南

## 数据流

1. `audit_data.py` 扫描原始 train/test，统计类别、重复、图像质量和可选标注。
2. `prepare_data.py` 清洗训练集，按 dHash 分组后分层划分 train/val。
3. `data.py` 读取固定划分 CSV，完成 RGB 转换、Resize、增强和归一化。

## 训练流

1. `train_baseline.py` 创建 timm 预训练模型。
2. Backbone 与 Head 使用不同学习率。
3. Warmup + Cosine 调度。
4. 每个 epoch 记录 train/val loss、Accuracy、Macro-F1、学习率和时间。
5. 仅按 val_acc 保存最佳 checkpoint。

## 评估流

1. `analyze_baseline.py` 汇总多种子结果。
2. `final_eval.py` 加载最佳 checkpoint，生成 `predictions.csv`。
3. 只有显式传入 `--with-labels` 时才读取测试标签。

## 关键函数

- `create_model`：统一 ResNet18/ViT-Tiny 创建入口。
- `classifier_params`：分离 Backbone 与分类头参数。
- `build_optimizer`：为 Backbone/Head 设置不同学习率。
- `cosine_with_warmup`：控制训练前期稳定性。
- `prepare`：完成去重、冲突隔离、分组分层划分。
- `CsvLogger`：保证日志字段稳定且不覆盖历史。

## 答辩追问

- 为什么验证集要分组？避免重复图片跨集合造成泄漏。
- 为什么测试标签单独评估？防止测试集参与模型选择。
- 为什么 Backbone/Head 分开学习率？分类头随机初始化，需要更快收敛。
- 为什么不用激进裁剪？测试集鸟体占比更小，激进裁剪容易删掉目标。
- 为什么记录 Macro-F1？训练集长尾，Accuracy 可能掩盖小类别表现。
