# BirdLab200 鸟类识别与轻量化剪枝研究

AI 组项目制纳新考核 · 完整可复现工程。本仓库包含从数据审计、固定划分、双架构分类 Baseline，到两项开放拓展（验证集分布诊断、非结构化剪枝三因素消融）的完整代码、配置、日志、结果与答辩材料。

> 核心结论：ResNet18 验证集 55.14%±0.62%，ViT-Tiny 68.04%±1.21%，测试集 52.00%；剪枝 50% 稀疏 + Fine-tune 后 Taylor/per_layer 达 64.81%（dense 68.93%）。所有结论基于预注册假设与 3 种子复核。

---

## 1. 考核覆盖

| 模块 | 分值 | 状态 |
|---|---:|---|
| 数据分析与处理 | 20 | 已完成：审计、去重、冲突隔离、分组分层划分 |
| 分类模型与实验 | 30 | 已完成：ResNet18 + ViT-Tiny，各 3 seeds |
| 训练日志 | 10 | 已完成：逐 epoch CSV、曲线、最佳权重 |
| 代码复现与整理 | 5 | 已完成：环境、配置、一键脚本、护栏测试 |
| 源码解释答辩 | 5 | 已完成：CODE_GUIDE + 核心函数注释 |
| 开放拓展 | 30 | 已完成两项：分布诊断 + 剪枝三因素消融 |

## 2. 目录结构

```
.
├── src/                    # 全部源码
│   ├── audit_data.py          数据审计
│   ├── prepare_data.py        清洗与固定划分
│   ├── data.py                数据集与增强
│   ├── models.py              ResNet18 / ViT-Tiny
│   ├── train_baseline.py      Baseline 训练
│   ├── final_eval.py          最终测试评估（唯一读测试标签）
│   ├── pruning.py             剪枝核心工具
│   ├── prune.py               剪枝实验主脚本
│   ├── analyze_*.py           结果汇总
│   └── make_pruning_figures.py 图表生成
├── configs/                # 超参配置
├── splits/                 # 固定划分清单（train/val/test）
├── logs/                   # 6 次训练的逐 epoch 日志与曲线
├── results/                # 数据审计、实验报告、汇总表、预测
├── docs/                   # 预注册、代码指南、模型卡、验证记录
├── tests/                  # 4 项护栏测试
├── presentation/           # 答辩 PPT 源文件、演讲稿、设计说明
├── requirements.txt
├── environment.yml
├── run_all.sh / run_all.ps1
└── REPORT_TEMPLATE.md
```

## 3. 环境

Python 3.10+，PyTorch 2.0+，CUDA GPU（实测 RTX 5060 Laptop 8GB）。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
```

Conda 用户：`conda env create -f environment.yml && conda activate birdlab200`

## 4. 数据放置

数据集不入库。将原始压缩包解压后，通过 `--data-root` 指向根目录，结构应为：

```
AI组最终考核/
├── train/{images/, labels.csv, classes.json, optional/}
└── test/{images/, labels.csv, sample_submission.csv, optional/}
```

数据来源与版权见原始 `数据说明.txt`。仅使用 ImageNet 通用预训练权重，不使用 CUB 专用模型。

## 5. 一键复现

```powershell
pwsh ./run_all.ps1 -DataRoot "D:/AI组最终考核" -WithTestLabels
```

或 Git Bash：

```bash
bash run_all.sh "D:/AI组最终考核" --with-test-labels
```

流程：数据审计 → 清洗划分 → 双架构 × 3 seeds 训练 → 汇总 → 最终评估。
`--with-test-labels` 只在所有模型选择冻结后启用。

> 注意：一键脚本默认训练 ResNet18 三种子；**最终提交模型为 ViT-Tiny seed 42**（验证集 68.93%，测试集 52.00%）。复现最终测试请使用 `configs/baseline_vit_tiny.yaml --seed 42` 训练，或直接下载下方最佳权重核验。

### 最佳模型权重

最终最佳权重 `vit_tiny_seed42_best.pt`（64 MB）已发布在 [Releases](https://github.com/yutian-1314/bird-recognition-AI-group-evaluation-project/releases/tag/v1.0-best-model)，下载地址：

```
https://github.com/yutian-1314/bird-recognition-AI-group-evaluation-project/releases/download/v1.0-best-model/vit_tiny_seed42_best.pt
```

核验命令：

```bash
python -m src.final_eval --checkpoint vit_tiny_seed42_best.pt \
  --data-root "D:/AI组最终考核" --splits-dir splits \
  --config configs/baseline_vit_tiny.yaml --output-dir results --with-labels
```

## 6. 关键结果

### 分类 Baseline（3 seeds）

| 架构 | Val Acc | Train Acc | 最佳 epoch |
|---|---:|---:|---|
| ResNet18 | 55.14% ± 0.62% | 90.06% | 23/29/28 |
| ViT-Tiny | 68.04% ± 1.21% | 98.74% | 24/10/21 |

最终测试：ViT-Tiny seed 42，Test Acc 52.00%，Macro-F1 49.67%（测试标签仅读一次）。

### 两个协议 bug（方法学核心）

1. **LR 调度口径**：step 按 epoch 调用但 total_steps 按 batch 计算，LR 只有配置值 1/5。修复后峰值 9.99e-5，基线从 ~10% 恢复到 55%/68%。
2. **Macro-F1 低估**：逐 batch 算 200 类 Macro-F1 再平均，真实 0.55 被记成 0.04。修复后 0.5463，Acc 不变。

### 拓展 A：验证集分布诊断

均衡化验证子集（每类 1 张）后，6 个 checkpoint 的 Acc 一致下降 10–14pp，方向全部相同。说明长尾验证集系统性高估精度，与均衡测试集不可比。

### 拓展 B：剪枝三因素消融

| 度量 / 分配 | 50% 稀疏 + Fine-tune |
|---|---:|
| Taylor / per_layer | 64.81% |
| Taylor / global | 63.99% |
| Magnitude / per_layer | 61.11% |
| Magnitude / global | 56.99% |
| dense | 68.93% |

结论：Taylor 稳定优于 Magnitude/Random；90% 存在容量墙（one-shot）；per_layer vs global 差异在种子噪声内，不下强结论。

## 7. 测试集红线

- 验证集从训练集分组分层划分，重复图片按组隔离；
- 测试标签与可选标注仅用于最终评估；
- 只有 `src/final_eval.py --with-labels` 读取测试标签；
- 4 项护栏测试：测试标签隔离、划分可复现、分组无泄漏、日志字段完整（全部通过）。

## 8. 复现实验命令

```bash
# 分布诊断
python -m src.analyze_distribution --checkpoint ckpt/vit_tiny_seed42_best.pt \
  --data-root "D:/AI组最终考核" --splits-dir splits --config configs/baseline_vit_tiny.yaml \
  --output-dir results/exp_distribution

# 剪枝单配置
python -m src.prune --data-root "D:/AI组最终考核" --splits-dir splits \
  --dense-ckpt ckpt/vit_tiny_seed42_best.pt --arch vit_tiny --seed 42 \
  --metric taylor --allocation per_layer --sparsity 0.5 --recovery finetune \
  --finetune-epochs 5
```

## 9. 答辩材料

汇总实验报告见根目录 [`实验报告.md`](实验报告.md)。分模块报告见 `results/` 下 `data_audit.md`、`distribution_report.md`、`pruning_report.md`。

`presentation/` 下含答辩 PPT 的逐页源文件（`slides/*.slide`）、设计说明（`DESIGN.md`）与高中生也能听懂的演讲稿（`演讲稿_高中生也能听懂.md`，严格按 PPT 第 1→20 页对应）。

> PPTX 成品与图表 PNG 为二进制文件，因体积较大不在本仓库中；可用 `python -m src.make_pruning_figures` 重新生成图表，PPT 源文件可用 slidep 重新构建。

## 10. 许可与来源

数据来源见原始 `数据说明.txt`。预训练权重来自 timm / HuggingFace（ImageNet）。所有开源工具与 AI 辅助来源已在代码注释与文档中标注。

---

*本工程为 AI 组纳新考核项目，强调可复现、可解释、结论边界诚实。*
