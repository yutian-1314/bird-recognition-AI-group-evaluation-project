# 模型卡

## ResNet18

- 类型：卷积神经网络。
- 核心模块：Conv、BatchNorm、ReLU、BasicBlock、Global Average Pooling、Linear Head。
- 优势：归纳偏置强、训练稳定、参数量小、易于解释。
- 本项目角色：第一版锚点 Baseline。

## ViT-Tiny/16

- 类型：Transformer。
- 核心模块：Patch Embed、Transformer Encoder、LayerNorm、MLP Head。
- 优势：全局建模能力强，适合作为跨架构对比。
- 风险：小样本下更依赖预训练和稳定训练协议。
- 本项目角色：第二架构对比，不参与第一版主线。

## 共同约束

- 200 类输出。
- ImageNet 预训练权重。
- 不使用 CUB 专用模型。
- 输入 224×224。
- 模型选择只依据验证集。
