# DESIGN.md · 鸟类识别与剪枝研究答辩 PPT

## 全局视觉约定

### ① 画布与安全区
- 画布 1280×720；左右 padding 60，上下 padding 56
- 页眉 y 56–96（A3 主色顶条 + 页眉文字）；标题 y 96–150；正文 y 150–650；页脚 y 668–700
- 封面 / 目录 / 结束页可省略页眉页脚

### ② 配色方案（学术蓝）
- 主色 `#1E4FA8`；深色 `#0E3F8C`
- 辅色（图表第二色/中色）`#3D7BD9`
- 强调色（对比/关键标注）`#D9534F`（单页≤1处）
- 数据黄 `#FFC107`（单页≤1处）
- 底色 `#FFFFFF` / 浅底 `#F0F5FC`
- 正文色 `#1A2230`；辅助字 `#4A5568`；弱化 `#8B97A8`
- 分隔线 `#D6DCE5`
- 主色占比：Hero 页 15–20%，其余 ≤5%；强调色+数据黄 ≤5%

### ③ 字体系统
- 中文：方正雅意黑 GB18030L2 R（正文）/ B（标题）
- 西文：Arial
- 字号阶梯：封面主标 60 / 章节大字 44 / 页主标 34 / 卡内标题 26 / 正文 22 / 表格 18 / 注释 14 / KPI 巨数 72

### ④ 视觉母题
- 每页主标题下 1px 贯通细线（主色），仅标题一处
- 页脚左下"安力群实验室 · AI 组"灰字，右下页码主色
- KPI 三联数统一样式：巨数 + 右下角单位 + 下方注解

### ⑤ 配图清单
- 图表全部来自真实实验结果，用 Chart 组件或复制的 PNG（`results/figures/`）
- 学术风 L1 统一为"真实实验图表"，不使用插画/摄影
- 不生成 AI 图片；技术结构用 SVG/组件表达

## 逐页设计

### P1 封面（cover / hero / peak）
- 主标"野外鸟类识别与跨架构轻量化剪枝"
- 英文副标 "Fine-grained Bird Classification & Structured Pruning Study"
- 汇报人：浴天；单位：安力群实验室 AI 组；时间 2026-12
- 底部信息条；禁页脚页码
- anti_pattern: 禁红金装饰、禁人物照

### P2 目录（catalog / supporting / valley）
- 4 条目：任务与数据 / 分类模型与协议 / 两项开放拓展 / 科研方法总结
- 编号块样式；禁页脚
- anti_pattern: 禁圆球编号、禁英文比中文抢眼

### P3 任务与数据（content / supporting / valley）
- 三段骨架：200类/2467张训练/1600测试；类别分布长尾图（Chart 柱）；关键分布差异洞察（train 鸟体占比 11.9% vs test 3.0%）
- 底部结论条：长尾 + 分布偏移是核心难点
- anti_pattern: 禁等宽卡片堆砌；数字必须带判断

### P4 方法与协议（content / supporting / valley）
- 流程组件：数据审计→分组分层划分→ResNet18/ViT-Tiny 迁移学习→3种子训练→日志与评估
- 模型卡：ResNet18 11.3M / ViT-Tiny 5.6M；同划分同协议
- 底部结论条：固定划分 + 共享协议保证可比性
- anti_pattern: 禁纯文字段落、禁无连接的多卡

### P5 结果与协议修复（content / hero / peak）
- KPI 三联数：ViT 68.04%±1.21% / ResNet 55.14%±0.62% / Test 52.00%
- 两个 bug 修复对照（LR 调度口径、Macro-F1 低估）：错误值→正确值
- 结论条：协议前提先于算法结论
- anti_pattern: 禁把核心数字塞进卡片角落；禁等宽卡横排

### P6 验证集分布诊断（content / supporting / valley）
- 主图：Chart 长尾 val vs 均衡 val 的 Acc 对比（6 checkpoint）
- 洞察：均衡化后 Acc 一致降 10–14pp；解释 test 52% vs val 68.9%
- anti_pattern: 禁只摆数字无判断

### P7 剪枝三因素框架（content / supporting / transition→valley）
- 三栏并列（度量 × 分配 × 恢复），中间连接为"正交因素"
- 每张卡说明取值与动机；底部结论条：控制变量、从同一 dense 出发
- anti_pattern: 禁多张深色实色卡；禁无连接卡片

### P8 剪枝结果（content / hero / peak）
- 主图：复制的 pruning_acc_sparsity.png（占左 55%）
- 右侧：50% 稀疏 + finetune 结果表（Taylor 64.81% 最优）；3种子复核
- 结论条：Taylor 稳定优于 Magnitude；分配差异在噪声内，不下强结论
- anti_pattern: 禁图表无洞察；禁把"不下强结论"写成空话

### P9 科研方法总结（content / supporting / valley）
- 关键词矩阵 2×2：预注册 / 控制变量 / 协议纠错 / 诚实结论
- 每项配本项目的具体证据（如 H6 命中、H5 方向不一致）
- anti_pattern: 禁抽象形容词堆砌；禁无证据的"能力自评"

### P10 结束页（ending / hero / peak）
- 一句核心结论收束；感谢；仓库/复现说明
- 禁页脚页码；禁烟花金装饰
- anti_pattern: 禁长段落、禁多卡
