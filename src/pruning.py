"""非结构化剪枝核心工具：参数选择、显著性、Mask 构建与应用。

设计原则：
- 只剪 Conv/Linear 的 weight（ndim>=2），保留 bias / Norm / 分类头；
- Mask 语义：1=保留，0=剪除；
- 排除分类头（head/fc），避免直接删除输出层导致输出塌缩；
- 显著性度量与分配策略正交，便于控制变量。
"""
from __future__ import annotations

import torch
from torch.amp import autocast
import torch.nn.functional as F

HEAD_KEYS = ("head", "fc")


def prunable_named_params(model):
    """返回可剪枝的 (name, param)：排除分类头、bias、Norm。"""
    out = []
    for name, p in model.named_parameters():
        if any(k in name for k in HEAD_KEYS):
            continue
        if p.ndim < 2:
            continue
        out.append((name, p))
    return out


def count_prunable(model) -> int:
    return sum(p.numel() for _, p in prunable_named_params(model))


def compute_scores(model, metric, train_loader, device, amp, num_batches=16, seed=42):
    """计算显著性分数；返回 {name: tensor}。Taylor 用训练集校准子集。"""
    params = prunable_named_params(model)
    if metric == "magnitude":
        return {n: p.detach().abs().clone().float() for n, p in params}
    if metric == "random":
        g = torch.Generator(device="cpu").manual_seed(seed)
        return {n: torch.rand(p.shape, generator=g).to(p.device) for n, p in params}
    if metric == "taylor":
        # 在 eval 模式下用训练数据校准，避免污染 BN/LayerNorm 统计量
        model.eval()
        scores = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in params}
        seen = 0
        for images, labels, _ in train_loader:
            if seen >= num_batches:
                break
            images, labels = images.to(device), labels.to(device)
            model.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=amp and device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
            loss.backward()
            for n, p in params:
                if p.grad is not None:
                    scores[n] += (p.detach().float() * p.grad.detach().float()).abs()
            seen += 1
        return scores
    raise ValueError(f"Unknown metric: {metric}")


def build_masks(model, scores, sparsity, allocation):
    """构建 Mask。Global=全局统一阈值；Per-layer=每个张量独立阈值。"""
    params = prunable_named_params(model)
    masks = {}
    if allocation == "global":
        flat = torch.cat([scores[n].flatten() for n, _ in params])
        k = max(1, int(flat.numel() * sparsity))
        threshold = torch.kthvalue(flat, k).values
        for n, _ in params:
            masks[n] = (scores[n] > threshold).float()
    elif allocation == "per_layer":
        for n, _ in params:
            s = scores[n].flatten()
            k = max(1, min(int(s.numel() * sparsity), s.numel() - 1))
            threshold = torch.kthvalue(s, k).values
            masks[n] = (scores[n] > threshold).float()
    else:
        raise ValueError(f"Unknown allocation: {allocation}")
    return masks


def apply_masks(model, masks):
    """原地裁剪权重。"""
    for n, p in prunable_named_params(model):
        p.data.mul_(masks[n].to(p.device))


def actual_sparsity(model, masks) -> float:
    """计算实际稀疏度（相对可剪参数总量）。"""
    total = sum(p.numel() for _, p in prunable_named_params(model))
    remain = sum(int(m.sum().item()) for m in masks.values())
    return 1.0 - remain / total


def register_mask_grad_hooks(model, masks):
    """注册梯度钩子，屏蔽已剪权重的梯度。返回 handles 供移除。"""
    handles = []
    for n, p in prunable_named_params(model):
        m = masks[n].to(p.device)
        handles.append(p.register_hook(lambda grad, mask=m: grad * mask))
    return handles


def remove_hooks(handles):
    for h in handles:
        h.remove()
