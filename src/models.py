"""模型构建与训练参数分组。"""
from __future__ import annotations

import timm
import torch


def create_model(arch: str, num_classes: int = 200, pretrained: bool = True):
    if arch == "resnet18":
        model = timm.create_model("resnet18", pretrained=pretrained, num_classes=num_classes)
    elif arch in ("vit_tiny", "vit_tiny_patch16_224"):
        model = timm.create_model("vit_tiny_patch16_224", pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return model


def classifier_params(model):
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()} if head is not None else set()
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    return backbone, head_params


def build_optimizer(model, lr_backbone=1e-4, lr_head=1e-3, weight_decay=5e-4):
    backbone, head = classifier_params(model)
    groups = []
    if backbone: groups.append({"params": backbone, "lr": lr_backbone})
    if head: groups.append({"params": head, "lr": lr_head})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
