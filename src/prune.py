"""剪枝实验主脚本：加载 dense checkpoint，按三因素配置剪枝并评估。

用法示例：
  python -m src.prune --arch vit_tiny --seed 42 --dense-ckpt ckpt/vit_tiny_seed42_best.pt \
    --metric magnitude --allocation global --sparsity 0.5 --recovery none
  python -m src.prune ... --recovery finetune --finetune-epochs 5
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

from src.config import load_config
from src.data import build_dataloaders
from src.models import create_model
from src.pruning import (actual_sparsity, apply_masks, build_masks, compute_scores,
                         count_prunable, register_mask_grad_hooks, remove_hooks)
from src.utils import classify_metrics, get_device, save_json, set_seed, split_hashes, timestamp


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    logits_all, labels_all = [], []
    for images, labels, _ in loader:
        images = images.to(device)
        with autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(images)
        logits_all.append(logits.cpu()); labels_all.append(labels)
    logits = torch.cat(logits_all); labels = torch.cat(labels_all)
    return classify_metrics(logits, labels, 200)


def finetune(model, masks, train_loader, device, amp, epochs, lr, seed):
    """带 Mask 的恢复性微调：每 step 后重新施加 Mask，梯度被 Mask 屏蔽。"""
    set_seed(seed)
    handles = register_mask_grad_hooks(model, masks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scaler = GradScaler("cuda", enabled=amp and device.type == "cuda")
    history = []
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0; count = 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=amp and device.type == "cuda"):
                logits = model(images); loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            apply_masks(model, masks)  # 每个优化器步后重新施加 Mask
            total += loss.item() * labels.size(0); count += labels.size(0)
        history.append({"epoch": epoch, "train_loss": total / max(count, 1)})
    remove_hooks(handles)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--dense-ckpt", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metric", choices=["magnitude", "taylor", "random"], required=True)
    ap.add_argument("--allocation", choices=["global", "per_layer"], required=True)
    ap.add_argument("--sparsity", type=float, required=True)
    ap.add_argument("--recovery", choices=["none", "finetune"], required=True)
    ap.add_argument("--finetune-epochs", type=int, default=5)
    ap.add_argument("--output-dir", default="results/pruning")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = get_device(cfg.get("device", "auto"))
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    train_loader, val_loader, _ = build_dataloaders(
        args.data_root, args.splits_dir, cfg["data"]["image_size"],
        cfg["data"]["batch_size"], cfg.get("num_workers", 4),
    )

    # 加载 dense checkpoint（每个剪枝点都从同一 dense 状态出发）
    ckpt = torch.load(args.dense_ckpt, map_location=device, weights_only=False)
    model = create_model(args.arch, 200, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    dense_val = evaluate(model, val_loader, device, amp)
    n_prunable = count_prunable(model)

    # 计算显著性（Taylor 用训练集校准）
    scores = compute_scores(model, args.metric, train_loader, device, amp,
                            num_batches=cfg["pruning"]["calibration_batches"], seed=args.seed)
    masks = build_masks(model, scores, args.sparsity, args.allocation)
    sp_actual = actual_sparsity(model, masks)
    apply_masks(model, masks)
    oneshot = evaluate(model, val_loader, device, amp)

    result = {
        "arch": args.arch, "seed": args.seed, "dense_ckpt": str(args.dense_ckpt),
        "metric": args.metric, "allocation": args.allocation, "sparsity_target": args.sparsity,
        "sparsity_actual": round(sp_actual, 6), "recovery": args.recovery,
        "n_prunable": n_prunable, "dense_val": dense_val, "oneshot_val": oneshot,
        "split_hashes": split_hashes(args.splits_dir), "timestamp": timestamp(),
    }

    if args.recovery == "finetune":
        hist = finetune(model, masks, train_loader, device, amp,
                        args.finetune_epochs, cfg["pruning"]["finetune_lr"], args.seed)
        recovered = evaluate(model, val_loader, device, amp)
        result["finetune_history"] = hist
        result["recovered_val"] = recovered
        result["finetune_epochs"] = args.finetune_epochs
    else:
        result["recovered_val"] = None

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.arch}_s{args.seed}_{args.metric}_{args.allocation}_sp{int(args.sparsity*100)}_{args.recovery}"
    save_json(out / f"{name}.json", result)
    print(f"[{name}] dense={dense_val['acc']:.4f} oneshot={oneshot['acc']:.4f} "
          f"recovered={result['recovered_val']['acc'] if result['recovered_val'] else 'NA'} "
          f"actual_sp={sp_actual:.4f}")


if __name__ == "__main__":
    main()
