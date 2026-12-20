"""Baseline 训练：仅用 train/val，测试评估由 final_eval.py 单独完成。"""
from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="The number of unique classes is greater than 50%")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

from src.config import load_config
from src.data import build_dataloaders
from src.models import build_optimizer, create_model
from src.utils import CsvLogger, classify_metrics, count_parameters, get_device, save_checkpoint, save_json, set_seed, split_hashes, timestamp


def train_epoch(model, loader, optimizer, device, scaler, amp, scheduler=None):
    model.train(); total_loss = 0.0; correct = 0; count = 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(images); loss = F.cross_entropy(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item(); count += labels.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)


@torch.no_grad()
def eval_epoch(model, loader, device, amp):
    """累积全部 logits 后一次性算 Macro-F1，避免逐 batch 计算导致系统性低估。"""
    model.eval(); total_loss = 0.0; count = 0
    all_logits, all_labels = [], []
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        with autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(images); loss = F.cross_entropy(logits, labels)
        total_loss += loss.item() * labels.size(0); count += labels.size(0)
        all_logits.append(logits.cpu()); all_labels.append(labels)
    logits = torch.cat(all_logits); labels = torch.cat(all_labels)
    metrics = classify_metrics(logits, labels, 200)
    return total_loss / max(count, 1), metrics["acc"], metrics["macro_f1"]


def cosine_with_warmup(optimizer, total_steps, warmup_steps, min_ratio=0.01):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--arch", choices=["resnet18", "vit_tiny"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--output-dir", default="logs")
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    arch = args.arch or cfg["model"]["arch"]
    seed = args.seed if args.seed is not None else cfg["seed"]
    epochs = args.epochs or (1 if args.smoke else cfg["train"]["epochs"])
    batch_size = args.batch_size or (16 if args.smoke else cfg["data"]["batch_size"])
    set_seed(seed); device = get_device(cfg.get("device", "auto"))
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    train_loader, val_loader, _ = build_dataloaders(
        args.data_root, args.splits_dir, cfg["data"]["image_size"], batch_size,
        cfg.get("num_workers", 4), smoke_limit=32 if args.smoke else None,
    )
    model = create_model(arch, cfg["model"]["num_classes"], cfg["model"]["pretrained"] and not args.no_pretrained).to(device)
    optimizer = build_optimizer(model, cfg["train"]["lr_backbone"], cfg["train"]["lr_head"], cfg["train"]["weight_decay"])
    total_steps = max(1, epochs * len(train_loader)); warmup = max(1, int(total_steps * cfg["train"]["warmup_ratio"]))
    scheduler = cosine_with_warmup(optimizer, total_steps, warmup, cfg["train"]["min_lr_ratio"])
    scaler = GradScaler("cuda", enabled=amp)
    out = Path(args.output_dir); ckpt = Path(args.ckpt_dir); out.mkdir(parents=True, exist_ok=True); ckpt.mkdir(parents=True, exist_ok=True)
    run_name = f"{arch}_seed{seed}" + ("_smoke" if args.smoke else "")
    logger = CsvLogger(out / f"{run_name}.csv", ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "learning_rate", "epoch_time", "timestamp"])
    best = -1.0; patience = 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, device, scaler, amp, scheduler)
        va_loss, va_acc, va_f1 = eval_epoch(model, val_loader, device, amp)
        row = {"epoch": epoch, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6),
               "train_acc": round(tr_acc, 6), "val_acc": round(va_acc, 6), "val_macro_f1": round(va_f1, 6),
               "learning_rate": optimizer.param_groups[0]["lr"], "epoch_time": round(time.time() - start, 3), "timestamp": timestamp()}
        logger.log(row); print(row)
        payload = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                   "epoch": epoch, "val_acc": va_acc, "arch": arch, "seed": seed,
                   "config": cfg, "split_hashes": split_hashes(args.splits_dir)}
        save_checkpoint(ckpt / f"{run_name}_last.pt", payload)
        if va_acc > best:
            best = va_acc; patience = 0; payload["best_val_acc"] = best
            save_checkpoint(ckpt / f"{run_name}_best.pt", payload)
        else:
            patience += 1
        if not args.smoke and patience >= cfg["train"]["early_stopping_patience"]:
            print("early stopping"); break
    save_json(out / f"{run_name}_summary.json", {"arch": arch, "seed": seed, "best_val_acc": best,
               "params": count_parameters(model), "split_hashes": split_hashes(args.splits_dir), "device": str(device)})
    # 曲线
    import pandas as pd
    import matplotlib.pyplot as plt
    df = pd.read_csv(out / f"{run_name}.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(df.epoch, df.train_loss, label="train"); ax[0].plot(df.epoch, df.val_loss, label="val"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(df.epoch, df.train_acc, label="train"); ax[1].plot(df.epoch, df.val_acc, label="val"); ax[1].legend(); ax[1].set_title("Accuracy")
    fig.tight_layout(); fig.savefig(out / f"{run_name}_curves.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
