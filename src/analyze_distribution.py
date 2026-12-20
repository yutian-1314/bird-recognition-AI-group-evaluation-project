"""验证集分布诊断：同一 checkpoint 在长尾验证集 vs 均衡验证子集上的指标对比。

动机：数据审计发现 train 长尾、test 每类恰好 8 张（均衡），而验证集从长尾 train 划分。
本实验不改训练、不读测试标签，只在同一验证集内重采样出均衡子集，
检验"验证集分布是否系统性改变评估指标"。
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.amp import autocast

from src.config import load_config
from src.data import BirdDataset, build_transforms
from src.models import create_model
from src.utils import classify_metrics, get_device, save_json, timestamp


def balanced_subset(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """每类最多取 per_class 张，构成均衡子集。"""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["label"]].append(r)
    out = []
    for label in sorted(by_class):
        items = by_class[label][:]
        rng.shuffle(items)
        out.extend(items[:per_class])
    return out


@torch.no_grad()
def evaluate(model, dataset, device, amp, batch_size=64):
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=device.type == "cuda")
    model.eval()
    logits_all, labels_all = [], []
    for images, labels, _ in loader:
        images = images.to(device)
        with autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(images)
        logits_all.append(logits.cpu())
        labels_all.append(labels)
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    return classify_metrics(logits, labels, 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--config", default="configs/baseline_vit_tiny.yaml")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import csv
    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "auto"))
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    with (Path(args.splits_dir) / "val.csv").open(encoding="utf-8-sig") as f:
        val_rows = list(csv.DictReader(f))
    for r in val_rows:
        r["label"] = int(r["label"])

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = create_model(ckpt["arch"], 200, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # 真实种子从 checkpoint 读取（均衡子集采样种子仍用 args.seed，保持固定）
    ckpt_seed = ckpt.get("seed", args.seed)
    transform = build_transforms(cfg["data"]["image_size"], False)
    dist = Counter(r["label"] for r in val_rows)
    results = {
        "checkpoint": str(args.checkpoint),
        "arch": ckpt["arch"],
        "seed": ckpt_seed,
        "val_total": len(val_rows),
        "val_class_min": min(dist.values()),
        "val_class_max": max(dist.values()),
        "val_class_median": sorted(dist.values())[len(dist) // 2],
        "timestamp": timestamp(),
    }

    full_ds = BirdDataset(args.data_root, Path(args.splits_dir) / "val.csv", transform)
    results["longtail_val"] = evaluate(model, full_ds, device, amp)
    results["longtail_val"]["n"] = len(val_rows)

    bal_rows = balanced_subset(val_rows, per_class=1, seed=args.seed)
    bal_path = Path(args.splits_dir) / "val_balanced.csv"
    with bal_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "label", "group_id", "split"])
        w.writeheader()
        for r in bal_rows:
            w.writerow({"image": r["image"], "label": r["label"], "group_id": r["group_id"], "split": "val_balanced"})
    bal_ds = BirdDataset(args.data_root, bal_path, transform)
    results["balanced_val"] = evaluate(model, bal_ds, device, amp)
    results["balanced_val"]["n"] = len(bal_rows)

    results["delta_acc"] = results["balanced_val"]["acc"] - results["longtail_val"]["acc"]
    results["delta_macro_f1"] = results["balanced_val"]["macro_f1"] - results["longtail_val"]["macro_f1"]

    out = Path(args.output_dir)
    ckpt_name = Path(args.checkpoint).stem
    save_json(out / f"distribution_diagnosis_{ckpt_name}.json", results)
    print("长尾验证集:", results["longtail_val"])
    print("均衡验证集:", results["balanced_val"])
    print("差值(均衡-长尾): acc %.4f, macro_f1 %.4f" % (results["delta_acc"], results["delta_macro_f1"]))


if __name__ == "__main__":
    main()
