"""最终测试评估与预测。只有本脚本允许读取 test/labels.csv。"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.amp import autocast

from src.config import load_config
from src.data import BirdDataset, build_transforms
from src.models import create_model
from src.utils import classify_metrics, get_device, save_json, timestamp


@torch.no_grad()
def run_eval(model, loader, device, amp):
    model.eval(); all_logits = []; all_labels = []; all_images = []
    for images, labels, paths in loader:
        images = images.to(device)
        with autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(images)
        all_logits.append(logits.cpu()); all_labels.append(labels); all_images.extend(paths)
    logits = torch.cat(all_logits); labels = torch.cat(all_labels)
    metrics = classify_metrics(logits, labels, 200) if bool((labels >= 0).all()) else {}
    return logits, labels, all_images, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--with-labels", action="store_true", help="仅在最终评估时启用，读取 test/labels.csv 计算 Accuracy")
    args = ap.parse_args()
    cfg = load_config(args.config); device = get_device(cfg.get("device", "auto"))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = create_model(ckpt["arch"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.to(device)
    ds = BirdDataset(args.data_root, Path(args.splits_dir) / "test.csv", build_transforms(cfg["data"]["image_size"], False))
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=cfg.get("num_workers", 4))
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    logits, _, images, metrics = run_eval(model, loader, device, amp)
    preds = logits.argmax(1).tolist()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "label"])
        for image, pred in zip(images, preds):
            w.writerow([image.replace("test/", "", 1), pred])
    if args.with_labels:
        labels_path = Path(args.data_root) / "test" / "labels.csv"
        with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
            truth = {r["image"]: int(r["label"]) for r in csv.DictReader(f)}
        y_true = torch.tensor([truth[p.replace("test/", "", 1)] for p in images])
        metrics = classify_metrics(logits, y_true, 200)
    metrics.update({"checkpoint": str(args.checkpoint), "timestamp": timestamp(), "with_labels": args.with_labels})
    save_json(out / "final_test_metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
