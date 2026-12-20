"""通用工具：随机种子、设备、指标、日志和 checkpoint。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_hashes(splits_dir: str | Path) -> dict[str, str]:
    out = {}
    for name in ("train.csv", "val.csv", "test.csv"):
        p = Path(splits_dir) / name
        out[name] = sha256_file(p) if p.exists() else "MISSING"
    return out


@torch.no_grad()
def classify_metrics(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, float]:
    labels = labels.to(logits.device)
    pred = logits.argmax(dim=1)
    acc = (pred == labels).float().mean().item()
    y_true = labels.detach().cpu().numpy()
    y_pred = pred.detach().cpu().numpy()
    labels_idx = list(range(num_classes))
    macro_f1 = f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)
    return {"acc": float(acc), "macro_f1": float(macro_f1)}


class CsvLogger:
    """逐 epoch 追加写 CSV，字段稳定且不覆盖历史。"""

    def __init__(self, path: str | Path, fieldnames: Iterable[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row: dict) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


def save_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_checkpoint(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
