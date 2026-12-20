"""清洗训练集并生成固定、分组、分层的 train/val/test 清单。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit_data import audit_split


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "label", "group_id", "split"])
        w.writeheader(); w.writerows(rows)


def prepare(data_root: Path, splits_dir: Path, seed: int = 42, val_ratio: float = 0.2):
    _, records, exact_dups, conflicts = audit_split(data_root, "train")
    conflict_images = {image for group in conflicts for image, _ in group}
    # 同标签重复保留一张；冲突组整体隔离。
    seen = set(); cleaned = []
    for r in records:
        if r["image"] in conflict_images:
            continue
        if r["sha256"] in seen:
            continue
        seen.add(r["sha256"])
        cleaned.append(r)
    # 用 dHash 并查集把近似重复图片归组，避免验证集泄漏。
    parent = {r["image"]: r["image"] for r in cleaned}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    by_hash = defaultdict(list)
    for r in cleaned: by_hash[(r["label"], r["dhash"])].append(r["image"])
    for group in by_hash.values():
        for x in group[1:]: union(group[0], x)
    for r in cleaned: r["group_id"] = find(r["image"])
    # 按类别分层，按组分配验证集。
    rng = random.Random(seed)
    by_class = defaultdict(lambda: defaultdict(list))
    for r in cleaned: by_class[r["label"]][r["group_id"]].append(r)
    train_rows, val_rows = [], []
    for label, groups in sorted(by_class.items()):
        group_ids = list(groups); rng.shuffle(group_ids)
        total = sum(len(groups[g]) for g in group_ids)
        target = max(1, round(total * val_ratio)) if total >= 2 else 0
        chosen = set(); count = 0
        for gid in group_ids:
            if count >= target: break
            chosen.add(gid); count += len(groups[gid])
        for gid in group_ids:
            dest = val_rows if gid in chosen else train_rows
            for r in groups[gid]:
                dest.append({"image": f"train/{r['image']}", "label": r["label"], "group_id": r["group_id"], "split": "val" if gid in chosen else "train"})
    # 测试清单只读取 sample_submission 或图片名，不读取测试标签。
    test_rows = []
    sample = data_root / "test" / "sample_submission.csv"
    if sample.exists():
        with sample.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                p = data_root / "test" / r["image"]
                test_rows.append({"image": f"test/{r['image']}", "label": "", "group_id": hashlib.sha256(p.read_bytes()).hexdigest()[:16], "split": "test"})
    else:
        for p in sorted((data_root / "test" / "images").glob("*")):
            test_rows.append({"image": f"test/images/{p.name}", "label": "", "group_id": hashlib.sha256(p.read_bytes()).hexdigest()[:16], "split": "test"})
    write_csv(splits_dir / "train.csv", train_rows)
    write_csv(splits_dir / "val.csv", val_rows)
    write_csv(splits_dir / "test.csv", test_rows)
    print(f"cleaned={len(cleaned)} train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    args = ap.parse_args()
    prepare(Path(args.data_root), Path(args.splits_dir), args.seed, args.val_ratio)


if __name__ == "__main__":
    main()
