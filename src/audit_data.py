"""数据审计：类别、重复、图像质量与可选标注。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def dhash(im: Image.Image) -> str:
    im = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = list(im.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (px[y * 9 + x] > px[y * 9 + x + 1])
    return f"{bits:016x}"


def pct(values):
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {
        "min": float(a.min()), "p05": float(np.percentile(a, 5)),
        "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def audit_split(root: Path, split: str):
    base = root / split
    labels_path = base / "labels.csv"
    rows = []
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    counts = Counter(int(r["label"]) for r in rows if str(r["label"]).strip())
    records = []
    hash_groups = defaultdict(list)
    dhash_groups = defaultdict(list)
    dims, mask_cov, box_area = [], [], []
    bad_images, bad_masks, bad_boxes = [], [], []
    image_files = sorted((base / "images").glob("*"))
    for r in rows:
        rel = r["image"]
        path = base / rel
        try:
            with Image.open(path) as im:
                im.load()
                rgb = im.convert("RGB")
                dims.append(im.size)
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                dh = dhash(rgb)
                label = int(r["label"]) if str(r["label"]).strip() else -1
                hash_groups[sha].append((rel, label))
                dhash_groups[dh].append((rel, label))
                records.append({"image": rel, "label": label, "sha256": sha, "dhash": dh, "mode": im.mode, "width": im.width, "height": im.height})
        except Exception as exc:
            bad_images.append({"image": rel, "error": str(exc)})
        stem = path.stem
        mask_path = base / "optional" / "masks" / f"{stem}.png"
        try:
            with Image.open(mask_path) as m:
                m.load()
                vals = set(m.getdata())
                if not vals.issubset({0, 255}):
                    bad_masks.append({"image": rel, "error": "non_binary", "values": sorted(vals)[:10]})
                hist = m.histogram()
                mask_cov.append(sum(hist[1:]) / (m.width * m.height))
        except Exception as exc:
            bad_masks.append({"image": rel, "error": str(exc)})
        box_path = base / "optional" / "boxes_yolo" / f"{stem}.txt"
        try:
            lines = [x for x in box_path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
            if len(lines) != 1:
                bad_boxes.append({"image": rel, "error": "line_count", "count": len(lines)})
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    bad_boxes.append({"image": rel, "error": "field_count"})
                    continue
                cid, cx, cy, w, h = map(float, parts)
                if cid != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    bad_boxes.append({"image": rel, "error": "range"})
                box_area.append(w * h)
        except Exception as exc:
            bad_boxes.append({"image": rel, "error": str(exc)})
    exact_dups = [v for v in hash_groups.values() if len(v) > 1]
    near_dups = [v for v in dhash_groups.values() if len(v) > 1]
    conflicts = [v for v in exact_dups if len({x[1] for x in v}) > 1]
    return {
        "split": split, "samples": len(rows), "classes": len(counts),
        "class_count_distribution": dict(Counter(counts.values())),
        "class_counts": dict(sorted(counts.items())),
        "image_files": len(image_files), "bad_images": bad_images,
        "non_rgb": [r for r in records if r["mode"] != "RGB"],
        "image_size": pct([min(s) for s in dims]),
        "aspect_ratio": pct([w / h for w, h in dims]),
        "exact_duplicate_groups": len(exact_dups), "exact_duplicate_images": sum(map(len, exact_dups)),
        "dhash_duplicate_groups": len(near_dups), "label_conflict_groups": len(conflicts),
        "mask_foreground_ratio": pct(mask_cov), "box_area": pct(box_area),
        "bad_masks": bad_masks, "bad_boxes": bad_boxes,
    }, records, exact_dups, conflicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()
    root = Path(args.data_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report, records, exact_dups, conflicts = {}, [], [], []
    for split in ("train", "test"):
        if not (root / split).exists():
            continue
        rep, rec, dup, conf = audit_split(root, split)
        report[split] = rep
        if split == "train":
            records, exact_dups, conflicts = rec, dup, conf
    (out / "data_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "duplicate_groups.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["group_id", "image", "label"])
        for i, group in enumerate(exact_dups):
            for image, label in group:
                w.writerow([f"dup_{i:04d}", image, label])
    with (out / "label_conflicts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["group_id", "image", "label"])
        for i, group in enumerate(conflicts):
            for image, label in group:
                w.writerow([f"conflict_{i:04d}", image, label])
    lines = ["# BirdLab200 数据审计", ""]
    for split, rep in report.items():
        lines += [f"## {split}", f"- 样本数：{rep['samples']}", f"- 类别数：{rep['classes']}",
                  f"- 完全重复组：{rep['exact_duplicate_groups']}，冲突组：{rep['label_conflict_groups']}",
                  f"- 损坏图像：{len(rep['bad_images'])}，Mask 异常：{len(rep['bad_masks'])}，Box 异常：{len(rep['bad_boxes'])}",
                  f"- Mask 前景占比中位数：{rep['mask_foreground_ratio'].get('median', 0):.4f}",
                  f"- Box 面积中位数：{rep['box_area'].get('median', 0):.4f}", ""]
    (out / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
