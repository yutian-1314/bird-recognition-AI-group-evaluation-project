"""生成剪枝实验图表：Accuracy-稀疏度曲线、因素贡献条形图。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    src = Path("results/pruning"); out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
    data = {}
    for f in src.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        data[(d["metric"], d["allocation"], d["recovery"], d["sparsity_target"])] = d

    # 图1: Accuracy-稀疏度曲线（恢复后，四种度量×分配组合里挑主要）
    plt.figure(figsize=(8, 5))
    combos = [("taylor", "global"), ("taylor", "per_layer"), ("magnitude", "global"), ("magnitude", "per_layer")]
    markers = {"global": "o", "per_layer": "s"}
    colors = {"taylor": "#d62728", "magnitude": "#1f77b4"}
    for metric, alloc in combos:
        xs, ys = [], []
        for sp in (0.5, 0.7, 0.9):
            d = data.get((metric, alloc, "finetune", sp)) or data.get((metric, alloc, "none", sp))
            if d:
                rec = d.get("recovered_val")
                xs.append(sp * 100)
                ys.append(rec["acc"] if rec else d["oneshot_val"]["acc"])
        if xs:
            plt.plot(xs, ys, marker=markers[alloc], color=colors[metric],
                     label=f"{metric}/{alloc}", linewidth=2)
    dense = next(iter(data.values()))["dense_val"]["acc"]
    plt.axhline(dense, color="gray", linestyle="--", label=f"dense({dense:.3f})")
    plt.xlabel("Sparsity (%)"); plt.ylabel("Val Accuracy")
    plt.title("Recovered Accuracy vs Sparsity (ViT-Tiny, seed42)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out / "pruning_acc_sparsity.png", dpi=200); plt.close()

    # 图2: 50% 稀疏恢复后各配置条形图
    plt.figure(figsize=(9, 5))
    labels, vals = [], []
    for metric in ("taylor", "magnitude"):
        for alloc in ("global", "per_layer"):
            d = data.get((metric, alloc, "finetune", 0.5))
            if d:
                labels.append(f"{metric}\n{alloc}")
                vals.append(d["recovered_val"]["acc"])
    bars = plt.bar(labels, vals, color=["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"])
    plt.axhline(dense, color="gray", linestyle="--", label=f"dense {dense:.3f}")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
    plt.ylabel("Val Accuracy"); plt.title("Recovered Accuracy at 50% Sparsity")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "pruning_50pct_bar.png", dpi=200); plt.close()
    print("figures saved to", out)


if __name__ == "__main__":
    main()
