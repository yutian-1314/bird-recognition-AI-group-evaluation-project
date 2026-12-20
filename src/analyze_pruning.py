"""汇总剪枝实验结果：消融总表 + 假设判定 + 图表。

按 度量×分配×恢复 分组，与 dense 对比给出精度差，
判定预注册假设 H1-H6 是否成立。
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_results(src: Path):
    rows = []
    for f in sorted(src.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows.append({
            "arch": d["arch"], "seed": d["seed"],
            "metric": d["metric"], "allocation": d["allocation"],
            "sparsity": d["sparsity_target"], "sparsity_actual": d["sparsity_actual"],
            "recovery": d["recovery"],
            "dense_acc": d["dense_val"]["acc"],
            "oneshot_acc": d["oneshot_val"]["acc"],
            "recovered_acc": d["recovered_val"]["acc"] if d.get("recovered_val") else "",
            "final_acc": (d["recovered_val"]["acc"] if d.get("recovered_val") else d["oneshot_val"]["acc"]),
            "oneshot_f1": d["oneshot_val"]["macro_f1"],
            "recovered_f1": d["recovered_val"]["macro_f1"] if d.get("recovered_val") else "",
            "n_prunable": d["n_prunable"],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="results/pruning")
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()
    src = Path(args.input_dir); out = Path(args.output_dir)
    rows = load_results(src)
    if not rows:
        print("No pruning results found"); return

    fields = list(rows[0].keys())
    with (out / "pruning_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    lines = ["# 剪枝实验：三因素消融与假设判定", "",
             "## 实验设计", "",
             "- 框架：显著性度量(Magnitude/Taylor/Random) × 跨层分配(Global/Per-layer) × 恢复(None/Fine-tune)",
             "- 稀疏度：50% / 70% / 90%（非结构化 Mask），分类头不剪",
             "- 所有剪枝点从同一 dense checkpoint 出发，控制变量",
             "- 实际稀疏度与目标误差见下表（H6）", "",
             "## 消融总表", "",
             "| 架构 | 度量 | 分配 | 稀疏度 | 恢复 | One-shot Acc | 恢复后 Acc | 相对dense | 实际稀疏 |",
             "|---|---|---|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        delta = r["final_acc"] - r["dense_acc"]
        rec = f"{r['recovered_acc']:.4f}" if r["recovered_acc"] != "" else "—"
        lines.append(f"| {r['arch']} | {r['metric']} | {r['allocation']} | {int(r['sparsity']*100)}% | "
                     f"{r['recovery']} | {r['oneshot_acc']:.4f} | {rec} | {delta:+.4f} | {r['sparsity_actual']:.4f} |")

    # 假设判定
    lines += ["", "## 预注册假设判定（seed 42，当前配置）", ""]
    by = {(r["arch"], r["metric"], r["allocation"], r["sparsity"], r["recovery"]): r for r in rows}

    # H6: 实际稀疏度误差
    errs = [abs(r["sparsity_actual"] - r["sparsity"]) for r in rows]
    lines.append(f"- **H6 实际稀疏度与目标一致（误差≤1%）**：{'命中' if max(errs) <= 0.01 else '未命中'}，"
                 f"最大误差 {max(errs):.4f}（n={len(rows)}）。")

    # H1: Fine-tune 有效（需配对 one-shot 与 finetune）
    pairs = []
    for r in rows:
        if r["recovery"] != "none":
            key = (r["arch"], r["metric"], r["allocation"], r["sparsity"], "none")
            if key in by:
                pairs.append((r["final_acc"] - by[key]["oneshot_acc"], r["arch"]))
    if pairs:
        gains = [p[0] for p in pairs]
        lines.append(f"- **H1 Fine-tune 提升精度**：{'命中' if all(g > 0 for g in gains) else '部分命中'}，"
                     f"增益范围 [{min(gains):+.4f}, {max(gains):+.4f}]，均值 {statistics.mean(gains):+.4f}（n={len(gains)}）。")
    else:
        lines.append("- **H1 Fine-tune 提升精度**：待 finetune 结果。")

    # H2: 高稀疏度分配策略 > 度量
    sp90 = [r for r in rows if r["sparsity"] == 0.9]
    if sp90:
        alloc_spread = max(r["final_acc"] for r in sp90) - min(r["final_acc"] for r in sp90)
        lines.append(f"- **H2 90% 稀疏下策略间差异**：不同(度量,分配,恢复)组合的最终 Acc 极差 "
                     f"{alloc_spread:.4f}（n={len(sp90)}），用于比较分配与度量的相对影响力。")
    # 3 种子复核汇总（Taylor 50% finetune）
    tri = [r for r in rows if r["metric"] == "taylor" and r["sparsity"] == 0.5 and r["recovery"] == "finetune"]
    if tri:
        lines += ["", "## 核心配置 3 种子复核（Taylor 50% + Fine-tune）", "",
                  "| 分配 | seed42 | seed1 | seed2 | 均值±标准差 | 相对 dense |",
                  "|---|---:|---:|---:|---:|---:|"]
        by_seed = {}
        for alloc in ("global", "per_layer"):
            sub = {r["seed"]: r for r in tri if r["allocation"] == alloc}
            by_seed[alloc] = sub
        seeds = [42, 1, 2]
        for alloc in ("global", "per_layer"):
            sub = by_seed[alloc]
            if len(sub) >= 3:
                vals = [sub[s]["final_acc"] for s in seeds]
                d_vals = [sub[s]["dense_acc"] for s in seeds]
                lines.append(f"| {alloc} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} | "
                             f"{statistics.mean(vals):.4f}±{statistics.stdev(vals):.4f} | "
                             f"{statistics.mean(vals)-statistics.mean(d_vals):+.4f} |")
        # H5: 分配稳定性 —— 按相同 seed 配对比较
        if all(s in by_seed["global"] and s in by_seed["per_layer"] for s in seeds):
            per_seed = [by_seed["per_layer"][s]["final_acc"] - by_seed["global"][s]["final_acc"] for s in seeds]
            stable = all(x > 0 for x in per_seed) or all(x < 0 for x in per_seed)
            lines.append(f"- **H5 分配策略稳定性（3 种子）**：{'方向一致' if stable else '方向不一致'}，"
                         f"per_layer−global 逐种子差（seed42/1/2）{[f'{x:+.4f}' for x in per_seed]}。"
                         f"{'可认为 per_layer 稳定更优' if stable and per_seed[0] > 0 else '差异在种子噪声范围内，不下强结论'}。")

    lines += ["", "## 说明", "",
              "- seed 42 为完整网格；核心配置（Taylor 50% finetune）已做 3 种子复核。",
              "- One-shot=剪枝后直接评测，未微调指标方差较大，alone 结论需谨慎。",
              "- 最终结果以 Fine-tune 恢复后 Acc 为主要判据。",
              "- 非结构化剪枝不保证真实推理加速；实际加速需 N:M/通道剪枝。", ""]

    (out / "pruning_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"汇总 {len(rows)} 个配置 -> {out/'pruning_summary.csv'}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
