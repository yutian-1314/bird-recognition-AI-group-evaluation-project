"""汇总多种子 Baseline 日志。"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()
    rows = []
    for path in Path(args.logs_dir).glob("*_seed*.csv"):
        if "_smoke" in path.name:
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        best = df.loc[df.val_acc.idxmax()]
        arch = path.name.split("_seed")[0]
        seed = int(path.stem.split("_seed")[1])
        rows.append({"arch": arch, "seed": seed, "best_epoch": int(best.epoch), "train_acc": best.train_acc,
                     "val_acc": best.val_acc, "val_loss": best.val_loss, "val_macro_f1": best.get("val_macro_f1", float("nan"))})
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No baseline logs found"); return
    raw = pd.DataFrame(rows); raw.to_csv(out / "baseline_runs.csv", index=False)
    summary = raw.groupby("arch").agg({"val_acc": ["mean", "std"], "train_acc": ["mean", "std"], "val_macro_f1": ["mean", "std"]})
    summary.columns = ["_".join(c) for c in summary.columns]; summary.reset_index().to_csv(out / "baseline_summary.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
