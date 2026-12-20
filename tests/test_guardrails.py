"""基础护栏测试：测试标签隔离、划分可复现、日志字段完整。"""
from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from src.prepare_data import prepare

ROOT = Path(__file__).resolve().parents[1]


class GuardrailTests(unittest.TestCase):
    def test_only_final_eval_reads_test_labels(self):
        allowed = {"final_eval.py"}
        for path in (ROOT / "src").glob("*.py"):
            if path.name in allowed:
                continue
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("test/labels.csv", text, path.name)
            self.assertNotIn("test\" / \"labels.csv", text, path.name)

    def test_split_reproducible(self):
        data_root = ROOT / ".smoke_data" / "AI组最终考核"
        if not data_root.exists():
            self.skipTest("smoke dataset not present")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            prepare(data_root, out, seed=42, val_ratio=0.2)
            for name in ("train.csv", "val.csv", "test.csv"):
                a = hashlib.sha256((out / name).read_bytes()).hexdigest()
                b = hashlib.sha256((ROOT / "splits" / "smoke" / name).read_bytes()).hexdigest()
                self.assertEqual(a, b, name)

    def test_no_group_overlap(self):
        train = ROOT / "splits" / "train.csv"
        val = ROOT / "splits" / "val.csv"
        if not train.exists() or not val.exists():
            self.skipTest("formal splits not present")
        with train.open(encoding="utf-8-sig") as f:
            train_groups = {r["group_id"] for r in csv.DictReader(f)}
        with val.open(encoding="utf-8-sig") as f:
            val_groups = {r["group_id"] for r in csv.DictReader(f)}
        self.assertFalse(train_groups & val_groups)

    def test_log_fields(self):
        path = ROOT / "logs" / "smoke" / "resnet18_seed42_smoke.csv"
        if not path.exists():
            self.skipTest("smoke log not present")
        with path.open(encoding="utf-8") as f:
            fields = set(csv.DictReader(f).fieldnames or [])
        required = {"epoch", "train_loss", "val_loss", "train_acc", "val_acc", "learning_rate", "epoch_time", "timestamp"}
        self.assertTrue(required.issubset(fields))


if __name__ == "__main__":
    unittest.main()
