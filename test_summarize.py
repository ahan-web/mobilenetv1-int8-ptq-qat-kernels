"""Run the summary against isolated copies of the archived tables."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = Path(__file__).resolve().parent
        shutil.copy(source / "summarize.py", self.root)
        shutil.copytree(source / "reference", self.root / "reference")

    def summary(self):
        return subprocess.run([sys.executable, "-X", "utf8", "-O", "summarize.py"], cwd=self.root,
                              capture_output=True, encoding="utf-8")

    def test_archive(self):
        result = self.summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        for line in ("9 / 9", "B 0.03606 -> 0.03446 (-4.44%)",
                     "D 0.03574 -> 0.03291 (-7.92%)", "E 0.10207 -> 0.09854 (-3.46%)",
                     "All 0.05796 -> 0.05530 (-4.58%)", "+0.0600 -0.0344 +0.1544",
                     "보정 후 정확도 상승/하락/동일 5 2 2",
                     "builtin E−D -0.0067%p", "XNNPACK E−D +0.1467%p",
                     "검증 쌍 45000 예측 변경 174 동점 포함 148"):
            self.assertIn(line, result.stdout)

    def test_invalid_archive(self):
        for name, field, value in [
            ("mean_residual_components", "role", "D"),  # duplicate D, missing B
            ("mean_residual_components", "seed", "3"),
            ("mean_residual_components", "site", "pw"),
            ("mean_residual_components", "split", "calibration"),
            ("mean_residual_components", "MSE", "0"),
            ("mean_residual_components", "MSE", "NaN"),
            ("mean_residual_components", "residual_MSE_using_calibration_mean", "-1"),
            ("mean_residual_components", "residual_MSE_using_calibration_mean", "Infinity"),
            ("kernel_output_comparison", "changed_predictions", "17"),
            ("prediction_changes", "builtin_probability_top_tie", ""),
            ("prediction_changes", "split_position", "0333"),  # same as the next row
            ("model_accuracy", "samples", "9999"),
            ("model_accuracy", "additional_epochs", "10"),
            ("confirmatory_CE_tests", "wrong_to_correct", "-1"),
            ("confirmatory_CE_tests", "correct_to_wrong", "5000"),
            ("confirmatory_CE_tests", "accuracy_change_pp", "0.1"),
            ("test_pairs", "difference_pp", "0.1"),
        ]:
            with self.subTest(table=name, field=field, value=value):
                path = self.root / "reference" / (name + ".csv")
                original = path.read_bytes()
                with path.open(encoding="utf-8") as stream:
                    records = list(csv.DictReader(stream))
                row = next(r for r in records if name != "test_pairs" or r["comparison"] == "E-D")
                row[field] = value
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=records[0])
                    writer.writeheader()
                    writer.writerows(records)
                result = self.summary()
                path.write_bytes(original)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ValueError", result.stderr)
