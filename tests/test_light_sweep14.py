"""使用独立进程复核七档曝光，避免沿用先前测试中的缓存或模拟对象。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ExposureRegression(unittest.TestCase):
    def test_seven_exposures_and_negative_modes(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sweep.json"
            subprocess.run([sys.executable, str(root/"scripts/compare_light14.py"), "--src", str(root/"src"),
                            "--out", str(output)], cwd=root, check=True, timeout=240)
            result = json.loads(output.read_text("utf-8"))
        self.assertEqual(len(result["by_gain"]), 7)
        self.assertEqual(result["total"]["target_count"], 112)
        self.assertEqual(result["total"]["negative_checks"], 63)
        self.assertEqual(result["total"]["false_positive"], 0)
        self.assertEqual(result["total"]["drops_near"], 14)
        self.assertEqual(result["total"]["tracking_near"], 112)
        self.assertGreaterEqual(result["total"]["detected"], 111)
        self.assertEqual(result["by_gain"]["1.0"]["detected"], 16)
        for item in result["rows"]:
            if item["gain"] != .75 or item["photo"] != 1:
                self.assertTrue(all(item.get("detected", [])), item)
            if item["photo"] == 4 and item["gain"] != .75:
                self.assertTrue(item["walking_04"], item)
