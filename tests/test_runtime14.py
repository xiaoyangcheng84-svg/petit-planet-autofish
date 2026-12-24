"""实机资源的离线验证，使用独立互斥名和临时目录。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import uuid

import cv2
import numpy as np

from petit_fish.core.config import FishShadowConfig, load_config
from petit_fish.core.logger import DebugFrameArchiver
from petit_fish.core.types import Frame, PixelRect, FishShadowCandidate
from petit_fish.fishing.runner import SessionGuard
from petit_fish.fishing.live import trace_skip
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.roi import imread_unicode


class RuntimeTests(unittest.TestCase):
    def test_single_session_releases_for_next_run(self):
        name = "Local\\TestFish-" + uuid.uuid4().hex
        guard = SessionGuard(name)
        try:
            with self.assertRaisesRegex(RuntimeError, "F10"):
                SessionGuard(name)
        finally:
            guard.close()
        guard.close()
        SessionGuard(name).close()

    def test_error_cooldown_and_sample_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = DebugFrameArchiver(Path(tmp))
            image = np.full((90,160,3), 72, dtype=np.uint8)
            with patch("petit_fish.core.logger.time.monotonic", return_value=150) as now:
                self.assertTrue(archive.archive_error("drop_5", image).exists())
                self.assertIsNone(archive.archive_error("drop_5", image))
                self.assertTrue(archive.archive_error("empty_cast", image).exists())
                self.assertTrue(archive.offer_sample(image, "skip_drop_5"))
                archive.finish_samples()
                self.assertFalse(archive.offer_sample(image+10, "skip_empty_cast"))
                now.return_value = 175
                self.assertFalse(archive.offer_sample(image+1, "skip_drop_5"))
                now.return_value = 271
                self.assertTrue(archive.archive_error("drop_5", image).exists())
                self.assertTrue(archive.offer_sample(image+10, "skip_drop_5"))
                archive.finish_samples()
            self.assertEqual(len(list(Path(tmp, "samples").glob("*.png"))), 2)

    def test_skip_log_fields_and_opt_in(self):
        ctx = SimpleNamespace(config=load_config(extra_overrides={"mode":"farm"}),
                              target_fish=SimpleNamespace(label="river_blue"), collect_sample=MagicMock())
        f = Frame(np.full((360,640,3), (124,86,34), dtype=np.uint8))
        with self.assertLogs("petit_fish.live", level="INFO") as log:
            trace_skip(ctx, "drop_5", (160,100), frame=f, expected_x=155, missing=5)
        d = json.loads(log.output[0].split("target_skip ")[1])
        self.assertEqual((d["expected_x"],d["label"],d["missing"]), (155,"river_blue",5))
        self.assertEqual(d["delta_hsv"],[0,0,0])
        self.assertIn("clear", d)
        self.assertIn("water_ratio", d)
        ctx.collect_sample.assert_not_called()
        ctx.config.debug.collect_samples = True
        trace_skip(ctx, "drop_5", (160,100), frame=f)
        ctx.collect_sample.assert_called_once_with(f, "skip_drop_5")

    def test_optional_model_fresh_double_check_only_in_water(self):
        detector = FishShadowDetector(FishShadowConfig())
        candidate = FishShadowCandidate(PixelRect(240,100,32,20), .93, False, .002)
        crop = np.full((360,640,3), (124,86,34), dtype=np.uint8)
        water = np.full(crop.shape[:2], 255, np.uint8)
        detector._onnx = object()
        detector._detect_with_onnx = MagicMock(return_value=[candidate])

        def check(t):
            return detector._model_fallback(Frame(crop,timestamp=t), crop, PixelRect(0,0,640,360),
                                            water, river=False, farm=False, walking=False)

        with patch("petit_fish.vision.fish_shadow._attached_to_scenery", return_value=False) as attached:
            self.assertFalse(check(1.0))
            self.assertFalse(check(1.0))
            self.assertFalse(check(2.0))
            self.assertEqual(check(2.1),[candidate])
            attached.return_value = True
            self.assertFalse(check(2.2))
            attached.return_value = False
            self.assertFalse(check(2.3))
            water[70:140,230:280] = 0
            self.assertFalse(check(2.4))
            detector._detect_with_onnx.side_effect = RuntimeError("fake")
            self.assertFalse(check(2.5))
            self.assertIsNone(detector._onnx)

    def test_cv_hit_has_priority_over_model(self):
        detector = FishShadowDetector(FishShadowConfig())
        path = next((Path(__file__).parent/"fixtures/photos/codex_01a29d07").glob("05_*.png"))
        detector._onnx = object()
        detector._detect_with_onnx = MagicMock(return_value=[])
        self.assertTrue(detector.detect(Frame(imread_unicode(path))).hit)
        detector._detect_with_onnx.assert_not_called()
