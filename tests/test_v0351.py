"""回归测试（v0.3.51）：长按镜头拉近后的鱼影识别与不误收鱼钩。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import FishShadowCandidate, FishingMode, FishingStats, Frame, PixelRect
from petit_fish.fishing.live import cast as live_cast
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow, ring_geometry, solid_ring
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import cast_marker
from petit_fish.vision.roi import imread_unicode


class TestV0351(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(root=ROOT)
        self.cfg.mode = FishingMode.PATROL
        self.rod = imread_unicode(ROOT / "assets/templates/hud_rod.png")
        self.float = imread_unicode(ROOT / "assets/templates/cast_float.png")

    def _frame_with_marker(self, scale: float, solid: bool):
        img = np.full((800, 1280, 3), (140, 98, 4), np.uint8)
        center = (700, 320)
        tpl = cv2.resize(self.float, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        x0 = center[0] - tpl.shape[1] // 2
        y0 = center[1] - tpl.shape[0] // 2
        img[y0:y0+tpl.shape[0], x0:x0+tpl.shape[1]] = tpl[:800-y0, :1280-x0]
        ring_center = (center[0], center[1] + round(10 * scale))
        rx, ry = round(58 * scale), round(36 * scale)
        if solid:
            cv2.ellipse(img, ring_center, (rx, ry), 0, 0, 360, (245, 245, 245), max(2, round(3*scale)))
        else:
            for a in range(0, 360, 15):
                cv2.ellipse(img, ring_center, (rx, ry), 0, a, a + 6, (245, 245, 245), 2)
        return Frame(img), center, (rx, ry)

    def test_zoomed_marker_and_big_solid_ring_are_recognized(self):
        # 长按抛竿镜头拉近，浮漂图标与实线圈同步放大约 1.6 倍。
        frame, center, (rx, ry) = self._frame_with_marker(1.6, solid=True)
        marker = cast_marker(frame)
        self.assertIsNotNone(marker)
        self.assertLess(np.hypot(marker[0] - center[0], marker[1] - center[1]), 5)
        ring = ring_geometry(frame, marker, high_bank=True)
        self.assertIsNotNone(ring, "放大后的实线圈仍应识别为可抛竿实线圈")
        self.assertGreater(ring[2], 72)
        self.assertGreater(ring[3], 32)

    def test_zoomed_dashed_ring_is_still_rejected(self):
        frame, center, _ = self._frame_with_marker(1.6, solid=False)
        marker = cast_marker(frame)
        self.assertIsNotNone(marker)
        self.assertFalse(solid_ring(frame, marker))

    def test_teal_river_fish_is_tracked_during_zoom(self):
        # 青绿河面 (H≈86) 上的青蓝鱼身 (H≈96) 比水面略偏蓝；旧色相下限 102 会漏掉并漂到岸边。
        hsv = np.zeros((800, 1280, 3), np.uint8)
        hsv[:, :] = (86, 222, 112)
        cv2.ellipse(hsv, (640, 410), (46, 20), 0, 0, 360, (96, 236, 112), -1)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        tracked = follow_shadow(frame, (640, 410), False, river=True)
        self.assertIsNotNone(tracked)
        self.assertLess(np.hypot(tracked[0] - 640, tracked[1] - 410), 8)

    def test_river_fish_under_bright_ring_is_detected(self):
        # 河面画一条青蓝鱼身，再用白色实线圈和浮漂图标遮住一部分。
        hsv = np.zeros((600, 960, 3), np.uint8)
        hsv[:, :] = (86, 222, 118)
        cv2.ellipse(hsv, (480, 232), (42, 18), 0, 0, 360, (96, 236, 116), -1)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.ellipse(img, (480, 244), (58, 36), 0, 0, 360, (245, 245, 245), 4)
        tpl = cv2.resize(self.float, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_AREA)
        y0, x0 = 244 - tpl.shape[0] // 2, 480 - tpl.shape[1] // 2
        img[y0:y0+tpl.shape[0], x0:x0+tpl.shape[1]] = tpl
        det = FishShadowDetector(self.cfg.fish_shadow, project_root=ROOT)
        res = det.detect(Frame(img), max_y_ratio=.68, river=True)
        self.assertTrue(res.hit)
        cands = res.detail.get("candidates", [])
        self.assertTrue(any(c.label == "river_blue" and
                            np.hypot(c.center[0] - 480, c.center[1] - 232) < 16 for c in cands),
                        f"白圈遮挡下仍应识别出河鱼，got {[(c.label, c.center) for c in cands]}")

    def test_edge_lock_does_not_survive_lost_shadow(self):
        cfg = load_config(root=ROOT)
        cfg.mode = FishingMode.PATROL
        cfg.cast.use_power_bar = False
        cfg.cast.min_hold_ms = 240
        cfg.cast.max_hold_ms = 900
        cfg.cast.cast_settle_ms = 0
        ctx = MagicMock()
        ctx.config = cfg
        ctx.stats = FishingStats()
        ctx.cast_failures = 0
        ctx.skip_fish_until = 0.0
        ctx.is_stopped.return_value = False
        ctx.input = MockInputController()
        ctx.river = None
        target = (640, 260)
        ctx.target_fish = FishShadowCandidate(PixelRect(620, 240, 40, 40), 0.9, False, 0.002, "fish_shadow")
        water = np.full((800, 1280, 3), (140, 98, 4), np.uint8)
        init_img = water.copy()
        init_img[723:773, 1128:1181] = self.rod
        ctx.last_frame = Frame(init_img)
        cast_img = water.copy()
        cast_img[723:773, 1196:1249] = self.rod
        ctx.grab_frame.return_value = Frame(cast_img)
        clock = [0.0]

        def wait(dt: float) -> bool:
            clock[0] += max(dt, 0.05)
            return True

        ctx.wait_interruptible.side_effect = wait
        # 鱼影紧贴实线圈边缘（near_enough 成立、inside 不成立）：已经对准但没锁死；
        # 目标消失且没有新的落水证据时，不能把旧坐标算作已命中。
        edge_target = (640, 300)
        seq = [edge_target] * 10 + [None] * 20
        with patch("petit_fish.fishing.live.cast_marker", return_value=(640, 252)), \
                patch("petit_fish.fishing.live.solid_ring", return_value=True), \
                patch("petit_fish.fishing.live.follow_shadow", side_effect=seq), \
                patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: clock[0]
            self.assertFalse(live_cast(ctx, target))
        self.assertEqual(ctx.stats.casts, 0)

    def test_cast_lost_without_ever_locking_still_rejected(self):
        cfg = load_config(root=ROOT)
        cfg.mode = FishingMode.PATROL
        cfg.cast.use_power_bar = False
        cfg.cast.min_hold_ms = 240
        cfg.cast.max_hold_ms = 520
        cfg.cast.cast_settle_ms = 0
        ctx = MagicMock()
        ctx.config = cfg
        ctx.stats = FishingStats()
        ctx.cast_failures = 0
        ctx.skip_fish_until = 0.0
        ctx.is_stopped.return_value = False
        ctx.input = MockInputController()
        ctx.river = None
        target = (640, 260)
        ctx.target_fish = FishShadowCandidate(PixelRect(620, 240, 40, 40), 0.9, False, 0.002, "fish_shadow")
        water = np.full((800, 1280, 3), (140, 98, 4), np.uint8)
        init_img = water.copy()
        init_img[723:773, 1128:1181] = self.rod
        ctx.last_frame = Frame(init_img)
        cast_img = water.copy()
        cast_img[723:773, 1196:1249] = self.rod
        ctx.grab_frame.return_value = Frame(cast_img)
        clock = [0.0]

        def wait(dt: float) -> bool:
            clock[0] += max(dt, 0.05)
            return True

        ctx.wait_interruptible.side_effect = wait
        with patch("petit_fish.fishing.live.cast_marker", return_value=(640, 252)), \
                patch("petit_fish.fishing.live.solid_ring", return_value=False), \
                patch("petit_fish.fishing.live.follow_shadow", side_effect=[None] * 30), \
                patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: clock[0]
            self.assertFalse(live_cast(ctx, target))
        self.assertEqual(ctx.stats.casts, 0)


if __name__ == "__main__":
    unittest.main()
