"""回归测试：游动鱼提前量、实时锁定和夜间鱼影检测。"""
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
from petit_fish.core.types import FishShadowCandidate, FishingStats, Frame, PixelRect
from petit_fish.fishing.live import cast as live_cast
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.vision.fish_shadow import FishShadowDetector, _expand_night_box
from petit_fish.vision.roi import imread_unicode


class TestV0339(unittest.TestCase):
    def test_cast_leads_and_rejects_shadow_loss(self) -> None:
        cfg = load_config(root=ROOT)
        cfg.mode = type(cfg.mode).PATROL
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
        target = (640, 260)
        ctx.target_fish = FishShadowCandidate(PixelRect(620, 240, 40, 40), 0.9, False, 0.002, "fish_shadow")

        water = np.full((800, 1280, 3), (180, 130, 30), np.uint8)
        rod = imread_unicode(ROOT / "assets/templates/hud_rod.png")
        init_img = water.copy()
        init_img[723:773, 1128:1181] = rod
        ctx.last_frame = Frame(init_img)
        cast_img = water.copy()
        cast_img[723:773, 1196:1249] = rod
        cast_f = Frame(cast_img)

        clock = [0.0]

        def wait(dt: float) -> bool:
            clock[0] += max(dt, 0.05)
            return True

        ctx.wait_interruptible.side_effect = wait
        ctx.grab_frame.return_value = cast_f

        # 丢失目标后即使浮漂居中也不能确认抛竿。
        with patch("petit_fish.fishing.live.cast_marker", return_value=(640, 252)), \
                patch("petit_fish.fishing.live.solid_ring", return_value=True), \
                patch("petit_fish.fishing.live.follow_shadow", side_effect=[target, target]+[None]*12), \
                patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: clock[0]
            self.assertFalse(live_cast(ctx, target))
        self.assertEqual(ctx.stats.casts, 0)

        # 鱼影与浮漂重合后仍应向游动方向预瞄。
        clock[0] = 0.0
        ctx.input = MockInputController()
        ctx.target_fish = FishShadowCandidate(PixelRect(620, 240, 40, 40), 0.9, False, 0.002, "fish_shadow")
        seq = [(640, 260), (648, 260), (656, 260), (664, 260), (664, 260)]
        with patch("petit_fish.fishing.live.cast_marker", return_value=(664, 252)), \
                patch("petit_fish.fishing.live.solid_ring", return_value=False), \
                patch("petit_fish.fishing.live.follow_shadow", side_effect=seq + [None] * 10), \
                patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: clock[0]
            live_cast(ctx, target)
        moves = [e[2]["dx"] for e in ctx.input.events if e[1] == "move_relative"]
        self.assertTrue(any(dx > 0 for dx in moves))

    def test_expand_night_box_recovers_full_chromatic_silhouette(self) -> None:
        # 构造夜海 HSV(98,255,120) 与色度偏蓝、亮度接近海面的完整鱼体 (H=103,S=218,V=120) + 中心暗核
        hsv = np.zeros((120, 120, 3), np.uint8)
        hsv[:, :] = (98, 255, 120)
        cv2.ellipse(hsv, (60, 60), (26, 10), 0, 0, 360, (103, 218, 120), -1)
        cv2.ellipse(hsv, (60, 60), (8, 6), 0, 0, 360, (103, 218, 100), -1)
        wm = np.full((120, 120), 255, np.uint8)
        local_v = np.full((120, 120), 120, np.uint8)
        seed = PixelRect(52, 54, 16, 12)
        grown = _expand_night_box(seed, PixelRect(0, 0, 120, 120), hsv, wm, local_v, 98, 255)
        self.assertGreaterEqual(grown.w, 48, f"应沿相连色度鱼体补全鱼头鱼尾，got {grown}")
        self.assertLessEqual(grown.w, 60)

        # 同步确认 follow_shadow 在夜间色度补全后中心稳定在鱼体附近
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        big = np.full((800, 1280, 3), bgr[0, 0].tolist(), np.uint8)
        big[340:460, 580:700] = bgr
        pt = follow_shadow(Frame(big), (640, 400), shoal=False)
        self.assertIsNotNone(pt)
        assert pt is not None
        self.assertLess(abs(pt[0] - 640), 6)
        self.assertLess(abs(pt[1] - 400), 6)

    def test_high_contrast_night_fish_near_mask_edge_detected(self) -> None:
        cfg = load_config(root=ROOT)
        det = FishShadowDetector(cfg.fish_shadow, project_root=ROOT)
        hsv = np.zeros((600, 960, 3), np.uint8)
        hsv[:, :] = (98, 255, 130)
        # 紧贴人物左侧边缘构造明显深色鱼影（无浪花干扰）
        cv2.ellipse(hsv, (390, 315), (26, 15), 0, 0, 360, (103, 224, 82), -1)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        res = det.detect(Frame(bgr), max_y_ratio=0.56, patrol_sides=True)
        self.assertTrue(res.hit, "无浪花高对比夜间鱼影靠近人物遮罩边缘时仍应稳定检出")


if __name__ == "__main__":
    unittest.main()
