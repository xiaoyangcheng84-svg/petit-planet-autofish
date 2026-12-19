"""回归测试：align() 对中近水区启用局部续锁、容忍短时浪花闪烁与单帧 HUD 抖动，同时拒绝真正消失的目标。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import FishShadowCandidate, FishingMode, Frame, PixelRect, RecognitionResult
from petit_fish.fishing.live import align
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fishing_hud import Hud


class TestV0340(unittest.TestCase):
    def _make_ctx(self):
        cfg = load_config(root=ROOT)
        cfg.mode = FishingMode.PATROL
        ctx = MagicMock()
        ctx.config = cfg
        ctx.input = MockInputController()
        ctx.is_stopped.return_value = False
        ctx.wait_interruptible.return_value = True
        ctx.last_frame = Frame(np.zeros((800, 1280, 3), np.uint8))
        ctx.grab_frame.return_value = ctx.last_frame
        ctx.target_fish = FishShadowCandidate(PixelRect(610, 290, 60, 40), 0.9, False, 0.002, "fish_shadow")
        return ctx

    def test_midwater_align_recovers_via_follow_shadow(self) -> None:
        ctx = self._make_ctx()
        target = (640, 310)  # y=0.3875 > 0.235（旧版此处不走 follow_shadow 会直接丢鱼跑开）
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.live._find_fish", return_value=RecognitionResult(False, detail={"candidates": []})), \
                patch("petit_fish.fishing.live.follow_shadow", return_value=(645, 312)) as fs:
            aligned = align(ctx, target, use_current=True)
        self.assertEqual(aligned, (645, 312))
        self.assertGreaterEqual(fs.call_count, 1)

    def test_align_survives_3_frame_flicker_and_single_hud_unknown(self) -> None:
        ctx = self._make_ctx()
        cand = FishShadowCandidate(PixelRect(610, 290, 60, 40), 0.9, False, 0.002, "fish_shadow")
        empty = RecognitionResult(False, detail={"candidates": []})
        hit = RecognitionResult(True, detail={"candidates": [cand]})
        with patch("petit_fish.fishing.live.classify_hud", side_effect=[Hud.UNKNOWN, Hud.READY, Hud.READY, Hud.READY, Hud.READY]), \
                patch("petit_fish.fishing.live._find_fish", side_effect=[empty, empty, empty, hit]), \
                patch("petit_fish.fishing.live.follow_shadow", return_value=None):
            aligned = align(ctx, (640, 310), use_current=True)
        self.assertEqual(aligned, (640, 310))

    def test_align_still_aborts_when_fish_truly_vanishes(self) -> None:
        ctx = self._make_ctx()
        empty = RecognitionResult(False, detail={"candidates": []})
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.live._find_fish", return_value=empty), \
                patch("petit_fish.fishing.live.follow_shadow", return_value=None):
            self.assertIsNone(align(ctx, (640, 310), use_current=True))


if __name__ == "__main__":
    unittest.main()
