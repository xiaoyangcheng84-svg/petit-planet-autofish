"""回归测试：近距短斜线识别、转动卷轮环复核与中文界面文本映射。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from petit_fish.core.types import Frame
from petit_fish.gui.labels import activity_text, overlay_text, route_names
from petit_fish.vision.fishing_hud import Hud, classify_hud
from petit_fish.vision.line_color import LineTracker


class TestV0338(unittest.TestCase):
    def test_short_diagonal_line_requires_reel_confirmed(self) -> None:
        cases = (
            ("red", (159, 104, 223)),
            ("yellow", (138, 240, 210)),
            ("white", (245, 226, 138)),
        )
        for expected, bgr in cases:
            im = np.full((324, 576, 3), (164, 146, 55), np.uint8)
            cv2.line(im, (354, 198), (424, 119), bgr, 1, cv2.LINE_AA)
            frame = Frame(im, 1.0)
            self.assertEqual(LineTracker().read(frame, reel_confirmed=False).color, "unknown")
            reading = LineTracker().read(frame, reel_confirmed=True)
            self.assertEqual(reading.color, expected, f"短斜线 {bgr} 在 reel_confirmed=True 时应识别为 {expected}")

    def test_rotating_reel_ring_classified_as_reel(self) -> None:
        # 构造右下角卷轮外环：白像素总数介于 890..1059（手柄转动移出固定框），但白色圆环与空心轮毂完整
        im = np.zeros((720, 1280, 3), np.uint8)
        ox, oy = 1280 - 184, 708 - 79
        cv2.circle(im, (ox + 126, oy + 41), 19, (255, 255, 255), 9)
        # 底部按键提示区留足亮点满足 countNonZero(keys[68:, 112:141]) >= 28
        cv2.rectangle(im, (ox + 115, oy + 70), (ox + 137, oy + 76), (255, 255, 255), -1)
        frame = Frame(im, 1.0)
        self.assertEqual(classify_hud(frame), Hud.REEL)

    def test_gui_labels_translate_common_logs_and_overlays(self) -> None:
        self.assertIn("红线", activity_text("23:11:28 [INFO] [petit_fish.live] 卷轮 鱼线=red 动作=red_stop_hold"))
        self.assertIn("金边鱼", activity_text("23:11:15 [INFO] [petit_fish.nav.coastline] 沿岸锁定 gold_fish (1, 2)"))
        self.assertIn("上岸", activity_text("23:11:32 [INFO] [petit_fish.live] 收线结果=caught 卷轮=True"))
        self.assertIn("桥或码头", activity_text("22:53:52 [INFO] [petit_fish.nav.coastline] 看到桥或码头(dock sand=50%)"))
        self.assertIn("咬钩", activity_text("23:11:26 [INFO] [petit_fish.actions] 检测到咬钩 [BiteButton]"))
        self.assertIn("对准鱼影", activity_text("23:11:16 [INFO] [petit_fish.live] 抛竿转镜完成 步数=6"))
        self.assertEqual(overlay_text("LINE red"), "鱼线")
        self.assertEqual(overlay_text("SHOAL 0.9"), "鱼群")
        self.assertEqual(route_names(["assets/routes/yuanhangxing_coast_loop.json"]), {
            "assets/routes/yuanhangxing_coast_loop.json": "远航星环岛"
        })


if __name__ == "__main__":
    unittest.main()
