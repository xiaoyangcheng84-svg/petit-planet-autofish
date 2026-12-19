"""回归测试：v0.3.41 清晨/白天蓝海误框沙滩水草与浪花屏蔽、小型鱼影补回与夜间空海防回退。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, PixelRect
from petit_fish.vision.fish_shadow import FishShadowDetector


class TestV0341(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(root=ROOT)
        self.det = FishShadowDetector(self.cfg.fish_shadow)

    def _dawn_sea_frame(self, width: int = 960, height: int = 600, hsv_bg: tuple[int, int, int] = (99, 198, 150)) -> np.ndarray:
        hsv = np.full((height, width, 3), hsv_bg, np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def test_dawn_blue_rejects_low_sat_seagrass_and_skips_side_shadow(self) -> None:
        # 上方为清晨高饱和蓝海，左下方放置低饱和暗色水草/湿沙斑块（落在 side_shadow 搜索带内）
        hsv = np.full((600, 960, 3), (99, 198, 150), np.uint8)
        hsv[310:450, 80:290] = (92, 140, 106)
        cv2.ellipse(hsv, (185, 375), (34, 16), 0, 0, 360, (94, 140, 94), -1)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        res = self.det.detect(frame, patrol_sides=True)
        self.assertFalse(res.hit, f"清晨蓝海不应误把低饱和水草斑块识别为鱼影或触发 side_shadow: {res}")

    def test_dawn_blue_detects_small_curved_fish(self) -> None:
        # 在平滑清晨蓝海中绘制面积达标、对比度适中的小新月鱼影（无浪花干扰）
        hsv = np.full((600, 960, 3), (99, 200, 148), np.uint8)
        # 新月形鱼身 + 尾鳍，面积 >= 48 且 solidity 略低于 0.43
        pts = np.array(
            [
                [560, 250],
                [574, 240],
                [592, 244],
                [604, 256],
                [614, 246],
                [612, 268],
                [600, 260],
                [586, 254],
                [570, 256],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(hsv, [pts], (103, 205, 126))
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        res = self.det.detect(frame, patrol_sides=True)
        self.assertTrue(res.hit, "清晨平滑蓝海中的小型鱼影应被正常识别")
        assert res.box is not None
        cx, cy = res.box.center
        self.assertAlmostEqual(cx, 588, delta=25)
        self.assertAlmostEqual(cy, 254, delta=20)

    def test_dawn_blue_rejects_oversized_dark_patch(self) -> None:
        hsv = np.full((600, 960, 3), (99, 198, 150), np.uint8)
        cv2.ellipse(hsv, (480, 260), (68, 50), 0, 0, 360, (103, 204, 118), -1)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        res = self.det.detect(frame, patrol_sides=True)
        self.assertFalse(res.hit, f"超过单鱼尺度的成片暗斑 (136x100) 不应误判为鱼影: {res}")

    def test_dawn_blue_shoals_rejects_lacy_surf_foam(self) -> None:
        hsv = np.full((320, 480, 3), (99, 199, 155), np.uint8)
        # 在候选鱼群外环铺设 > 20% 亮度高于 local_v+8 的轻度白浪花纹
        for rx in range(150, 255, 8):
            cv2.rectangle(hsv, (rx, 110), (rx + 3, 185), (99, 170, 168), -1)
        # 两个靠近的深蓝浪谷点（不含白浪时会构成双鱼 shoal）
        cv2.rectangle(hsv, (180, 140), (192, 150), (102, 198, 128), -1)
        cv2.rectangle(hsv, (215, 142), (227, 152), (102, 198, 128), -1)
        water = np.full((320, 480), 255, np.uint8)
        local_v = np.full((320, 480), 155, np.uint8)
        groups = FishShadowDetector._shoals(hsv, water, PixelRect(0, 0, 480, 320), 155, local_v, med_h=99, med_s=199)
        self.assertEqual(groups, [], f"清晨轻度浪花网格中的深蓝波谷不应误聚为鱼群: {groups}")

    def test_low_contrast_night_ripple_rejected(self) -> None:
        # 复现空海夜波 NEG_224808 (sea HSV=(100,219,103)，波纹 drop=8..9) 不应回退为误检
        hsv = np.full((600, 960, 3), (100, 219, 103), np.uint8)
        cv2.ellipse(hsv, (300, 220), (10, 5), 0, 0, 360, (98, 252, 95), -1)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        res = self.det.detect(frame, patrol_sides=True)
        self.assertFalse(res.hit, f"夜间低对比小波纹不应误报鱼影: {res}")


if __name__ == "__main__":
    unittest.main()
