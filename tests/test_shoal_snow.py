"""用独立合成画面检查雪地、稀疏鱼群和空水误报。"""
import unittest

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.vision.fish_shadow import FishShadowDetector


def school(bg, fish, count=4):
    hsv = np.full((600, 960, 3), bg, np.uint8)
    hsv[345:] = (29, 181, 153)
    for x, y in [(566, 202), (587, 197), (603, 211), (579, 218)][:count]:
        cv2.ellipse(hsv, (x, y), (4, 2), 12, 0, 360, fish, -1)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class ShoalSnowTests(unittest.TestCase):
    def setUp(self):
        self.det = FishShadowDetector(load_config().fish_shadow)

    def test_small_school_detection_and_tracking(self):
        for bg, fish, farm in [
            ((98, 242, 104), (105, 197, 94), False),
            ((98, 186, 93), (104, 182, 80), False),
            ((102, 190, 49), (108, 221, 39), True),
            ((94, 193, 103), (106, 230, 96), True),
            ((74, 139, 156), (94, 185, 92), True),
        ]:
            with self.subTest(bg=bg):
                f = school(bg, fish)
                res = self.det.detect(f, farm=farm, patrol_sides=not farm)
                self.assertTrue(res.hit)
                self.assertEqual(res.detail["best"].label, "shoal")
                center = follow_shadow(f, res.box.center, True, farm=farm, river=farm)
                self.assertIsNotNone(center)
                self.assertLess(np.linalg.norm(np.subtract(center, (585, 208))), 8)

    def test_weak_pair_and_same_color_ripples_are_not_shoals(self):
        for fish, n in [((105, 197, 94), 2), ((98, 242, 96), 4)]:
            f = school((98, 242, 104), fish, n)
            self.assertFalse(self.det.detect(f, patrol_sides=True).hit)

    def test_tidal_snow_without_and_with_real_sea(self):
        for shade in [(101, 75, 220), (105, 90, 210), (103, 110, 195), (102, 102, 165)]:
            with self.subTest(shade=shade):
                hsv = np.full((600, 960, 3), (104, 30, 242), np.uint8)
                for x in range(960):
                    hsv[118:370+x//15, x] = shade
                frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
                self.det.detect(frame, patrol_sides=True)
                self.assertFalse(self.det.extract_coastline(frame).has_water)
                hsv[:228] = (97, 218, 141)
                coast = self.det.extract_coastline(Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)))
                self.assertTrue(coast.has_water)
                self.assertLess(coast.coast_y_center_norm, .46)
