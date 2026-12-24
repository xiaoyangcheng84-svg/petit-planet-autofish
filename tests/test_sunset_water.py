"""黄昏的河道、暮色浅海与橙色浪带，按实测水色构造独立回放。"""
import math
import unittest

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.navigation.farm import bank_view
from petit_fish.vision.cast_aim import farm_water_at, follow_shadow, sea_cast_clear
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.pond import PondView


def frame(hsv):
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class SunsetTests(unittest.TestCase):
    def setUp(self):
        self.detector = FishShadowDetector(load_config().fish_shadow)

    def test_olive_corner_and_shaded_grass(self):
        hsv = np.full((600, 960, 3), (30, 216, 84), np.uint8)
        hsv[75:344] = (35, 165, 79)
        hsv[75:165] = (29, 136, 56)
        self.assertFalse(bank_view(frame(hsv).image)[0])
        hsv[264:510, 570:] = (36, 134, 46)
        f = frame(hsv)
        self.assertTrue(bank_view(f.image)[0])
        self.assertFalse(farm_water_at(f, (213, 398)))
        self.assertFalse(PondView(f.image).clear((213, 398)))
        cv2.ellipse(hsv, (730, 420), (23, 11), 12, 0, 360, (90, 42, 22), -1)
        f = frame(hsv)
        result = self.detector.detect(f, walking=True, max_y_ratio=.78)
        self.assertTrue(result.hit)
        self.assertLess(math.dist(result.box.center, (730, 420)), 5)

    def test_stone_and_shadow_do_not_trigger_cast(self):
        hsv = np.full((600, 960, 3), (33, 155, 79), np.uint8)
        for i, color in enumerate([(33, 153, 55), (35, 168, 42), (29, 124, 62)]):
            cv2.ellipse(hsv, (290+110*i, 216), (24, 12), 0, 0, 360, color, -1)
        f = frame(hsv)
        self.assertFalse(self.detector.detect(f, farm=True).hit)
        self.assertFalse(self.detector.detect(f, walking=True).hit)
        self.assertIsNone(follow_shadow(f, (400, 216), farm=True))

    def test_equal_brightness_fish_on_brown_water(self):
        hsv = np.full((600, 960, 3), (36, 148, 121), np.uint8)
        hsv[:328] = (3, 63, 65)
        hsv[:328,:,2] = np.linspace(78, 54, 328)[:,None]
        empty = frame(hsv)
        self.assertTrue(self.detector.extract_coastline(empty).has_water)
        self.assertFalse(self.detector.detect(empty, patrol_sides=True).hit)
        target = (657, 177)
        cv2.ellipse(hsv, target, (11, 18), 13, 0, 360, (93, 86, 66), -1)
        f = frame(hsv)
        r = self.detector.detect(f, patrol_sides=True, max_y_ratio=.56)
        self.assertTrue(r.hit)
        self.assertLess(math.dist(r.box.center, target), 4)
        self.assertTrue(sea_cast_clear(f, target))
        self.assertLess(math.dist(follow_shadow(f, target), target), 4)
        hsv[192:] = (27, 211, 140)
        self.assertFalse(sea_cast_clear(frame(hsv), target))

    def test_orange_wave_band_needs_real_ripples(self):
        hsv = np.full((600, 960, 3), (8, 160, 150), np.uint8)
        self.assertFalse(self.detector.extract_coastline(frame(hsv)).has_water)
        hsv[225:345] = (7, 104, 93)
        hsv[345:] = (32, 155, 129)
        y,x = np.mgrid[:345,:960]
        hsv[:345,:,2] = np.clip(hsv[:345,:,2] + 14*np.sin(y*.41+x*.025), 0, 255)
        f = frame(hsv)
        self.assertGreater(self.detector.extract_coastline(f).water_ratio, .48)
        self.assertFalse(self.detector.detect(f, patrol_sides=True).hit)
