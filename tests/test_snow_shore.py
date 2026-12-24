"""雪草岸和白天混合岸线的离线回归。"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.navigation.farm import grass_bank_angle
from petit_fish.vision.fish_shadow import CoastlineObservation, FishShadowDetector
from petit_fish.vision.pier import PierView
from petit_fish.vision.pond import PondView


class SnowShoreTests(unittest.TestCase):
    def test_snow_bank_and_empty_snow(self):
        img = np.full((200, 320, 3), (251, 169, 124), np.uint8)
        self.assertIsNone(grass_bank_angle(img))
        detector = FishShadowDetector(load_config().fish_shadow)
        self.assertFalse(detector.detect(Frame(cv2.resize(img, (960, 600))), farm=True).hit)
        for slope in (-.3, .0, .3):
            test = img.copy()
            y, x = np.indices(test.shape[:2])
            test[y < 105 + slope*(x-160)] = (107, 94, 32)
            self.assertAlmostEqual(grass_bank_angle(test), -np.degrees(np.arctan(slope/.75)), delta=2)
            test[:, :160] = img[:, :160]
            self.assertIsNone(grass_bank_angle(test))

    def test_partially_visible_fish_keeps_water_and_player_checks(self):
        img = np.full((600, 960, 3), (101, 92, 34), np.uint8)
        img[365:] = (248, 176, 129)
        detector = FishShadowDetector(load_config().fish_shadow)
        for cy, expected in [(268, True), (302, False), (425, False)]:
            copy = img.copy()
            cv2.ellipse(copy, (447, cy), (11, 28), -15, 0, 360, (74, 43, 13), -1)
            result = detector.detect(Frame(copy), farm=True)
            self.assertEqual(result.hit, expected)
            if expected:
                self.assertLessEqual(result.box.y2, round(.44*len(copy)))
                self.assertTrue(PondView(copy).clear(result.box.center))


class MixedShoreTests(unittest.TestCase):
    def setUp(self):
        config = load_config(extra_overrides={"mode": "patrol"})
        self.nav = CoastlineVisualNavigator(SimpleNamespace(config=config), "ccw")
        self.img = np.full((300, 480, 3), (157, 152, 41), np.uint8)
        self.img[112:, :240] = (76, 104, 183)
        self.img[112:, 240:] = (65, 147, 90)
        self.view = PierView(0, .7, .42, .4, False, .26)
        self.obs = CoastlineObservation(True, .23, (.55, .26), .32, -6.,
                                        coast_y_left=.34, coast_y_right=.29)

    def simulate(self):
        return [self.nav.coast_controls(self.obs, 10+i*.2, self.view, self.img)
                for i in range(11)]

    def test_slide_only_after_repeated_pushes_and_stop_when_shore_recedes(self):
        commands = self.simulate()
        self.assertEqual(commands[0][0], "SAND_RETURN")
        self.assertNotIn("COAST_SLIDE", [cmd[0] for cmd in commands[:8]])
        self.assertEqual(commands[-1], ("COAST_SLIDE", 0, True, None))
        self.assertEqual(self.nav.direction, "ccw")
        far = replace(self.obs, coast_y_center_norm=.26)
        self.assertFalse(self.nav.coast_controls(far, 12.1, self.view, self.img)[2])
        self.assertEqual(self.nav._mixed_until, 0.)

    def test_no_slide_at_night_on_pier_or_without_water(self):
        self.img[:112] = (82, 52, 21)
        self.assertNotIn("COAST_SLIDE", [cmd[0] for cmd in self.simulate()])
        self.img[:112] = (157, 152, 41)
        for field in ("on_deck", "visible", "dock", "rail_exit"):
            pier = replace(self.view, **{field: True})
            self.assertFalse(self.nav._mixed_shore(self.obs, pier, self.img, 13))
        self.assertFalse(self.nav._mixed_shore(replace(self.obs, has_water=False),
                                              self.view, self.img, 13))

    def test_slide_window_and_history_are_bounded(self):
        self.simulate()
        self.assertEqual(self.nav.coast_controls(self.obs, 13.2, self.view, self.img)[0], "SAND_RETURN")
        self.nav.reset_turn_state()
        self.assertFalse(self.nav._mixed_pushes)
        self.assertEqual(self.nav._mixed_until, 0.)
        for i in range(120):
            self.nav.coast_controls(self.obs, 20+i*.2, self.view, self.img)
            self.assertLessEqual(len(self.nav._mixed_pushes), 5)
