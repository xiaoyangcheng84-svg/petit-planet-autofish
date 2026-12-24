"""中央渔场的水面、盲区及抛竿回归。"""
from collections import deque
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.types import FishShadowCandidate, FishingStats, Frame, PixelRect
from petit_fish.fishing.live import _cast_failed, _cast_prediction
from petit_fish.navigation.farm import divider_side
from petit_fish.vision.cast_aim import farm_landed_fish, farm_water_at, follow_shadow
from petit_fish.vision.fish_shadow import _farm_fish
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.pond import PondView


def frame(hsv):
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class FarmVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.hsv = np.full((600, 960, 3), (94, 193, 103), np.uint8)

    def test_waterfall_and_nearby_water(self):
        self.hsv[60:136, 130:700] = (105, 230, 120)
        self.hsv[136:156, 130:700] = (98, 125, 250)
        view = PondView(frame(self.hsv).image)
        for y in (84, 142, 162):
            self.assertFalse(view.clear((390, y), aiming=True))
        self.assertTrue(view.clear((390, 221)))
        self.assertTrue(view.clear((776, 142)))

    def test_divider_blocking_and_side_look(self):
        self.hsv[:, 302:365] = (105, 80, 238)
        image = frame(self.hsv).image
        self.assertEqual(divider_side(image), -1)
        self.assertEqual(divider_side(image[:, ::-1]), 1)
        view = PondView(image)
        self.assertFalse(view.clear((238, 208)))
        self.assertTrue(view.clear((415, 208)))

    def test_vertical_shadow_is_not_a_shoal(self):
        c = FishShadowCandidate(PixelRect(496, 182, 73, 59), .9, False, .002, "shoal")
        self.hsv[106:326, 483:507] = (103, 228, 96)
        self.assertFalse(_farm_fish(frame(self.hsv).image, c))
        cv2.ellipse(self.hsv, (536, 207), (13, 6), 0, 0, 360, (106, 232, 88), -1)
        self.assertTrue(_farm_fish(frame(self.hsv).image, c))

    def test_grass_player_and_red_marker(self):
        self.hsv[180:310, 200:380] = (56, 199, 128)
        self.hsv[219:232, 630:643] = (2, 222, 240)
        f = frame(self.hsv)
        self.assertFalse(farm_water_at(f, (280, 238)))
        self.assertFalse(farm_water_at(f, (480, 310)))
        self.assertFalse(farm_water_at(f, (636, 225), marker=True))
        self.assertTrue(farm_water_at(f, (615, 300)))

    def test_zoom_and_fresh_landing(self):
        self.hsv[:] = (86, 222, 123)
        cv2.circle(self.hsv, (518, 242), 6, (151, 98, 230), -1)
        self.assertIsNone(farm_landed_fish(frame(self.hsv), (518, 242)))
        cv2.ellipse(self.hsv, (548, 252), (17, 8), 20, 0, 360, (98, 238, 100), -1)
        f = frame(self.hsv)
        self.assertIsNotNone(follow_shadow(f, (548, 252), river=True, farm=True))
        self.assertIsNotNone(farm_landed_fish(f, (518, 242)))

    def test_recent_lead_and_cap(self):
        history = deque([(0., (320, 210))])
        self.assertEqual(_cast_prediction(history, .1, (325, 210), 1.), ((333, 210), True))
        self.assertEqual(_cast_prediction(history, .2, (350, 210), 1.), ((368, 210), True))
        self.assertEqual(_cast_prediction(history, .6, (383, 210), 1.), ((383, 210), False))

    def test_sunlit_float_is_checked_only_after_landing(self):
        self.hsv[:] = (64, 112, 125)
        cv2.ellipse(self.hsv, (548, 245), (14, 7), -14, 0, 360, (94, 195, 78), -1)
        cv2.circle(self.hsv, (518, 242), 7, (7, 145, 201), -1)
        self.assertIsNone(farm_landed_fish(frame(self.hsv), (518, 242)))
        cv2.circle(self.hsv, (518, 242), 9, (52, 38, 230), 2)
        f = frame(self.hsv)
        self.assertFalse(farm_water_at(f, (518, 242), marker=True))
        self.assertIsNotNone(farm_landed_fish(f, (518, 242)))
        self.hsv[:, 530:] = (64, 112, 125)
        self.assertIsNone(farm_landed_fish(frame(self.hsv), (518, 242)))

    def test_hook_visible_before_retract(self):
        ctx = MagicMock()
        ctx.is_stopped.return_value = False
        ctx.config.cast.cast_settle_ms = 550
        ctx.stats = FishingStats()
        ctx.bite_detector.detect_hook.return_value.hit = True
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.CAST):
            self.assertTrue(_cast_failed(ctx, "丢影", retract_if_cast=True))
        self.assertEqual(ctx.stats.casts, 1)
        ctx.input.press_action.assert_not_called()
