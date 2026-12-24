"""干湿沙滩纠偏的画面、方向与原寻路回退。全程使用合成画面。"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import FishingMode, Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.vision.fish_shadow import CoastlineObservation, FishShadowDetector
from petit_fish.vision.pier import PierView
from petit_fish.vision.sand import detect_sand_edge


def beach(y=.72, slope=0., night=False):
    yy, xx = np.mgrid[:300, :480]
    boundary = y*300 + slope*(xx-240)
    hsv = np.full((300, 480, 3), (98, 170, 150), np.uint8)
    hsv[yy >= boundary-65] = (153, 95, 58) if night else (9, 168, 131)
    hsv[yy >= boundary] = (148, 80, 85) if night else (10, 145, 149)
    hsv[134:199, 213:268] = (118, 190, 134)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class SandGuideTests(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(config=load_config(extra_overrides={"mode": "patrol"}))
        self.nav = CoastlineVisualNavigator(self.ctx)
        self.obs = CoastlineObservation(True, .45, (.53, .3), .45, 0.,
                                        coast_y_left=.45, coast_y_right=.45)
        self.view = PierView(0., 0., .8, .01, False, .3)

    def test_boundary_in_both_palettes_ignores_character(self):
        for night in (True, False):
            edge = detect_sand_edge(beach(.70, -.25, night))
            self.assertAlmostEqual(edge.center, .70, delta=.02)
            self.assertAlmostEqual(edge.slope_deg, -14, delta=2)
            self.assertGreater(edge.left, edge.right)

    def test_cyan_fish_mask_cannot_trigger_retreat(self):
        hsv = np.full((600, 960, 3), (97, 206, 170), np.uint8)
        hsv[239:369] = (89, 208, 166)
        hsv[369:] = (11, 142, 153)
        for cached in (True, False):
            detector = FishShadowDetector(self.ctx.config.fish_shadow)
            frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            if cached:
                detector.detect(frame, patrol_sides=True)
                self.assertGreater(detector._last_coast.coast_y_center_norm, .59)
            obs = detector.extract_coastline(frame)
            self.assertAlmostEqual(obs.coast_y_center_norm, .40, delta=.012)
            self.assertNotEqual(self.nav.coast_controls(obs, 1.)[3], "s")

    def test_crest_does_not_force_backstep_or_slide_on_dry_sand(self):
        close = CoastlineObservation(True, .79, (.53, .32), .63, 1.)
        self.nav._slide_until = 5.
        self.assertEqual(self.nav.coast_controls(close, 1., self.view, beach(.64))[0], "CHECK_SEA")
        self.assertEqual(self.nav.coast_controls(close, 1.1, self.view, beach(.64)),
                         ("SAND_RETURN", 0, False, "w"))
        self.assertEqual(self.nav._slide_until, 0.)
        blank = np.zeros((300, 480, 3), np.uint8)
        self.assertEqual(self.nav.coast_controls(close, 2., self.view, blank)[0], "COAST_SLIDE")

    def test_sand_on_one_side_of_green_shallows(self):
        hsv = np.full((300, 480, 3), (95, 206, 160), np.uint8)
        hsv[138:] = (49, 153, 150)
        hsv[165:, 281:] = (10, 146, 152)
        view = PierView(0., 0., .32, .51, False, .32)
        for direction, sign in (("clockwise", 1), ("ccw", -1)):
            nav = CoastlineVisualNavigator(self.ctx, direction)
            im = cv2.cvtColor(hsv[:, ::sign], cv2.COLOR_HSV2BGR)
            status, dx, side, key = nav.coast_controls(self.obs, 1., view, im)
            self.assertEqual((status, side, key), ("FACE_SEA", False, None))
            self.assertLess(dx*sign, 0)
            clear = CoastlineVisualNavigator(self.ctx, direction)
            self.assertTrue(clear.coast_controls(self.obs, 1., view, im[:, ::-1])[2])

    def test_beach_detours_do_not_back_up_blindly(self):
        ctx = MagicMock()
        ctx.config = self.ctx.config
        ctx.is_stopped.return_value = False
        nav = CoastlineVisualNavigator(ctx)
        frame = Frame(beach(.63))
        obs = CoastlineObservation(True, .55, (.54, .3), .48, 2., coast_y_right=.53)
        with patch.object(nav, "_hold_keys", return_value=True) as hold, \
                patch.object(nav, "_center_sea_damped", return_value=True):
            self.assertTrue(nav._unstuck_hop(obs, frame))
            self.assertTrue(nav._auto_recover_sea(obs, frame))
            self.assertEqual(hold.call_count, 2)
            for move in hold.call_args_list:
                self.assertEqual(move.args, (["d"], .18))
                self.assertFalse(move.kwargs["with_sprint"])

    def test_flat_sand_foam_and_one_sided_shadow_are_not_a_line(self):
        im = beach()
        im[:229] = (255, 255, 255)
        self.assertIsNone(detect_sand_edge(im))
        im[:, :206] = beach(.6)[:, :206]
        self.assertIsNone(detect_sand_edge(im))

    def test_short_correction_and_hysteresis(self):
        step = lambda t, y: self.nav.coast_controls(self.obs, t, self.view, beach(y))
        self.assertEqual(step(1., .62), ("CHECK_SEA", 0, False, None))
        self.assertEqual(step(1.07, .62), ("SAND_RETURN", 0, False, "w"))
        self.assertAlmostEqual(self.nav._forward_until, 1.23)
        self.assertEqual(step(1.14, .67)[3], "w")
        self.assertIsNone(step(1.25, .67)[3])
        self.assertTrue(step(1.32, .72)[2])
        self.assertFalse(self.nav._sand_dry)

    def test_turn_before_leaving_wet_sand_in_either_direction(self):
        for direction, sign in (("clockwise", -1), ("ccw", 1)):
            nav = CoastlineVisualNavigator(self.ctx, direction)
            im = beach(.71, .25*sign)
            nav.coast_controls(self.obs, 1., self.view, im)
            status, dx, side, key = nav.coast_controls(self.obs, 1.2, self.view, im)
            self.assertEqual((status, side, key), ("FACE_SEA", False, None))
            self.assertTrue(0 < dx*sign <= 42)

    def test_lost_edge_brakes_then_falls_back(self):
        im = beach(.63)
        for t in (1., 1.1):
            self.nav.coast_controls(self.obs, t, self.view, im)
        blank = np.zeros_like(im)
        self.assertEqual(self.nav.coast_controls(self.obs, 1.16, self.view, blank),
                         ("CHECK_SEA", 0, False, None))
        self.assertEqual(self.nav.coast_controls(self.obs, 1.48, self.view, blank)[0], "COAST_RUN")
        self.assertIsNone(self.nav._sand_edge)

    def test_skip_piers_grass_farms_and_toggle_off(self):
        im = beach()
        with patch("petit_fish.navigation.coastline.detect_sand_edge") as detect:
            for view in (PierView(0., 0., .65, .05, True, .4),
                         PierView(0., 0., .55, .21, False, .4),
                         PierView(0., 0., .7, .01, False, .4, dock=True)):
                self.nav.coast_controls(self.obs, 1., view, im)
            self.ctx.config.mode = FishingMode.FARM
            self.nav.coast_controls(self.obs, 2., self.view, im)
            self.ctx.config.mode = FishingMode.PATROL
            self.ctx.config.navigation.sand_guide = False
            self.assertEqual(self.nav.coast_controls(self.obs, 3., self.view, im)[0], "COAST_RUN")
            detect.assert_not_called()
