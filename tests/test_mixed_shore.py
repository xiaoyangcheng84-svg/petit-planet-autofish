"""白天混合岸线的离线回归。"""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.vision.fish_shadow import CoastlineObservation
from petit_fish.vision.pier import PierView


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

    def test_dusk_grass_sand_bend_both_directions(self):
        for direction in ("clockwise", "ccw"):
            for sign in (-1, 1):
                nav = CoastlineVisualNavigator(self.nav.context, direction)
                obs = CoastlineObservation(True, .375, (.53+.20*sign, .357), .365, 25.76*sign,
                                            coast_y_left=.375-.162*sign, coast_y_right=.375+.162*sign)
                step = lambda t: nav.coast_controls(obs, t, self.view, self.img)
                self.assertEqual(step(10.)[0], "FACE_SEA")
                status, dx, side, key = step(10.17)
                self.assertEqual((status, side, key), ("COAST_SLIDE", True, None))
                self.assertTrue(0 < dx*sign <= 42)
                self.assertEqual(step(10.65)[0], "FACE_SEA")
                self.assertEqual(nav.direction, direction)
                self.assertFalse(nav._mixed_bank(obs, replace(self.view, dock=True), 11.))
                self.assertFalse(nav._mixed_bank(obs, replace(self.view, grass=.03), 11.))
                self.assertFalse(nav._mixed_bank(replace(obs, has_water=False), self.view, 11.))

    def test_third_stall_on_grass_sand_corner_keeps_direction_then_releases(self):
        ctx = MagicMock()
        ctx.config = self.nav.context.config
        nav = CoastlineVisualNavigator(ctx, "ccw")
        obs = replace(self.obs, water_ratio=.46, coast_y_center_norm=.45)
        with patch("petit_fish.navigation.coastline.inspect_pier", return_value=self.view), \
                patch.object(nav, "_hold_keys", return_value=True) as move:
            for i in range(3):
                self.assertTrue(nav._unstuck_hop(obs, Frame(self.img)))
                self.assertEqual(nav.direction, "ccw")
                self.assertIn("a", move.call_args.args[0])
                self.assertNotIn("w", move.call_args.args[0])
            self.assertIn("s", move.call_args.args[0])
            self.assertTrue(nav._unstuck_hop(obs, Frame(self.img)))
            self.assertEqual(nav.direction, "clockwise")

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
