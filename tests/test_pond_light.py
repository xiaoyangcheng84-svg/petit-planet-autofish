"""中央渔场日照、转角和水下投影。仅用合成画面和模拟输入。"""
import math
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.fishing.live import verify_cast_target
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.navigation.farm import FarmPatrol, bank_view
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import farm_water_at, follow_shadow
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.pond import PondView


def corner_frame(*, fish=True):
    # 参照 13:07 的转角截图。两条鱼在斜岸前方，鱼身和自身投影有重叠。
    hsv = np.full((600, 960, 3), (67, 116, 144), np.uint8)
    bank = np.array([(0, 105), (540, 365), (540, 600), (0, 600)])
    cv2.fillPoly(hsv, [bank], (38, 195, 172))
    cv2.line(hsv, (510, 0), (960, 180), (86, 165, 72), 29)
    cv2.line(hsv, (510, 24), (960, 204), (86, 33, 231), 20)
    for (x, y), axes, angle in [((350, 162), (15, 26), 0), ((596, 218), (30, 12), 29)]:
        cv2.ellipse(hsv, (x+6, y+21), axes, angle, 0, 360, (83, 158, 87), -1)
        if fish:
            cv2.ellipse(hsv, (x, y), axes, angle, 0, 360, (93, 184, 81), -1)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class PondLightTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(extra_overrides={"mode": "farm"})
        self.detector = FishShadowDetector(self.config.fish_shadow)

    def scan(self, frame, farm):
        return self.detector.detect(frame, farm=farm, river=not farm, max_y_ratio=.65)

    def test_sunlit_corner_two_bodies_not_four(self):
        frame = corner_frame()
        self.assertTrue(bank_view(frame.image)[0])
        self.assertFalse(farm_water_at(frame, (260, 366)))
        self.assertFalse(PondView(frame.image).clear((260, 366)))
        for farm in (True, False):
            result = self.scan(frame, farm)
            self.assertGreater(self.detector.extract_coastline(frame).water_ratio, .35)
            candidates = sorted(result.detail["candidates"], key=lambda c: c.center[0])
            self.assertEqual(len(candidates), 2)
            for c, target in zip(candidates, [(350, 162), (596, 218)]):
                self.assertLess(math.dist(c.center, target), 5)
                self.assertTrue(farm_water_at(frame, c.center, marker=True))
                self.assertTrue(PondView(frame.image).clear(c.center))
                tracked = follow_shadow(frame, c.center, river=True, farm=farm)
                self.assertLess(math.dist(tracked, target), 4)

    def test_only_projected_shadows(self):
        frame = corner_frame(fish=False)
        for farm in (True, False):
            self.assertFalse(self.scan(frame, farm).hit)
            for point in [(350, 162), (596, 218)]:
                self.assertIsNone(follow_shadow(frame, point, river=True, farm=farm))

    def test_local_light_from_morning_to_night(self):
        cases = [
            ((35, 162, 75), (87, 70, 41)),
            ((29, 154, 68), (9, 59, 40)),
            ((36, 135, 44), (90, 38, 21)),
            ((74, 139, 156), (94, 185, 92)),
            ((85, 147, 168), (97, 196, 98)),
            ((66, 117, 144), (93, 184, 81)),
            ((86, 222, 118), (96, 236, 116)),
            ((81, 164, 115), (95, 213, 71)),
            ((94, 193, 103), (106, 230, 96)),
            ((98, 211, 68), (106, 225, 46)),
            ((99, 237, 83), (106, 212, 57)),
            ((97, 235, 76), (102, 218, 68)),
            ((92, 170, 121), (98, 210, 104)),
        ]
        target = (341, 208)
        for water, body in cases:
            hsv = np.full((600, 960, 3), (39, 188, 189), np.uint8)
            hsv[70:350] = water
            empty = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            cv2.ellipse(hsv, target, (25, 11), 13, 0, 360, body, -1)
            frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            for farm in (True, False):
                with self.subTest(water=water, body=body, farm=farm):
                    self.assertFalse(self.scan(empty, farm).hit)
                    result = self.scan(frame, farm)
                    self.assertTrue(result.hit)
                    self.assertLess(math.dist(result.box.center, target), 4)
                    self.assertTrue(farm_water_at(frame, target))
                    tracked = follow_shadow(frame, result.box.center, river=True, farm=farm)
                    self.assertLess(math.dist(tracked, target), 4)

    def test_corner_start_locks_before_walking_and_checks_again(self):
        frame = corner_frame()
        ctx = MagicMock()
        ctx.config = self.config
        ctx.is_live = ctx.wait_interruptible.return_value = True
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        ctx.stats.elapsed_seconds = ctx.stats.catches = ctx.stats.spots_visited = 0
        ctx.skip_fish_until = 0.
        ctx.input = MockInputController()
        ctx.fish_detector = self.detector
        ctx.coastline_navigator = CoastlineVisualNavigator(ctx)
        ctx.last_frame = ctx.grab_frame.return_value = frame
        ctx.river = patrol = FarmPatrol(ctx)
        with patch("petit_fish.navigation.farm.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
            for x in (596, 350):
                self.assertTrue(patrol.seek())
                self.assertEqual(patrol.turn_dx, 0)
                self.assertAlmostEqual(patrol.locked_at[0], x, delta=5)
                self.assertEqual(verify_cast_target(ctx, patrol.locked_at), patrol.locked_at)
            ctx.grab_frame.return_value = corner_frame(fish=False)
            self.assertIsNone(verify_cast_target(ctx, patrol.locked_at))
        self.assertFalse(any(e[1] in ("move_relative", "key_down") for e in ctx.input.events))
