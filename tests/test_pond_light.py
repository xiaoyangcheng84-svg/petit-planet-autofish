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

    def test_shaded_pair_separates_without_locking_on_the_gap(self):
        targets = [(385, 205), (439, 205)]
        for hue in (78, 81):
            hsv = np.full((600, 960, 3), (35, 39, 185), np.uint8)
            hsv[60:360] = (hue, 146, 83)
            for p in targets:
                cv2.ellipse(hsv, p, (25, 12), 0, 0, 360, (83, 158, 73), -1)
            empty = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            for p in targets:
                cv2.ellipse(hsv, p, (25, 12), 0, 0, 360, (95, 182, 67), -1)
            fish = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            for farm in (False, True):
                with self.subTest(hue=hue, farm=farm):
                    self.assertFalse(self.scan(empty, farm).hit)
                    found = sorted(c.center for c in self.scan(fish, farm).detail["candidates"])
                    self.assertEqual(len(found), 2)
                    for point, expected in zip(found, targets):
                        self.assertLess(math.dist(point, expected), 4)
                        if farm:
                            self.assertIsNone(follow_shadow(empty, point, river=True, farm=True))
                            tracked = follow_shadow(fish, point, river=True, farm=True)
                            self.assertLess(math.dist(tracked, expected), 4)

    def test_only_projected_shadows(self):
        frame = corner_frame(fish=False)
        for farm in (True, False):
            self.assertFalse(self.scan(frame, farm).hit)
            for point in [(350, 162), (596, 218)]:
                self.assertIsNone(follow_shadow(frame, point, river=True, farm=farm))

    def test_night_player_shadow_and_sharp_fish_at_same_position(self):
        # 相同颜色、相同位置，只有边缘清晰度不同。另一侧真鱼必须保留。
        for blur in (0, 3, 5):
            with self.subTest(blur=blur):
                hsv = np.full((600, 960, 3), (90, 196, 75), np.uint8)
                cv2.ellipse(hsv, (535, 223), (23, 18), 20, 0, 360, (96, 215, 61), -1)
                if blur:
                    hsv = cv2.GaussianBlur(hsv, (0, 0), blur)
                hsv[:76] = hsv[340:] = (105, 100, 214)
                cv2.ellipse(hsv, (360, 200), (23, 11), 15, 0, 360, (103, 228, 68), -1)
                result = self.scan(Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)), True)
                found = [c.center for c in result.detail["candidates"]]
                self.assertTrue(any(math.dist(p, (360, 200)) < 4 for p in found))
                self.assertEqual(any(math.dist(p, (535, 223)) < 4 for p in found), not blur)

    def test_blue_pool_bank_projection_needs_both_soft_edge_and_bank(self):
        # 夜间瀑布旁的蓝色方斑。相同位置的清晰轮廓、深色鱼身或离岸目标仍保留。
        for blur, bank, color, expected in [
            (3, True, (104, 199, 101), False),
            (0, True, (104, 199, 101), True),
            (3, False, (104, 199, 101), True),
            (5, True, (105, 201, 80), True),
        ]:
            with self.subTest(blur=blur, bank=bank, color=color):
                hsv = np.full((600, 960, 3), (99, 173, 100), np.uint8)
                hsv[:95] = hsv[350:] = (105, 100, 214)
                cv2.ellipse(hsv, (630, 201), (43, 20), 0, 0, 360, color, -1)
                if blur:
                    hsv = cv2.GaussianBlur(hsv, (0, 0), blur)
                if bank:
                    hsv[95:180] = (98, 190, 78)
                result = self.scan(Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)), True)
                self.assertEqual(result.hit, expected)
                if expected:
                    self.assertLess(math.dist(result.box.center, (630, 201)), 4)

    def test_grey_pool_needs_dark_blue_body_and_continuous_water(self):
        hsv = np.full((600, 960, 3), (105, 100, 214), np.uint8)
        hsv[76:340] = (75, 64, 74)
        target = (594, 158)

        def frame():
            return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        self.assertFalse(self.scan(frame(), True).hit)
        cv2.ellipse(hsv, target, (15, 8), 20, 0, 360, (85, 79, 56), -1)
        self.assertFalse(self.scan(frame(), True).hit)
        cv2.ellipse(hsv, target, (15, 8), 20, 0, 360, (110, 96, 53), -1)
        fish = frame()
        self.assertLess(math.dist(self.scan(fish, True).box.center, target), 4)
        self.assertTrue(farm_water_at(fish, target))
        self.assertLess(math.dist(follow_shadow(fish, target, river=True, farm=True), target), 4)
        hsv[210:235] = (105, 100, 214)
        self.assertFalse(self.scan(frame(), True).hit)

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

    def test_near_body_after_short_loss_still_requires_a_clear_fresh_frame(self):
        def scene(x, *, shade=False, blocked=False):
            hsv = np.full((600, 960, 3), (105, 100, 215), np.uint8)
            hsv[165:356] = (101, 179, 97)
            if shade:
                cv2.ellipse(hsv, (x-22, 279), (34, 28), 37, 0, 360, (103, 189, 76), -1)
            if x:
                cv2.ellipse(hsv, (x, 297), (24, 13), 30, 0, 360, (105, 205, 69), -1)
            if blocked:
                hsv[320:340, 470:610] = (105, 100, 215)
            return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        ctx = MagicMock()
        ctx.config = self.config
        ctx.is_stopped.return_value = False
        ctx.wait_interruptible.return_value = True
        ctx.fish_detector = self.detector
        ctx.last_frame = scene(574)
        ctx.target_fish = self.scan(ctx.last_frame, True).detail["best"]
        near = scene(559, shade=True)
        self.assertFalse(self.scan(near, True).hit)
        self.assertIsNone(follow_shadow(near, (559, 297), river=True, farm=True))
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
            ctx.grab_frame.side_effect = [near, near, scene(561, shade=True)]
            self.assertEqual(verify_cast_target(ctx, (559, 297)), (561, 297))
            self.assertEqual(ctx.target_fish.center, (561, 297))
            for fresh in (scene(0), scene(561, blocked=True), scene(480), scene(608), None):
                ctx.grab_frame.side_effect = [near, near, fresh]
                self.assertIsNone(verify_cast_target(ctx, (559, 297)))
            ctx.grab_frame.side_effect = [ctx.last_frame]
            self.assertEqual(verify_cast_target(ctx, (574, 297)), (574, 297))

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
