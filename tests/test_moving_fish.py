"""移动鱼预判、邻鱼干扰和密集渔场，全部使用模拟输入。"""
from collections import deque
import math
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import FishShadowCandidate, FishingStats, Frame, PixelRect
from petit_fish.fishing import live
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud


def moving_frame(x, *, neighbour=False):
    hsv = np.full((800, 1280, 3), (94, 193, 103), np.uint8)
    if x is not None:
        cv2.ellipse(hsv, (x, 272), (8, 5), 0, 0, 360, (106, 230, 72), -1)
    if neighbour:
        cv2.ellipse(hsv, (483, 292), (19, 11), 0, 0, 360, (106, 230, 72), -1)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class MovingFishTests(unittest.TestCase):
    def test_nearby_larger_fish_and_occlusion(self):
        history = deque()
        point = (446, 272)
        for i, x in enumerate((450, 454, 458, 462, 466)):
            now = i*.05
            search = live._track_hint(history, now, point, 1.)
            point = follow_shadow(moving_frame(x, neighbour=True), search, river=True, farm=True)
            self.assertLess(math.dist(point, (x, 272)), 2)
            live._cast_prediction(history, now, point, 1.)
        search = live._track_hint(history, .25, point, 1.)
        self.assertEqual(search, (470, 272))
        other = follow_shadow(moving_frame(None, neighbour=True), search, river=True, farm=True)
        self.assertIsNotNone(other)
        self.assertIsNone(live._same_track(history, .25, search, other, 1.))
        self.assertIsNone(follow_shadow(moving_frame(None), search, river=True, farm=True))
        self.assertEqual(live._track_hint(history, .55, point, 1.), point)

    def test_lead_reset_for_stop_reversal_jump_and_gap(self):
        for time, pos in [(.15, 406), (.15, 450), (.4, 412)]:
            history = deque([(0., (400, 230)), (.05, (405, 230))])
            aim, moving = live._cast_prediction(history, .10, (410, 230), 1.)
            self.assertTrue(moving)
            self.assertEqual(aim, (426, 230))
            self.assertEqual(live._cast_prediction(history, time, (pos, 230), 1.), ((pos, 230), False))
        history = deque()
        for i, x in enumerate((400, 405, 410, 410, 410, 410)):
            aim, moving = live._cast_prediction(history, i*.05, (x, 230), 1.)
        self.assertEqual(aim, (410, 230))
        self.assertFalse(moving)

    def _cast_moving(self, start_x, radius):
        ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": "farm"})
        ctx.stats = FishingStats()
        ctx.is_stopped.return_value = False
        ctx.input = MockInputController()
        ctx.last_frame = moving_frame(start_x)
        ctx.target_fish = FishShadowCandidate(PixelRect(start_x-8, 267, 16, 10), .9, False, .001)
        ctx.river.attempts = 0
        clock = [0.]
        def wait(dt):
            clock[0] += max(.05, dt)
            return True
        ctx.wait_interruptible.side_effect = wait
        ctx.grab_frame.side_effect = lambda: moving_frame(start_x+round(100*clock[0]))
        def hud(frame):
            return Hud.READY if frame is ctx.last_frame else Hud.CAST
        with patch.object(live, "time") as tm, patch.object(live, "classify_hud", side_effect=hud), \
                patch.object(live, "low_stamina_hud", return_value=False), \
                patch.object(live, "cast_marker", return_value=(640, 272)), \
                patch.object(live, "ring_geometry", return_value=(0, 0, radius, 31)):
            tm.perf_counter.side_effect = lambda: clock[0]
            self.assertTrue(live.cast(ctx, (start_x, 272)))
        return ctx

    def test_lead_entering_ring_alone_does_not_release(self):
        ctx = self._cast_moving(550, 46)
        self.assertGreaterEqual(ctx.last_cast_point[0], 594)
        self.assertLessEqual(ctx.last_cast_point[0], 600)
        self.assertFalse(ctx.input.is_button_down())

    def test_actual_fish_in_wide_ring_overrides_outgoing_prediction(self):
        ctx = self._cast_moving(670, 65)
        self.assertEqual(ctx.last_cast_point, (695, 272))
        self.assertFalse(any(op == "move_relative" for _, op, _ in ctx.input.events))

    def test_pond_work_frame_never_replaces_sea_cache(self):
        detector = FishShadowDetector(load_config().fish_shadow)
        sea = moving_frame(460)
        detector.detect(sea, patrol_sides=True)
        saved = detector._last_coast
        self.assertIsNotNone(saved)
        for mode in ({"farm": True}, {"walking": True}, {"river": True}):
            detector.detect(moving_frame(530), **mode)
            self.assertIs(detector._last_coast, saved)
            self.assertIs(detector._last_frame, sea)

    def test_dense_pond_does_not_merge_whole_screen(self):
        hsv = np.full((600, 960, 3), (94, 193, 103), np.uint8)
        points = [(x, y) for y in range(121, 348, 27) for x in range(235, 751, 30)
                  if abs(x-480) > 88 or y < 255]
        targets = [points[i] for i in np.random.default_rng(7).permutation(len(points))[:120]]
        for point in targets:
            cv2.ellipse(hsv, point, (10, 5), 13, 0, 360, (106, 230, 70), -1)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        detector = FishShadowDetector(load_config().fish_shadow)
        with patch.object(detector, "_detect_with_cv", wraps=detector._detect_with_cv) as rescan:
            result = detector.detect(frame, farm=True, max_y_ratio=.65)
            rescan.assert_not_called()
        self.assertTrue(result.hit)
        self.assertEqual(len(result.detail["candidates"]), 16)
        for c in result.detail["candidates"]:
            self.assertLessEqual(c.box.w, 24)
            self.assertLess(min(math.dist(c.center, p) for p in targets), 3)
        for params in ({"river": True}, {}):
            result = detector.detect(frame, max_y_ratio=.65, **params)
            self.assertTrue(result.hit)
            self.assertTrue(all(c.box.w <= 112 and c.box.h <= 88 for c in result.detail["candidates"]))
