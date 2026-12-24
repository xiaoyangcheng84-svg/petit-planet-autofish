"""日间海面和浅滩回归。使用合成画面和模拟输入，无需个人截图或游戏窗口。"""
from __future__ import annotations

import math
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, FishingStats
from petit_fish.fishing import live
from petit_fish.fishing.actions import AimAndCastAction
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow, sea_cast_clear
from petit_fish.vision.fish_shadow import FishShadowDetector, PATROL_SCAN_BOTTOM
from petit_fish.vision.fishing_hud import Hud


def coast(point=None, *, hue=95, ripples=2):
    hsv = np.full((600, 960, 3), (hue, 208, 166), np.uint8)
    # 海床的青灰色从水边逐渐透出。两段暗纹在旧检测中会合并成鱼群。
    for y in range(16):
        hsv[230+y:] = (95-y, 208-y*7, 166-2*y)
    hsv[265:] = (52, 147, 146)
    for x in (457, 503)[:ripples]:
        cv2.ellipse(hsv, (x, 230), (16, 5), 0, 0, 360, (91, 148, 137), -1)
    if point is not None:
        cv2.ellipse(hsv, point, (24, 14), -18, 0, 360, (hue+1, 168, 87), -1)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class DaySeaTests(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": "patrol"})
        ctx.fish_detector = FishShadowDetector(ctx.config.fish_shadow)
        ctx.stats = FishingStats()
        ctx.input = MockInputController()
        ctx.is_live = True
        ctx.is_stopped.return_value = False
        ctx.wait_interruptible.return_value = True
        ctx.skip_fish_until = 0.

    def scan(self, frame):
        return self.ctx.fish_detector.detect(frame, max_y_ratio=PATROL_SCAN_BOTTOM, patrol_sides=True)

    def test_shallow_streaks_do_not_start_or_continue_a_lock(self):
        for count in (1, 2):
            frame = coast(ripples=count)
            self.assertFalse(self.scan(frame).hit)
            for point in ((457, 230), (480, 229)):
                self.assertIsNone(follow_shadow(frame, point))
                self.assertIsNone(follow_shadow(frame, point, shoal=True))

    def test_fish_crossing_surf_keeps_its_center(self):
        for size in ((960, 600), (1280, 720), (2560, 1600)):
            frame = Frame(cv2.resize(coast((480, 226)).image, size))
            target = (size[0]//2, round(226*size[1]/600))
            fish = self.scan(frame).detail["candidates"]
            self.assertEqual(len(fish), 1)
            self.assertEqual(fish[0].label, "fish_shadow")
            self.assertLess(math.dist(fish[0].center, target), .012*frame.height)
            self.assertLess(math.dist(follow_shadow(frame, target), target), .012*frame.height)

    def test_teal_water_tracks_an_ordinary_fish(self):
        for hue in (84, 88, 95):
            frame = coast((621, 175), hue=hue, ripples=0)
            target = self.scan(frame).detail["best"]
            self.assertLess(math.dist(target.center, (621, 175)), 4)
            self.assertLess(math.dist(follow_shadow(frame, (610, 175)), target.center), 5)

    def test_player_and_quest_areas_stay_excluded(self):
        image = np.full((600, 960, 3), (95, 208, 166), np.uint8)
        for pos in ((480, 306), (115, 140)):
            cv2.ellipse(image, pos, (21, 13), 0, 0, 360, (96, 168, 87), -1)
        self.assertFalse(self.scan(Frame(cv2.cvtColor(image, cv2.COLOR_HSV2BGR))).hit)

    @patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY)
    def test_side_fish_stays_outside_player_mask_until_cast(self, _hud):
        ctx = self.ctx
        x = 786.

        def move(op, data):
            nonlocal x
            if op == "move_relative":
                x -= data["dx"]*960/2900

        def grab():
            hsv = np.full((600, 960, 3), (95, 208, 166), np.uint8)
            cv2.ellipse(hsv, (round(x), 255), (25, 17), 0, 0, 360, (96, 170, 86), -1)
            ctx.last_frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            return ctx.last_frame

        ctx.input = MockInputController(on_event=move)
        ctx.grab_frame.side_effect = grab
        ctx.target_fish = self.scan(grab()).detail["best"]
        aligned = live.align(ctx, ctx.target_fish.center, use_current=True)
        self.assertIsNotNone(aligned)
        posed = live.prepare_cast_pose(ctx, aligned)
        self.assertIsNotNone(posed)
        point = live.verify_cast_target(ctx, posed)
        self.assertIsNotNone(point)
        self.assertLess(math.dist(point, (x, 255)), 4)
        self.assertGreaterEqual(ctx.target_fish.box.x, .57*960)
        self.assertLessEqual(point[0], .64*960)

    @patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY)
    def test_fish_gone_after_align_never_presses_cast(self, _hud):
        ctx = self.ctx
        ctx.last_frame = fish = coast((480, 218))
        result = self.scan(fish)
        ctx.target_fish = result.detail["best"]
        ctx.grab_frame.side_effect = [fish, coast(), coast()]
        self.assertFalse(AimAndCastAction().run(ctx, result, {}))
        self.assertFalse(ctx.input.events)
        self.assertIsNone(ctx.target_fish)
        self.assertGreater(ctx.skip_fish_until, 0)

    @patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY)
    def test_shadow_with_no_water_below_is_not_a_cast_point(self, _hud):
        ctx = self.ctx
        ctx.last_frame = coast((480, 226))
        ctx.target_fish = self.scan(ctx.last_frame).detail["best"]
        self.assertFalse(sea_cast_clear(ctx.last_frame, ctx.target_fish.center))
        ctx.grab_frame.side_effect = [coast((480, 226)), coast((480, 226))]
        self.assertIsNone(live.verify_cast_target(ctx, (480, 226)))
        self.assertFalse(ctx.input.events)

    @patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY)
    def test_recheck_uses_new_position_and_ignores_distant_fish(self, _hud):
        ctx = self.ctx
        ctx.last_frame = coast((480, 186))
        ctx.target_fish = self.scan(ctx.last_frame).detail["best"]
        ctx.grab_frame.side_effect = [coast((586, 190)), coast((494, 186))]
        pt = live.verify_cast_target(ctx, (480, 186))
        self.assertLess(math.dist(pt, (494, 186)), 4)
        self.assertEqual(ctx.target_fish.center, pt)

    def test_recheck_stops_before_input(self):
        ctx = self.ctx
        ctx.last_frame = coast((480, 218))
        ctx.target_fish = self.scan(ctx.last_frame).detail["best"]
        ctx.wait_interruptible.return_value = False
        self.assertIsNone(live.verify_cast_target(ctx, (480, 218)))
        ctx.grab_frame.assert_not_called()
        self.assertFalse(ctx.input.events)
