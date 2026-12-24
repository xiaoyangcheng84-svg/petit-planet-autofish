"""中央平台回放用例。使用合成画面及模拟键鼠。"""
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.navigation.farm import FarmPatrol, bank_view, divider_side, _BankBlocked, _ChannelLost
from petit_fish.navigation.platform_edge import paving
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.fishing.live import scan_ready


def platform(*, post=0, slope=0., bend=False, fish=False, divider=False):
    hsv = np.full((600, 960, 3), (60, 139, 107), np.uint8)
    for x in range(960):
        y = 320 + int(slope*(x-480))
        if bend:
            y = 333 + int(max(-.28*(x-480), .58*(x-480)))
        hsv[74:y, x] = (93, 191, 90)
        hsv[y+39:y+86, x] = (108, 159, 128)
        hsv[y+57:y+69, x] = (106, 99, 220)
    if post:
        x = 480+post*173
        hsv[130:227, x-52:x+52] = (64, 140, 100)
        hsv[227:328, x-45:x+45] = (113, 68, 95)
    if fish:
        for x, y in ((307, 239), (337, 218), (358, 248), (326, 255)):
            cv2.ellipse(hsv, (x, y), (9, 4), -18, 0, 360, (102, 220, 72), -1)
        cv2.ellipse(hsv, (705, 281), (15, 9), -25, 0, 360, (103, 221, 69), -1)
    if divider:
        hsv[259:280, 245:460] = (27, 129, 201)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class PlatformTests(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode":"farm"})
        ctx.is_stopped.return_value = ctx.engine.is_paused = ctx.is_live = False
        ctx.wait_interruptible.return_value = True
        ctx.skip_fish_until = 0.
        ctx.input = MockInputController()
        ctx.fish_detector = FishShadowDetector(ctx.config.fish_shadow)
        ctx.coastline_navigator = CoastlineVisualNavigator(ctx)
        self.p = FarmPatrol(ctx)

    def test_inland_before_lock_and_after_bypass_with_lag(self):
        p = self.p
        lane = platform(fish=True)
        inland = Frame(np.roll(lane.image, -50, axis=0))
        p.retries = p.bypasses = 2
        p.retreat_left = 0.
        self.ctx.grab_frame.return_value = inland
        self.assertTrue(p.watch(inland, .2))
        self.assertEqual(p.reason, "strip")
        p.reason = ""
        with patch("petit_fish.fishing.live._find_fish") as detect:
            self.assertFalse(self.ctx.coastline_navigator.patrol_step_until_fish(1., 0., farm=p))
            detect.assert_not_called()
            self.assertEqual(p.reason, "strip")
        with patch.object(p, "_ready", side_effect=[inland, inland, lane]), \
                patch.object(p, "_step") as step, patch.object(p, "_bypass") as bypass:
            self.assertIs(p._approach(inland, stuck=True), lane)
            bypass.assert_not_called()
            step.assert_called_once()
            self.assertEqual(step.call_args.args[0], self.ctx.config.navigation.move_forward_key)
            self.assertLessEqual(step.call_args.args[1], .22)
        self.assertEqual((p.retries, p.bypasses, p.retreat_left), (0, 0, 0.))
        with patch.object(p, "_ready", side_effect=[inland, inland, lane]), \
                patch.object(p, "_step") as step:
            self.assertIs(p._pass_obstacle(lane, 1, .2), lane)
            cfg = self.ctx.config.navigation
            self.assertEqual([c.args[0] for c in step.call_args_list],
                             [cfg.move_right_key, cfg.move_forward_key])

    def test_no_push_on_one_sided_stripe_corner_or_flash(self):
        lane = platform()
        inland = Frame(np.roll(lane.image, -50, axis=0))
        partial = Frame(inland.image.copy())
        partial.image[292:368, 490:] = partial.image[410, 600]
        self.assertIsNotNone(paving(partial.image))
        self.assertIsNone(paving(partial.image, spanning=True))
        with patch.object(self.p, "_ready", return_value=lane), patch.object(self.p, "_step") as step:
            for frame in (lane, partial, platform(bend=True), inland):
                self.p._regain_strip(frame)
            step.assert_not_called()

    def test_blocked_releases_then_changes_position_and_resumes(self):
        p, ctx = self.p, self.ctx
        lane = platform()
        inland = Frame(np.roll(lane.image, -50, axis=0))
        p.retreat_left = 0.
        p.bypasses = 2
        with patch.object(p, "_align", return_value=inland), patch.object(p, "_step") as step, \
                patch.object(p, "_ready", return_value=inland) as ready, \
                patch.object(ctx.coastline_navigator, "patrol_step_until_fish", return_value=True) as scan, \
                patch.object(p, "_lock", return_value=True), patch.object(ctx.input, "release_all") as release:
            self.assertTrue(p.seek())
            self.assertTrue(p.waiting_for_bank)
            release.assert_called()
            scan.assert_not_called()
            ctx.wait_interruptible.assert_called_with(2)
            ready.side_effect = [inland]*4+[lane]
            self.assertTrue(p.seek())
            self.assertFalse(p.waiting_for_bank)
            scan.assert_called_once()
            cfg = ctx.config.navigation
            self.assertEqual([c.args[0] for c in step.call_args_list],
                             [cfg.move_forward_key, cfg.move_left_key, cfg.move_forward_key])
            self.assertEqual(p.retreat_left, 0.)
        ctx.engine.stop.assert_not_called()

    def test_rest_no_walk_when_channel_hidden_interruptible_and_capped(self):
        p, ctx = self.p, self.ctx
        blank = Frame(np.zeros_like(platform().image))
        with patch.object(p, "_align", side_effect=_BankBlocked("受阻")), \
                patch.object(p, "_ready", return_value=blank), patch.object(p, "_step") as step, \
                patch.object(p, "_find_channel", side_effect=_ChannelLost("遮挡")) as search:
            for delay in (2, 5, 15, 45, 45):
                self.assertTrue(p.seek())
                ctx.wait_interruptible.assert_called_with(delay)
                self.assertIsNone(ctx.patrol_lock)
            search.assert_called_once()
            ctx.config.max_duration_min = 1
            ctx.stats.elapsed_seconds = 59.
            ctx.wait_interruptible.return_value = False
            self.assertFalse(p.seek())
            ctx.wait_interruptible.assert_called_with(1.)
            step.assert_not_called()
        ctx.engine.stop.assert_not_called()

    def test_unrelated_error_does_not_enter_bank_retry(self):
        with patch.object(self.p, "_align", side_effect=ValueError("配置异常")), \
                self.assertLogs("petit_fish.farm", level="ERROR"):
            self.assertFalse(self.p.seek())
        self.ctx.engine.stop.assert_called_once()
        self.assertFalse(self.p.waiting_for_bank)

    def test_idle_refresh_only_during_active_live_patrol(self):
        from petit_fish.fishing.actions import FishingContext
        ctx = self.ctx
        ctx.focus_guard.return_value = True
        ctx._next_idle_refresh = 0.
        with patch("petit_fish.fishing.actions._refresh_idle_timers", return_value=True) as refresh:
            FishingContext.grab_frame(ctx)
            refresh.assert_not_called()
            ctx.is_live = True
            FishingContext.grab_frame(ctx)
            FishingContext.grab_frame(ctx)
            refresh.assert_called_once()
            ctx._next_idle_refresh = 0.
            ctx.engine.is_paused = True
            FishingContext.grab_frame(ctx)
            ctx.engine.is_paused = False
            ctx.focus_guard.return_value = False
            self.assertIsNone(FishingContext.grab_frame(ctx))
            ctx.focus_guard.return_value = True
            ctx.is_stopped.return_value = True
            FishingContext.grab_frame(ctx)
            refresh.assert_called_once()

    def test_paving_aligns_both_ways_without_corner(self):
        for sign in (1, -1):
            frame = platform(slope=.22*sign)
            self.assertFalse(bank_view(frame.image)[0])
            self.assertAlmostEqual(paving(frame.image)[0], 16*sign, delta=2)
            with patch.object(self.p, "_ready", side_effect=[frame, platform()]), \
                    patch.object(self.p, "_rotate") as turn:
                self.p._align()
                self.assertAlmostEqual(turn.call_args.args[0], 16*sign, delta=2)

    def test_diagonal_corner_turns_only_the_remainder(self):
        frame = platform(bend=True)
        self.assertTrue(bank_view(frame.image)[0])
        self.assertFalse(self.p.watch(frame, .08))
        self.assertTrue(self.p.watch(frame, .18))
        self.assertEqual(self.p.reason, "corner")
        with patch.object(self.p, "_ready", return_value=frame), \
                patch.object(self.p, "_align", return_value=platform()):
            self.p._turn_corner(scan=False)
        dx = sum(d["dx"] for _, op, d in self.ctx.input.events if op == "move_relative")
        self.assertAlmostEqual(dx/20, 70., delta=3)
        self.assertEqual(self.p.corners, 1)

    def test_night_post_peek_each_side_once_even_on_paving(self):
        for side in (1, -1):
            frame = platform(post=side)
            self.assertEqual(divider_side(frame.image), side)
            self.assertTrue(self.p.watch(frame, .2 if side == 1 else .8))
            self.assertEqual((self.p.reason, self.p.peek_side), ("peek", side))
            self.p.reason = ""
            self.p.signature = None
            self.assertFalse(self.p.watch(frame, .3 if side == 1 else .9))
        self.assertEqual(divider_side(platform().image), 0)

    def test_peek_returns_to_original_view_and_never_walks(self):
        self.p.peek_side = -1
        with patch.object(self.p, "_ready", return_value=platform(post=-1)), \
                patch.object(self.ctx.coastline_navigator, "patrol_step_until_fish", return_value=False) as scan:
            self.assertFalse(self.p._peek())
            self.assertEqual(scan.call_count, 2)
        events = self.ctx.input.events
        self.assertTrue(all(op == "move_relative" for _, op, _ in events))
        self.assertEqual(sum(d["dx"] for _, _, d in events), 0)
        self.assertEqual(sum(d["dx"] for _, _, d in events if d["dx"] < 0), -360)

    def test_peek_after_catch_restores_both_offsets(self):
        self.p.peek_side = 1
        self.ctx.target_fish.center = (600, 250)
        self.ctx.last_frame = platform(post=1)
        with patch.object(self.p, "_ready", return_value=self.ctx.last_frame), \
                patch.object(self.ctx.coastline_navigator, "patrol_step_until_fish", return_value=True), \
                patch.object(self.p, "_wait_hud", return_value=self.ctx.last_frame):
            self.assertTrue(self.p._peek())
            self.assertEqual(self.p.aim_turn, 200)
            self.ctx.input.move_relative(86, 0)
            self.p.aim_turn += 86
            self.p._restore_view()
        self.assertEqual(sum(d["dx"] for _, _, d in self.ctx.input.events), 0)

    def test_group_and_near_fish_separate(self):
        detector = self.ctx.fish_detector
        result = detector.detect(platform(fish=True), farm=True, max_y_ratio=.65)
        candidates = result.detail["candidates"]
        self.assertTrue(any(c.label == "shoal" and 292 < c.center[0] < 370 for c in candidates))
        self.assertTrue(any(abs(c.center[0]-705) < 5 for c in candidates))
        self.assertFalse(detector.detect(platform(post=1), farm=True, max_y_ratio=.65).hit)
        blocked = detector.detect(platform(fish=True, divider=True), farm=True, max_y_ratio=.65)
        self.assertTrue(blocked.hit)
        self.assertTrue(all(c.center[0] > 650 for c in blocked.detail["candidates"]))

    def test_shadow_shapes_do_not_trigger_scan_or_lock(self):
        self.ctx.river = self.p
        for shade in ((93, 193, 51), (97, 195, 47), (95, 200, 54)):
            hsv = np.full((600, 960, 3), (93, 191, 91), np.uint8)
            cv2.circle(hsv, (320, 216), 29, shade, -1)
            cv2.line(hsv, (335, 242), (462, 393), shade, 48)
            cv2.line(hsv, (333, 254), (421, 243), shade, 22)
            cv2.rectangle(hsv, (637, 97), (706, 266), shade, -1)
            cv2.ellipse(hsv, (664, 258), (40, 21), 10, 0, 360, shade, -1)
            for pt in ((565, 186), (586, 206), (587, 182)):
                cv2.ellipse(hsv, pt, (9, 5), 0, 0, 360, shade, -1)
            frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
                self.assertFalse(scan_ready(self.ctx, frame).hit)
            self.assertIsNone(follow_shadow(frame, (320, 216), river=True, farm=True))

    def test_real_fish_in_shadow_at_same_brightness(self):
        for value in (51, 61, 70):
            hsv = np.full((600, 960, 3), (93, 193, 91), np.uint8)
            hsv[112:345, 160:404] = (93, 193, value)
            cv2.ellipse(hsv, (293, 222), (24, 12), 14, 0, 360, (103, 217, value), -1)
            frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            result = self.ctx.fish_detector.detect(frame, farm=True, max_y_ratio=.65)
            self.p.select_target(result, frame)
            self.assertTrue(result.hit)
            self.assertLess(np.linalg.norm(np.subtract(result.box.center, (293, 222))), 4)
            tracked = follow_shadow(frame, result.box.center, river=True, farm=True)
            self.assertLess(np.linalg.norm(np.subtract(tracked, (293, 222))), 4)

    def test_stopped_recheck_survives_one_blank_frame(self):
        self.ctx.is_live = True
        fish, blank = platform(fish=True), platform()
        self.ctx.grab_frame.side_effect = [fish, blank, fish]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.navigation.coastline.low_stamina_hud", return_value=False):
            self.assertTrue(self.ctx.coastline_navigator.patrol_step_until_fish(
                3., 0., farm=self.p, stationary=True))
        self.assertFalse(any(op == "key_down" for _, op, _ in self.ctx.input.events))
        self.assertEqual(self.ctx.grab_frame.call_count, 3)
