"""中央渔场专用条件，沿海巡航共用路径。"""
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, FishingMode
from petit_fish.navigation.farm import FarmPatrol, bank_view, side_channel
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud


class FarmTests(unittest.TestCase):
    def test_coastal_pier_requires_two_views_then_reverses(self):
        from pathlib import Path
        from petit_fish.fishing.actions import FishingContext
        from petit_fish.navigation.coastline import CoastlineVisualNavigator
        from petit_fish.platform.input_ctrl import MockInputController
        from petit_fish.vision.pier import PierView
        ctx = MagicMock()
        ctx.project_root = Path(__file__).resolve().parents[1]
        ctx.config = load_config(extra_overrides={"mode": "farm"})
        ctx.is_live = ctx.wait_interruptible.return_value = True
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        ctx.input = MockInputController()
        ctx.skip_fish_until = 0.
        ctx.coastline_navigator = CoastlineVisualNavigator(ctx)
        ctx.switch_to_coast.side_effect = lambda: FishingContext.switch_to_coast(ctx)
        pier = PierView(8., .63, .52, .01, True, .24)
        sand = PierView(0., 0., .64, .01, False, .27)
        with patch("petit_fish.navigation.farm.classify_hud", return_value=Hud.READY), \
             patch("petit_fish.navigation.farm.inspect_pier", side_effect=[pier, sand, pier, pier]):
            ctx.river = FarmPatrol(ctx)
            self.assertTrue(ctx.river.seek())
            ctx.switch_to_coast.assert_not_called()
            ctx.river.pier_check_at = 0.
            self.assertTrue(ctx.river.seek())
        self.assertIsNone(ctx.river)
        self.assertEqual(ctx.config.mode, FishingMode.PATROL)
        self.assertEqual(ctx.engine.spec.entry, "StartSession")
        self.assertEqual(ctx.coastline_navigator.direction, "ccw")
        self.assertEqual([e[2]["key"] for e in ctx.input.events if e[1] == "key_down"], ["a"])

    def test_divider_lip_bypasses_without_stopping(self):
        hsv = np.full((600, 960, 3), (105, 80, 238), np.uint8)
        hsv[169:438] = (94, 193, 103)
        hsv[:, 310:414] = (105, 80, 238)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        ctx = MagicMock()
        ctx.config = load_config()
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        patrol = FarmPatrol(ctx)
        self.assertTrue(patrol.watch(frame, .1))
        self.assertEqual(patrol.reason, "stuck")
        with patch.object(patrol, "_ready", return_value=frame), patch.object(patrol, "_step") as move:
            patrol._approach(frame)
            self.assertEqual(move.call_args_list[0].args[0], ctx.config.navigation.move_back_key)
            patrol.retries = 2
            move.reset_mock()
            patrol._approach(frame, stuck=True)
            self.assertEqual(move.call_args_list[0].args[0], ctx.config.navigation.move_left_key)
            self.assertEqual(move.call_args.args[0], ctx.config.navigation.move_right_key)
            self.assertEqual(patrol.retries, 0)
        ctx.engine.pause.assert_not_called()
        ctx.engine.stop.assert_not_called()

    def test_corner_pauses_and_resumes_without_turning_twice(self):
        ctx = MagicMock()
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        ctx.config.navigation.max_turn_dx_per_step = 90
        ctx.last_frame = Frame(np.zeros((600, 960, 3), np.uint8))
        ctx.target_fish.center = (610, 336)
        patrol = FarmPatrol(ctx)
        scan = ctx.coastline_navigator.patrol_step_until_fish
        scan.side_effect = [False, False, True, False, False, False]
        with patch.object(patrol, "_ready"), patch.object(patrol, "_align"), \
             patch.object(patrol, "_approach"), patch("petit_fish.navigation.farm.bank_view", return_value=(False,.56,.4)):
            self.assertTrue(patrol._turn_corner())
            self.assertTrue(patrol.high_bank)
            self.assertEqual(patrol.turn_dx, 900)
            self.assertFalse(patrol._turn_corner())
        self.assertEqual(sum(c.args[0] for c in ctx.input.move_relative.call_args_list), 1800)
        self.assertEqual(patrol.corners, 1)

    def test_late_dialog_after_counted_catch(self):
        ctx = MagicMock()
        ctx.stats.catches = 1
        ctx.recent_reel_lost_hud_at = 0.
        patrol = FarmPatrol(ctx)
        with patch("petit_fish.navigation.farm.classify_hud", side_effect=[Hud.UNKNOWN,Hud.READY,Hud.READY]):
            self.assertIsNotNone(patrol._wait_hud(Hud.READY))
        ctx.new_fish_dialog.handle.assert_called_once_with(ctx,ctx.grab_frame.return_value,count_catch=False)

    def test_dense_low_pool(self):
        hsv = np.full((600,960,3), (94,193,103), np.uint8)
        for pt in [(325,345),(640,242)]:
            cv2.ellipse(hsv,pt,(22,10),15,0,360,(106,230,96),-1)
        frame = Frame(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR))
        result = FishShadowDetector(load_config().fish_shadow).detect(frame,farm=True,max_y_ratio=.65)
        self.assertEqual(len(result.detail["candidates"]), 2)
        patrol = FarmPatrol(MagicMock())
        patrol.avoid = [((640,242),float("inf"))]
        patrol.select_target(result,frame)
        self.assertAlmostEqual(result.box.center[1],345,delta=4)

    def test_corner_not_divider(self):
        hsv = np.full((600, 960, 3), (105, 80, 238), np.uint8)
        hsv[145:352] = (94, 193, 103)
        hsv[:, 624:714] = (105, 80, 238)
        self.assertFalse(bank_view(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))[0])
        hsv[240:, 566:] = (94, 193, 103)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        patrol = FarmPatrol(MagicMock())
        self.assertFalse(patrol.watch(frame, .06))
        self.assertTrue(patrol.watch(frame, .14))
        self.assertEqual(patrol.reason, "corner")

    def test_side_start_and_fish(self):
        hsv = np.full((600, 960, 3), (105, 80, 238), np.uint8)
        hsv[190:400, 745:] = (94, 193, 103)
        self.assertEqual(side_channel(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)), 1)
        hsv[145:350, :] = (94, 193, 103)
        d = FishShadowDetector(load_config(extra_overrides={"mode": FishingMode.FARM.value}).fish_shadow)
        cv2.ellipse(hsv, (315, 236), (22, 10), 15, 0, 360, (106, 230, 96), -1)
        def scan():
            return d.detect(Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)), farm=True, max_y_ratio=.51)
        self.assertTrue(scan().hit)
        hsv[202:220, 275:360] = (71, 160, 122)
        hsv[246:270, 275:360] = (71, 160, 122)
        self.assertFalse(scan().hit)

    def test_rod_still_cast_after_timeout_keeps_session(self):
        # 截图复现：咬钩超时收竿未生效，寻路复核时鱼竿仍在水里，不应停止会话。
        ctx = MagicMock()
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        ctx.wait_interruptible.return_value = True
        patrol = FarmPatrol(ctx)
        patrol.resume_walk = True
        with patch("petit_fish.navigation.farm.classify_hud", return_value=Hud.CAST):
            self.assertTrue(patrol.seek())
        ctx.engine.stop.assert_not_called()
        self.assertTrue(patrol.resume_walk)

    def test_timeout_repress_when_reel_in_swallowed(self):
        from petit_fish.fishing.actions import RecoverResetAction
        ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": FishingMode.FARM.value})
        ctx.is_live = True
        ctx.is_stopped.return_value = False
        ctx.wait_interruptible.return_value = True
        self.assertTrue(ctx.config.settle.enable_ocr)
        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.CAST), \
             patch("petit_fish.fishing.actions.live._bite_visible", return_value=False):
            self.assertTrue(RecoverResetAction().run(ctx, MagicMock(), {}))
        self.assertEqual(ctx.input.press_action.call_count, 2)

    def test_delayed_bite_during_retraction(self):
        from petit_fish.fishing.actions import RecoverResetAction
        ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": FishingMode.FARM.value})
        ctx.is_live = True
        ctx.is_stopped.return_value = False
        ctx.stats.missed_bites = 0
        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.CAST), \
             patch("petit_fish.fishing.actions.live._bite_visible", side_effect=[False, False, True]):
            self.assertTrue(RecoverResetAction().run(ctx, MagicMock(), {}))
        self.assertEqual(ctx.grab_frame.call_count, 3)
        self.assertEqual(ctx.stats.missed_bites, 0)
        ctx.input.press_action.assert_called_once()

    def test_corner_turns_immediately_after_debounce(self):
        patrol = FarmPatrol(MagicMock())
        patrol.corners = 1
        frame = MagicMock()
        with patch("petit_fish.navigation.farm.bank_view", return_value=(True, .58, .4)):
            self.assertFalse(patrol.watch(frame, 1.9))
            self.assertFalse(patrol.watch(frame, 2.0))
            self.assertTrue(patrol.watch(frame, 2.51))
        self.assertEqual(patrol.reason, "corner")

    def test_partly_hidden_corner_requires_stall_and_dry_left_bank(self):
        hsv = np.full((200, 320, 3), (105, 80, 238), np.uint8)
        hsv[40:116] = (94, 193, 103)
        hsv[92:165, 196:259] = (94, 193, 103)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(bank_view(frame.image)[0])
        patrol = FarmPatrol(MagicMock())
        with patch.object(patrol, "_stationary", return_value=True):
            self.assertTrue(patrol.watch(frame, 3.))
            self.assertEqual(patrol.reason, "check_corner")
        hsv[137:162, 36:135] = (94, 193, 103)
        self.assertFalse(bank_view(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), stalled=True)[0])
