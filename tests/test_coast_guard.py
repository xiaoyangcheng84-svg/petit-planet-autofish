"""岸线和栈桥回归。输入只记录在内存中。"""
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from petit_fish.core.config import load_config
from petit_fish.core.types import FishingStats, Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fish_shadow import CoastlineObservation
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.pier import inspect_pier, PierView


def shore(y=.41, water=.16, center=.54, slope=3.0):
    return CoastlineObservation(water >= .04, water, (center,.27), y, slope)


def ramp():
    img = np.zeros((300,480,3), np.uint8)
    img[:110] = (175,135,46)
    img[110:] = (66,94,185)
    img[74:280,300:421] = (105,155,204)
    for y in range(98,280,18):
        cv2.line(img, (307,y), (408,y), (61,102,143), 2)
    return img


class TestCoastGuard(unittest.TestCase):
    def setUp(self):
        self.ctx = MagicMock()
        self.ctx.config = load_config()
        self.ctx.is_stopped.return_value = False
        self.ctx.wait_interruptible.return_value = True
        self.ctx.stats = FishingStats()
        self.ctx.fish_detector.extract_coastline.return_value = shore()
        self.ctx.input = MockInputController()
        self.nav = CoastlineVisualNavigator(self.ctx)

    def test_sloped_shore_turns_while_sliding(self):
        for direction, sign in [("ccw", -1), ("clockwise", 1)]:
            nav = CoastlineVisualNavigator(self.ctx, direction)
            left, right = (.60, .39) if sign < 0 else (.39, .60)
            obs = CoastlineObservation(True, .55, (.53+.1*sign, .32), .49, 18*sign,
                                       coast_y_left=left, coast_y_right=right)
            for t in [2., 2.2, 2.4]:
                status, dx, side, key = nav.coast_controls(obs, t)
                self.assertEqual((status, side, key), ("COAST_SLIDE", True, None))
                self.assertGreater(dx*sign, 0)
                self.assertTrue(nav.can_lock_fish(obs))

    def test_convex_sand_bend_only(self):
        sand = PierView(0., 0., .34, .03, False, .32)
        for direction, sign in [("ccw", -1), ("clockwise", 1)]:
            left, right = (.61, .37) if sign < 0 else (.37, .61)
            obs = CoastlineObservation(True, .46, (.53+.07*sign, .28), .43, 19*sign,
                                       coast_y_left=left, coast_y_right=right)
            nav = CoastlineVisualNavigator(self.ctx, direction)
            self.assertEqual(nav.coast_controls(obs, 1., sand), ("CHECK_SEA", 0, False, None))
            status, dx, side, key = nav.coast_controls(obs, 1.18, sand)
            self.assertEqual((status, side, key), ("FACE_SEA", False, None))
            self.assertTrue(0 < dx*sign <= 54)
            self.assertEqual(nav.coast_controls(obs, 1.22, sand)[1], 0)
            for other in [PierView(0., 0., .03, .38, False, .32), PierView(0., 0., .34, .03, True, .32)]:
                base = CoastlineVisualNavigator(self.ctx, direction)
                check = CoastlineVisualNavigator(self.ctx, direction)
                self.assertEqual(check.coast_controls(obs, 2., other), base.coast_controls(obs, 2.))

    def test_back_and_strafe_keep_side_key_longer(self):
        obs = CoastlineObservation(True, .46, (.54,.3), .41, 8., coast_y_left=.36, coast_y_right=.53)
        self.ctx.fish_detector.extract_coastline.return_value = obs
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                patch.object(self.nav, "_hold_keys", return_value=True) as hold:
            for back, side in [(.50, .85), (.68, 1.05)]:
                self.assertTrue(self.nav._unstuck_hop(obs, Frame(ramp())))
                self.assertEqual(hold.call_args_list[-2].args, (["d","s"], back))
                self.assertEqual(hold.call_args_list[-1].args, (["d"], side))

    def test_sunset_stripes_and_notification_are_not_a_pier(self):
        img = np.full((300,480,3), (105,155,204), np.uint8)
        for y in range(75,260,17):
            cv2.line(img, (0,y), (479,y), (61,102,143), 2)
        self.assertFalse(inspect_pier(img, True).visible)
        img[:175] = (150,105,6)
        img[175:] = (60,43,69)
        img[60:90,350:478] = (83,115,157)
        for right in (True,False):
            self.assertFalse(inspect_pier(img,right).dock)

    def test_pier_shadow_does_not_mean_far_from_sea(self):
        # 旧版 15:01:10 至 15:01:25 的岸线数据，海面占比在 11% 至 26% 波动。
        samples = [(.19,.41),(.15,.41),(.26,.41),(.22,.41),(.19,.40),(.18,.42),
                   (.23,.40),(.19,.42),(.14,.44),(.11,.40),(.20,.39),(.16,.42)]
        for i,(ratio,y) in enumerate(samples):
            status, _, side, key = self.nav.coast_controls(shore(y,ratio), i+.1)
            self.assertEqual((status, side, key), ("COAST_SLIDE", True, None))

    def test_waves_and_scan_interrupts_cannot_extend_forward(self):
        forward = []
        for i in range(120):
            if i % 12 == 10:
                self.nav._reset_motion()
            ratio = [.08,.12,.17,.24,.31][i%5]
            forward.append(self.nav.coast_controls(shore(.27,ratio), 1.+i/10)[3] == 'w')
        self.assertTrue(any(forward))
        self.assertLessEqual(sum(forward), 50)
        for i in range(len(forward)-5):
            self.assertFalse(all(forward[i:i+6]))

    def test_no_third_push_against_shallows_before_sliding(self):
        def command(t, y=.24, ratio=.11):
            return self.nav.coast_controls(shore(y,ratio), t)[2:]
        for t in (1., 2.35):
            self.assertEqual(command(t), (False, 'w'))
            self.assertEqual(command(t+.60), (False, None))
        self.assertEqual(command(3.7), (True, None))
        self.assertEqual(command(3.9, ratio=.04), (False, None))
        self.assertEqual(command(4.6), (False, None))  # 短移已到期，浪花后先复核
        self.assertEqual(command(6.), (False, 'w'))

    def test_normal_strafe_brakes_until_close_enough_to_cast(self):
        for direction in ("clockwise", "ccw"):
            nav = CoastlineVisualNavigator(self.ctx, direction)
            self.assertEqual(nav.coast_controls(shore(.43, .40), 1.)[0], "COAST_RUN")
            for t, y in [(1.25,.38), (1.46,.33), (1.8,.30), (2.,.32), (2.3,.36)]:
                obs = shore(y, .27)
                self.assertFalse(nav.coast_controls(obs, t)[2])
                self.assertFalse(nav.can_lock_fish(obs))
            self.assertEqual(nav.coast_controls(shore(.36, .27), 2.65)[3], "w")
            self.assertTrue(nav.coast_controls(shore(.41, .33), 2.9)[2])
            self.assertTrue(nav.can_lock_fish(shore(.41, .33)))

    def test_receding_bend_depends_on_patrol_direction(self):
        obs = shore(.39, .33)
        obs.coast_y_left, obs.coast_y_right = .44, .27
        self.assertFalse(self.nav.coast_controls(obs, 1.)[2])
        self.assertTrue(CoastlineVisualNavigator(self.ctx, "ccw").coast_controls(obs, 1.)[2])

    def test_short_slide_cancels_when_distance_increases(self):
        for t in (1., 1.6, 2.4, 3.0, 3.8):
            result = self.nav.coast_controls(shore(.31, .22), t)
        self.assertTrue(result[2])
        self.assertFalse(self.nav.coast_controls(shore(.27, .22), 3.95)[2])

    def test_bend_near_water_on_edges_does_not_hide_distant_center(self):
        from petit_fish.core.types import PixelRect
        from petit_fish.vision.fish_shadow import FishShadowDetector
        water = np.zeros((300,480), np.uint8)
        water[:154] = 255
        water[82:,170:329] = 0
        obs = FishShadowDetector._coast_geometry(water, PixelRect(0,0,480,300), Frame(ramp()))
        self.assertLess(obs.coast_y_center_norm, .30)
        self.assertFalse(self.nav.can_lock_fish(obs))

    def test_slow_frame_forces_release_and_new_key_is_safe(self):
        released = threading.Event()
        self.ctx.input = MockInputController(on_event=lambda op, data: released.set() if op=='key_up' else None)
        self.nav._FORWARD_SEC = .04
        self.nav._start_forward()
        self.assertTrue(released.wait(1.0))
        self.assertFalse(self.ctx.input._pressed_keys)
        with patch("petit_fish.navigation.coastline.threading.Timer") as timer:
            timer.side_effect = [MagicMock(), MagicMock()]
            self.nav._start_forward()
            old_callback = timer.call_args.args[1]
            self.nav._release_keys()
            self.nav._start_forward()
            old_callback()
            self.assertIn("w", self.ctx.input._pressed_keys)
            self.nav._release_keys()
            self.assertFalse(self.ctx.input._pressed_keys)

    def test_deck_detector_requires_parallel_boards_on_correct_side(self):
        im = ramp()
        self.assertTrue(inspect_pier(im,True).visible)
        self.assertFalse(inspect_pier(im,False).visible)
        self.assertTrue(inspect_pier(cv2.flip(im,1),False).visible)
        im[74:280,300:421] = (105,155,204)
        cv2.line(im, (307,140), (408,140), (65,85,119), 2)
        self.assertFalse(inspect_pier(im,True).visible)

    def test_side_rail_needs_lights_and_blue_board(self):
        img = np.full((300,480,3), (65,43,71), np.uint8)
        for x, y in [(69,174),(141,148),(211,123)]:
            cv2.ellipse(img,(x,y),(4,2),0,0,360,(156,219,255),-1)
        self.assertEqual(inspect_pier(img, True).rail_exit, 0)
        cv2.line(img, (55,204), (223,143), (150,94,47), 34)
        for right in (True,False):
            self.assertEqual(inspect_pier(img,right).rail_exit, 1)
            self.assertEqual(inspect_pier(cv2.flip(img,1),right).rail_exit, -1)

    def test_repeated_push_survives_check_sea_releases(self):
        f = Frame(ramp())
        for t in [1., 2.4]:
            self.assertFalse(self.nav._repeat_approach(f, t, .28))
            self.nav._reset_motion()
        self.assertFalse(self.nav._repeat_approach(f, 4., .37))
        self.assertTrue(self.nav._repeat_approach(f, 5.5, .26))
        self.assertFalse(self.nav._repeat_approach(f, 15., .26))

    def test_pier_reverses_in_both_directions_without_turn_or_retreat(self):
        for start, expected, key in [("clockwise","ccw","a"),("ccw","clockwise","d")]:
            for angle, bottom, rail in [(22.5,.61,0),(-31.,.72,1),(0.,0.,-1)]:
                with self.subTest(start=start, rail=rail):
                    self.ctx.input = MockInputController()
                    self.ctx.is_live = True
                    self.ctx.skip_fish_until = 0.
                    self.ctx.grab_frame.side_effect = [Frame(ramp()), Frame(ramp()), None]
                    nav = CoastlineVisualNavigator(self.ctx,start)
                    view = PierView(angle,bottom,.65,0.,bool(bottom),.12,rail)
                    with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
                         patch("petit_fish.navigation.coastline.inspect_pier",return_value=view), \
                         patch.object(self.ctx.input,"move_relative") as turn:
                        nav.patrol_step_until_fish()
                    turn.assert_not_called()
                    self.assertEqual(nav.direction, expected)
                    self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"], [key])
                    self.assertFalse(self.ctx.input._pressed_keys)
                    self.assertEqual(self.ctx.stats.current_state, "PIER_RETURN")

    def test_bridge_remains_latched_until_clear(self):
        self.ctx.skip_fish_until = 0.
        self.nav._turn_back(bridge=True)
        t = self.nav._pier_cooldown
        wall = PierView(0.,0.,.56,0.,False,.05,1)
        clear = PierView(0.,0.,.7,0.,False,.20)
        for dt,view in [(-2.,clear),(-1.,wall),(1.,wall),(2.,clear),(2.3,wall),(3.,clear),(4.,clear)]:
            self.assertFalse(self.nav._bridge_pending(view,t+dt,False))
        self.assertFalse(self.nav._bridge_pending(wall,t+4.2,False))
        for j in range(9):
            self.assertFalse(self.nav._bridge_pending(clear,t+5.+j*.2,True))
        self.assertTrue(self.nav._bridge_pending(wall,t+7.,False))

    def test_floating_pier_before_ramp(self):
        img = np.full((300,480,3),(150,105,6),np.uint8)
        img[185:] = (60,43,69)
        self.assertFalse(inspect_pier(img,True).dock)
        # 码头在右侧 (x=305..450) 时，面向右侧巡逻应识别 dock_ahead=True 并立即向左 (ccw) 折返
        img_r = img.copy()
        img_r[42:89,305:450] = (83,115,157)
        vr = inspect_pier(img_r, True)
        vl = inspect_pier(img_r, False)
        self.assertTrue(vr.dock and vr.dock_ahead)
        self.assertTrue(vl.dock and not vl.dock_ahead)
        self.ctx.is_live = True
        self.ctx.skip_fish_until = 0.
        self.ctx.grab_frame.side_effect = [Frame(img_r),Frame(img_r),None]
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY):
            self.nav.patrol_step_until_fish()
        self.assertEqual(self.nav.direction, "ccw")
        # 码头严格位于左侧身后 (x=30..175) 时，向右远离绝不可倒回撞桥；向左靠近则折返向右
        img_l = img.copy()
        img_l[42:89,30:175] = (83,115,157)
        self.assertFalse(self.nav._bridge_ahead(inspect_pier(img_l, True)))
        self.assertTrue(self.nav._bridge_ahead(inspect_pier(img_l, False)))

    def test_single_frame_and_interruption_never_commit_turn(self):
        self.ctx.is_live = True
        view = PierView(-10.,.76,.7,0.,True,.12)
        self.ctx.grab_frame.side_effect = [Frame(ramp()),None]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",return_value=view):
            self.nav.patrol_step_until_fish()
        self.assertEqual(self.nav.direction, "clockwise")
        self.assertFalse(any(e[1]=="key_down" for e in self.ctx.input.events))
        self.ctx.skip_fish_until = 0.
        self.ctx.wait_interruptible.return_value = False
        self.assertFalse(self.nav._turn_back(bridge=True))
        self.assertFalse(self.ctx.input._pressed_keys)

    def test_bridge_resets_approach_and_sprint(self):
        self.ctx.skip_fish_until = 0.
        self.ctx.input.key_down("shift")
        self.ctx.input.key_down("w")
        self.nav._turn_back(bridge=True)
        self.assertFalse(self.ctx.input._pressed_keys)
        self.assertEqual(self.nav.coast_controls(shore(.27),self.nav._forward_allowed-.3)[2:],(False,None))
        self.assertTrue(self.nav._bridge_ahead(PierView(0.,.9,.28,.38,True,.05)))
        self.assertTrue(self.nav._bridge_ahead(PierView(0.,.29,.84,0.,True,.24)))
        self.assertFalse(self.nav._bridge_ahead(PierView(0.,.29,.84,0.,False,.24)))

    def test_lamps_and_blue_post_recover_occluded_planks(self):
        img = np.full((300,480,3), (65,43,71),np.uint8)
        img[:90] = (175,135,46)
        for point in ((340,99),(446,101),(354,126),(471,128)):
            cv2.ellipse(img,point,(3,2),0,0,360,(145,214,250),-1)
        self.assertFalse(inspect_pier(img,True).visible)
        cv2.line(img,(336,120),(365,251),(178,106,54),18)
        for frame,right in [(img,True),(cv2.flip(img,1),False)]:
            view = inspect_pier(frame,right)
            self.assertTrue(view.visible)
            self.assertGreater(view.bottom,.78)
            self.assertFalse(inspect_pier(frame,not right).visible)

    def test_brief_water_loss_does_not_turn_and_resume_restarts_search(self):
        lost = shore(.5, 0.)
        self.nav.coast_controls(shore(), 10.)
        self.assertEqual(self.nav.coast_controls(lost,10.18), ("CHECK_SEA",0,False,None))
        self.assertEqual(self.nav.coast_controls(lost,10.55)[0], "SEEK_SEA")
        self.nav._seek_steps = self.nav._MAX_SEARCH_STEPS
        self.nav.reset_sea_search()
        status, dx, side, key = self.nav.coast_controls(lost,11.)
        self.assertEqual(status, "SEEK_SEA")
        self.assertNotEqual(dx, 0)
        self.assertFalse(side)
        self.assertIsNone(key)

    def test_search_is_bounded_and_waits_for_confirmed_water(self):
        lost = shore(.5, 0.)
        for i in range(65):
            if i % 7 == 0:
                self.nav._reset_motion()
            status, dx, side, key = self.nav.coast_controls(lost, 1.+i*.25)
            self.assertFalse(side)
            self.assertIsNone(key)
        self.assertEqual((status, dx), ("RECOVER_SEA", 0))
        self.assertEqual(self.nav.coast_controls(shore(), 18.)[0], "CHECK_SEA")
        self.assertEqual(self.nav.coast_controls(lost, 18.3)[0], "RECOVER_SEA")
        self.assertEqual(self.nav.coast_controls(shore(), 19.)[0], "CHECK_SEA")
        self.assertEqual(self.nav.coast_controls(shore(), 19.2)[0], "COAST_SLIDE")

    def test_camera_returns_to_start_ends_search(self):
        rng = np.random.default_rng(7)
        start = rng.integers(0,256,(300,480,3),dtype=np.uint8)
        for i in range(9):
            self.nav.coast_controls(shore(.5, 0.), 1.+i*.25)
            self.nav._check_sweep(start if i in (0,8) else 255-start)
        self.assertEqual(self.nav.coast_controls(shore(.5, 0.), 4.), ("RECOVER_SEA", 0, False, None))

    def test_intermittent_return_and_check_sea_loop_triggers_stalled_progress(self):
        # 复现 23:43 草地凹湾 RETURN_SEA(0.48s) <-> CHECK_SEA(0.82s) 往复拉锯：
        # 即使每次停顿或 5.5s 巡逻重启都会调用 _reset_motion()，跨停顿进度检测仍须在数秒内识别原地卡滞。
        rng = np.random.default_rng(19)
        cove = rng.integers(30, 210, (300, 480, 3), dtype=np.uint8)
        f_same = Frame(cove)
        obs = shore(.38, .45, .58, 8.0)
        triggered = None
        t = 1.0
        for cycle in range(8):
            # 0.48s 移动脉冲（每帧 0.12s）
            for _ in range(4):
                t += 0.12
                res = self.nav._check_stalled_progress(f_same, obs, t, moving=True)
                if res is not None:
                    triggered = res
                    break
            if triggered is not None:
                break
            # 0.72s CHECK_SEA 冷却停顿并重置短时运动状态
            self.nav._reset_motion()
            for _ in range(6):
                t += 0.12
                self.assertIsNone(self.nav._check_stalled_progress(f_same, obs, t, moving=False))
        self.assertIsNotNone(triggered)
        self.assertGreaterEqual(triggered, 0.80)

        # 场景真实位移后不误触发，且清零 _unstuck_level
        self.nav._reset_progress()
        self.nav._unstuck_level = 2
        other = Frame(255 - cove)
        t = 20.0
        for i in range(28):
            t += 0.18
            frame = f_same if i < 14 else other
            self.assertIsNone(self.nav._check_stalled_progress(frame, obs, t, moving=True))
        self.assertEqual(self.nav._unstuck_level, 0)

        # 钓鱼/暂停间隔超过 3 秒后重新建立锚点，绝不拿钓前旧帧与钓后帧对比误报卡滞
        self.assertIsNone(self.nav._check_stalled_progress(f_same, obs, t + 4.5, moving=True))

    def test_cove_pinned_ahead_avoids_forward_and_unstuck_escapes_then_reverses(self):
        # 实机草地 V 形凹湾几何：左侧稍远 L=0.33、中央 C=0.38、行进侧近水贴脚 R=0.566、海面 48.6%
        cove_obs = CoastlineObservation(True, .486, (.658, .324), .38, 16.95, coast_y_left=.33, coast_y_right=.566)
        self.nav._returning = True
        status, dx, side, key = self.nav.coast_controls(cove_obs, 2.0)
        self.assertNotEqual(key, "w", "行进侧岸线已内凹贴脚时不应继续按 W 顶向凹湾空气墙")
        self.assertGreater(dx, 0)

        # 第一次遇障绕行即识别凹湾内凹挡路，斜向退开 d+s 并短暂抑制 W，避免退开后立刻冲回原死角
        self.ctx.input = MockInputController()
        self.assertTrue(self.nav._unstuck_hop(cove_obs))
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("d", downs)
        self.assertIn("s", downs)
        self.assertNotIn("w", downs)
        self.assertFalse(self.nav._returning)

        # 连续 3 次受阻后自动反向沿开阔岸离开，不再原地死循环
        self.assertTrue(self.nav._unstuck_hop(cove_obs))
        self.assertEqual(self.nav.direction, "clockwise")
        self.ctx.input = MockInputController()
        self.assertTrue(self.nav._unstuck_hop(cove_obs))
        self.assertEqual(self.nav.direction, "ccw")
        rev_downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("a", rev_downs)
        self.assertNotIn("s", rev_downs)

    def test_night_sky_moonlight_rock_and_grass_coast_never_trigger_false_dock(self):
        # 夜空天际线、海面白月光、海面灰蓝礁石，以及草地海岸均绝不可误判为浮码头导致“走着走着就回头”
        def make_sandy():
            im = np.full((300, 480, 3), (110, 92, 24), np.uint8)
            im[185:] = (60, 43, 69)  # 夜间沙滩
            return im

        sky = make_sandy()
        sky[:110] = (92, 68, 56)
        moon = make_sandy()
        moon[50:105, 40:180] = (195, 190, 175)
        rock = make_sandy()
        rock[45:100, 30:145] = (105, 85, 92)
        grass_coast = np.full((300, 480, 3), (150, 105, 6), np.uint8)
        grass_coast[185:] = (45, 130, 55)  # 草地海岸
        grass_coast[42:89, 30:175] = (83, 115, 157)

        for name, im in [("sky", sky), ("moon", moon), ("rock", rock), ("grass_coast", grass_coast)]:
            with self.subTest(scene=name):
                for right in (True, False):
                    self.assertFalse(inspect_pier(im, right).dock, f"{name} 不应误触发浮码头折返")

    def test_unstuck_completes_sideways_detour_and_keeps_level_across_short_bounce(self):
        # 轻退离岸后海面从 39% 暂时缩到 22% (y=0.27) 属正常绕障空间，必须完成后续横向绕行而非立刻中止顶回原墙
        cove_obs = CoastlineObservation(True, .39, (.55, .30), .38, 6.0, coast_y_left=.34, coast_y_right=.52)
        after_obs = CoastlineObservation(True, .22, (.54, .26), .27, 2.0)
        self.ctx.input = MockInputController()
        self.ctx.grab_frame.return_value = Frame(ramp())
        self.ctx.fish_detector.extract_coastline.return_value = after_obs
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            self.assertTrue(self.nav._unstuck_hop(cove_obs, Frame(ramp())))
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertEqual(downs.count("d"), 2, "退步后海面仍可见时必须执行第二段侧移绕过障碍")
        self.assertIn("s", downs)

        # 刚脱困后 5 秒内即使画面因前后退进变化，也不得立刻清零 _unstuck_level，防止退步-顶墙反复重置死循环
        rng = np.random.default_rng(23)
        img_a = rng.integers(30, 210, (300, 480, 3), dtype=np.uint8)
        img_b = 255 - img_a
        self.nav._unstuck_level = 2
        self.nav._last_unstuck_time = 100.0
        self.nav._reset_progress()
        obs = shore(.38, .42, .54, 2.0)
        t = 100.2
        for i in range(28):
            t += 0.18
            self.nav._check_stalled_progress(Frame(img_a if i < 14 else img_b), obs, t, moving=True)
        self.assertEqual(self.nav._unstuck_level, 2)
        # 持续远离上次遇障超过 14 秒并产生真实位移后，才清零 _unstuck_level
        self.nav._reset_progress()
        t = 115.0
        for i in range(28):
            t += 0.18
            self.nav._check_stalled_progress(Frame(img_a if i < 14 else img_b), obs, t, moving=True)
        self.assertEqual(self.nav._unstuck_level, 0)

    def test_nearshore_blue_surf_not_starved_by_fish_detect_cache(self):
        # 实机夜晚凹滩：远处深海平滑 (y=60..165)，近岸大片高亮蓝浪纹 (y=165..265, H≈98, S≈245, B-G>=35)，下方为紫红沙滩。
        # 先调用 detect() 缓存鱼影平滑水体后，extract_coastline() 仍须合并连通近岸蓝浪，避免误判离海太远而反复按 W 往前凑。
        from petit_fish.vision.fish_shadow import FishShadowDetector

        img = np.zeros((540, 960, 3), dtype=np.uint8)
        img[:165, :] = (165, 118, 12)  # 平滑远海
        img[165:265, :] = (210, 152, 14)  # 近岸高亮蓝浪带
        for y in range(168, 262, 7):
            cv2.line(img, (0, y), (959, y), (242, 182, 22), 2)
        img[265:, :] = (92, 48, 104)  # 紫红夜沙滩
        f = Frame(img)
        det = FishShadowDetector(self.ctx.config.fish_shadow)
        det.detect(f, max_y_ratio=0.52)
        obs = det.extract_coastline(f)
        self.assertTrue(obs.has_water)
        self.assertGreaterEqual(obs.coast_y_center_norm, 0.43, "近岸蓝浪带应计入导航岸线高度，避免误触 RETURN_SEA 按 W")
        status, _, side, key = self.nav.coast_controls(obs, 1.0)
        self.assertTrue(side)
        self.assertIsNone(key)

    def test_concave_bay_bend_and_headland_pivot_camera_without_pressing_forward(self):
        # 1) 凹形海滩行进侧水线后退 (L=0.52, C=0.385, R=0.27) 时，应停步快转镜头贴湾 (FACE_SEA)，绝不切入 RETURN_SEA 按 W 空顶空气墙
        bend_obs = CoastlineObservation(True, .38, (.44, .32), .385, -11.0, coast_y_left=.52, coast_y_right=.27)
        st, dx, side, key = self.nav.coast_controls(bend_obs, 2.0)
        self.assertEqual(st, "FACE_SEA")
        self.assertLess(dx, 0)
        self.assertFalse(side)
        self.assertIsNone(key)

        # 2) 凹形海滩尽头草地/蘑菇岬角完全挡住前侧 (R=None, L=0.36, C=0.35, wc_x=0.38) 时，同样原地左转对海而非按 W 冲上草地
        headland_obs = CoastlineObservation(True, .16, (.38, .28), .35, -3.5, coast_y_left=.36, coast_y_right=None)
        st2, dx2, side2, key2 = self.nav.coast_controls(headland_obs, 3.0)
        self.assertEqual(st2, "FACE_SEA")
        self.assertLess(dx2, 0)
        self.assertFalse(side2)
        self.assertIsNone(key2)

    def test_quest_hud_and_hat_star_over_open_sea_never_trigger_false_rail(self):
        # 复现实机 02:18:34：开阔夜海 + 左上角任务栏黄色钱袋图标 + 角色头顶黄星，绝不可误判为蓝栏杆折返
        im = np.full((300, 480, 3), (130, 100, 8), np.uint8)
        im[200:] = (72, 48, 76)
        for cx, cy in ((131, 76), (118, 87), (130, 98), (252, 129)):
            cv2.ellipse(im, (cx, cy), (5, 3), 0, 0, 360, (110, 232, 255), -1)
        for right in (True, False):
            v = inspect_pier(im, right)
            self.assertEqual(v.rail_exit, 0, f"right={right} 任务栏与帽星不应误判蓝栏杆")
            self.assertFalse(v.dock)
            self.assertFalse(v.visible)

    def test_stilt_pier_with_pillars_and_shallow_pontoons_detected(self):
        # 1) 高架木平台 + 桥柱阴影水带 (19:20:34 / 02:19:59 实机特征)
        stilt = np.full((300, 480, 3), (136, 97, 10), np.uint8)
        stilt[195:] = (74, 48, 78)
        stilt[16:64, 210:450] = (134, 106, 100)
        for y in range(22, 62, 8):
            cv2.line(stilt, (215, y), (445, y), (80, 62, 58), 2)
        for x in range(230, 440, 55):
            cv2.rectangle(stilt, (x, 12), (x + 12, 108), (110, 86, 70), -1)
        vr = inspect_pier(stilt, True)
        vl = inspect_pier(stilt, False)
        self.assertTrue(vr.dock and vr.dock_ahead, "右侧高架桥柱平台在向右巡逻时必须检出并触发折返")
        self.assertTrue(vl.dock and not vl.dock_ahead, "位于身后的高架平台不应触发反向撞桥")

        # 2) 浅水 (H≈106) 浮筒码头 (02:00:36 实机特征)
        pont = np.full((300, 480, 3), (144, 90, 34), np.uint8)
        pont[200:] = (98, 62, 98)
        pont[55:115, 240:460] = (111, 105, 118)
        for x in (260, 330, 400):
            cv2.rectangle(pont, (x, 115), (x + 42, 140), (109, 67, 35), -1)
        vp = inspect_pier(pont, True)
        self.assertTrue(vp.dock and vp.dock_ahead, "浅水 H=106 下方的成排蓝浮筒必须检出")

    def test_on_deck_wooden_pier_escapes_without_sand(self):
        # 复现实机 02:10:32 走上木码头后脚下无沙地 (sand=0)：必须识别 on_deck 并后退脱桥
        im = np.full((300, 480, 3), (112, 84, 10), np.uint8)
        poly = np.array([[20, 145], [225, 165], [195, 295], [10, 295]])
        cv2.fillPoly(im, [poly], (78, 80, 88))
        for k in range(10):
            y0 = 158 + k * 14
            cv2.line(im, (30, y0), (195, y0 + 18), (42, 40, 44), 2)
        view = inspect_pier(im, True)
        self.assertTrue(view.on_deck, "踩在木桥面上无沙地时必须识别 on_deck")
        self.assertEqual(view.deck_exit, -1, "桥面位于左侧，脱桥方向应向左")
        self.assertTrue(self.nav._bridge_ahead(view))
        self.ctx.input = MockInputController()
        self.ctx.skip_fish_until = 0.
        self.assertTrue(self.nav._turn_back(bridge=True, view=view))
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("a", downs)
        self.assertIn("s", downs)

    def test_daytime_sandy_beach_with_white_foam_never_triggers_on_deck(self):
        # 复现实机白天拐角 (16:26:35 / 16:42:22)：大片橙色沙滩 (sand>=70%) 配平行白浪纹绝不可误判为木桥面 on_deck 折返
        im = np.full((300, 480, 3), (150, 128, 38), np.uint8)
        im[150:] = (58, 92, 162)  # 白天橙红沙滩 (H≈14, S≈164, V≈162)
        for k in range(8):
            y0 = 160 + k * 15
            cv2.line(im, (30, y0), (430, y0 + 18), (215, 228, 232), 2)
        for right in (True, False):
            v = inspect_pier(im, right)
            self.assertGreater(v.sand, 0.5)
            self.assertFalse(v.on_deck, f"right={right} 白天橙色沙滩与浪纹绝不可误判 on_deck")
            self.assertFalse(self.nav._bridge_ahead(v))

    def test_blue_foam_needs_water_under_both_pontoons(self):
        img = np.full((300, 480, 3), (145, 98, 15), np.uint8)
        img[170:] = (68, 56, 86)
        for x in (320, 365):
            img[205:221, x:x+22] = (109, 67, 35)
            img[205:221, x+22:x+40] = (145, 98, 15)
        for right in (True, False):
            scene = img.copy() if right else cv2.flip(img, 1)
            self.assertFalse(inspect_pier(scene, right).dock)
        img[222:260, 300:423] = (145, 98, 15)
        v = inspect_pier(img, True)
        self.assertTrue(v.dock_ahead)
        self.assertEqual(v.evidence.branch, "pontoon")
        self.assertEqual(v.evidence.box, (320, 205, 67, 16))
        self.assertFalse(inspect_pier(img, False).dock_ahead)

    def test_noisy_lit_sand_bends_with_surf(self):
        # 脚下处于阴影，亮沙岬角夹杂颗粒与碎浪。旧版会误报码头或坡道。
        for sand, light, noise in (((68,56,86), 1.65, 8), ((65,118,175), .7, 16),
                                   ((65,118,175), 1., 8), ((65,118,175), 1.35, 16)):
            im = np.full((300,480,3), (140,100,10), np.uint8)
            im[190:] = sand
            im[190:, :196] = (49,37,17)
            mask = np.zeros((300,480), np.uint8)
            cv2.ellipse(mask, (446,81), (127,58), 0, 0, 360, 1, -1)
            rng = np.random.default_rng(0)
            delta = rng.normal(0, noise, (mask.sum(),1))
            im[mask>0] = np.clip(np.array(sand)*light + delta, 0, 255).astype(np.uint8)
            for x in range(320,480,4):
                y = round(81 + 58*np.sqrt(1-((x-446)/127)**2))
                cv2.circle(im, (x,y+int(rng.integers(-5,6))), int(rng.integers(1,5)), (173,150,114), -1)
            for frame, right in ((im,True), (cv2.flip(im,1),False)):
                with self.subTest(sand=sand, light=light, right=right):
                    v = inspect_pier(frame, right)
                    self.assertFalse(v.dock)
                    self.assertFalse(self.nav._bridge_ahead(v))

    def test_distant_centered_beam_needs_direction(self):
        im = np.full((300, 480, 3), (150, 105, 6), np.uint8)
        im[185:] = (60, 43, 69)
        im[:44, 200:280] = (83, 115, 157)
        for y in range(4, 44, 8):
            cv2.line(im, (200, y), (280, y), (55, 70, 87), 2)
        for right in (True, False):
            v = inspect_pier(im, right)
            self.assertTrue(v.dock)
            self.assertFalse(self.nav._bridge_ahead(v))
        # 同一段横梁在斜向沙岸的投影靠近中央。只在行进方向与桥头一致时折返。
        im[110:185, 280:410] = (60, 43, 69)
        for scene, right in ((im, True), (cv2.flip(im, 1), False)):
            self.assertTrue(self.nav._bridge_ahead(inspect_pier(scene, right)))
            self.assertFalse(self.nav._bridge_ahead(inspect_pier(scene, not right)))

    def test_confirm_same_platform_and_record_only_confirming_frame(self):
        def platform(x):
            im = np.full((300,480,3), (150,105,6), np.uint8)
            im[185:] = (60,43,69)
            im[42:89,x:x+80] = (83,115,157)
            return Frame(im)
        a, b, c = platform(215), platform(365), platform(368)
        first, second, third = [inspect_pier(f.image, True) for f in (a,b,c)]
        self.assertFalse(self.nav._same_bridge(first, second))
        self.assertTrue(self.nav._same_bridge(second, third))
        self.ctx.is_live = True
        self.ctx.skip_fish_until = 0.
        self.ctx.grab_frame.side_effect = [b, c, None]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            self.nav.patrol_step_until_fish()
        self.assertEqual(self.nav.direction, "ccw")
        self.ctx.archiver.archive_pier.assert_called_once_with(third.evidence.branch, c.image)

    def test_smooth_curved_sand_corner_never_triggers_dock(self):
        # 复现实机拐角折返：平滑探入海面的夜间紫沙与白天暖沙拐角，颜色与脚下沙滩一致且无木板/桥柱纹理，绝不可误判为码头
        cases = (
            ("night", (68, 56, 86), (140, 100, 10)),
            ("day", (65, 118, 175), (140, 100, 10)),
        )
        for label, sand_bgr, sea_bgr in cases:
            im = np.full((300, 480, 3), sea_bgr, np.uint8)
            im[190:] = sand_bgr
            cv2.ellipse(im, (430, 80), (95, 52), 0, 0, 360, sand_bgr, -1)
            cv2.ellipse(im, (430, 195), (110, 100), 0, 0, 360, sand_bgr, -1)
            v = inspect_pier(im, True)
            self.assertGreater(v.sand, 0.5, f"{label} 沙岬角测试帧脚下应识别为沙滩")
            self.assertFalse(v.dock, f"{label} 平滑弯曲沙滩拐角绝不可误判为码头 dock")
            self.assertFalse(v.dock_ahead)
            self.assertFalse(self.nav._bridge_ahead(v))

        # 若相同颜色区域具有显著木板缝/桥柱竖纹（模拟实机同色木码头），仍必须检出 dock
        textured = np.full((300, 480, 3), (140, 100, 10), np.uint8)
        textured[190:] = (68, 56, 86)
        cv2.rectangle(textured, (320, 45), (470, 96), (68, 56, 86), -1)
        for y in range(50, 95, 7):
            cv2.line(textured, (322, y), (468, y), (25, 22, 32), 2)
        for x in range(330, 470, 26):
            cv2.line(textured, (x, 46), (x, 125), (22, 20, 28), 3)
        vt = inspect_pier(textured, True)
        self.assertTrue(vt.dock and vt.dock_ahead, "带木板缝与桥柱纹理的同色码头必须继续检出")
