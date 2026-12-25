"""中央渔场巡岸、受阻恢复和转角。仅使用合成画面与模拟键鼠。"""
import unittest
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.navigation import farm
from petit_fish.navigation.farm import FarmPatrol, bank_view, grass_bank_angle, on_divider_lip
from petit_fish.navigation.platform_edge import flower_corner_heading
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.fishing.live import prepare_cast_pose
from petit_fish.vision.fishing_hud import Hud


def channel(*, corner=False, divider=False, post=None, slope=0., grass=False):
    hsv = np.full((200, 320, 3), (42, 170, 201) if grass else (105, 80, 238), np.uint8)
    for x in range(320):
        y = round(110+slope*(x-160))
        hsv[32:y, x] = (74, 152, 121) if grass else (94, 193, 103)
    if post is not None:
        hsv[32:165, post:post+38] = (18, 168, 190)
    if corner:
        hsv[80:166, 189:] = (94, 193, 103)
    if divider:
        hsv[40:150] = (94, 193, 103)
        hsv[:, 103:135] = (105, 80, 238)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


def marked_pool(*, water=(64, 121, 90), land=(62, 131, 91), color=(165, 147, 64),
                stem=True, cx=160, slope=.52):
    # 对岸的花、茎叶、近岸平台分别着色。默认两个绿色都会被分到水里。
    hsv = np.full((200, 320, 3), (35, 75, 104), np.uint8)
    hsv[50:] = water
    for x in range(320):
        hsv[round(110+slope*abs(x-160)):, x] = land
    if color:
        cv2.ellipse(hsv, (cx, 25), (9, 5), 0, 0, 360, color, -1)
    if stem:
        hsv[30:36, cx-4:cx+4] = (87, 159, 26)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class FarmNavigationTests(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": "farm"})
        ctx.is_live = False
        ctx.is_stopped.return_value = ctx.engine.is_paused = False
        ctx.wait_interruptible.return_value = True
        ctx.input = MockInputController()
        ctx.coastline_navigator = CoastlineVisualNavigator(ctx)
        self.patrol = FarmPatrol(ctx)

    def test_snowy_corner_before_camera_turn(self):
        hsv = np.full((200, 320, 3), (90, 195, 75), np.uint8)
        hsv[:56] = (107, 104, 208)
        hsv[96:, :176] = (103, 143, 170)
        water = hsv[:, :, 2] < 125
        self.assertIsNone(flower_corner_heading(hsv, water))
        cv2.ellipse(hsv, (276, 31), (9, 5), 0, 0, 360, (153, 110, 118), -1)
        self.assertIsNone(flower_corner_heading(hsv, water))
        hsv[36:43, 273:279] = (100, 142, 57)
        # 行进中花还在最右侧时不再走红花提前转；受阻停在角边确认时仍可走红花兜底避免卡死。
        self.assertIsNone(flower_corner_heading(hsv, water, stalled=False))
        self.assertEqual(flower_corner_heading(hsv, water, stalled=True), 0.)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertEqual(farm._bank_view_detail(frame.image, stalled=False)[3], "geometry")
        self.assertFalse(self.patrol.watch(frame, .05))
        self.assertTrue(self.patrol.watch(frame, .15))
        self.assertEqual(self.patrol.reason, "corner")
        # 接近弯心的雪夜花标在行进中仍可触发拐角。
        hsv_mid = np.full((200, 320, 3), (90, 195, 75), np.uint8)
        hsv_mid[:56] = (107, 104, 208)
        hsv_mid[96:, :176] = (103, 143, 170)
        cv2.ellipse(hsv_mid, (224, 31), (9, 5), 0, 0, 360, (153, 110, 118), -1)
        hsv_mid[36:43, 221:227] = (100, 142, 57)
        self.assertEqual(flower_corner_heading(hsv_mid, hsv_mid[:, :, 2] < 125, stalled=False), 0.)
        # 同一丛花在路上也能看见，水道未到脚边时不应提前转。
        for edge in (208, 320):
            hsv[96:, :edge] = (103, 143, 170)
            self.assertIsNone(flower_corner_heading(hsv, hsv[:, :, 2] < 125, stalled=True))

    def test_snow_flower_above_diagonal_far_bank(self):
        hsv = np.full((200, 320, 3), (90, 195, 75), np.uint8)
        hsv[:60] = (107, 104, 208)
        hsv[96:, :176] = (103, 143, 170)
        cv2.ellipse(hsv, (288, 47), (6, 5), 0, 0, 360, (153, 110, 118), -1)
        hsv[52:59, 286:290] = (100, 142, 57)
        # 正下方只有 10/24 是水，靠池内一侧有 18/24。模拟右岸遮挡。
        hsv[70:110, 286:] = (107, 104, 208)
        # 行进中不因偏右斜岸提前转，停步复核（stalled=True）仍可兜底转向。
        self.assertIsNone(flower_corner_heading(hsv, hsv[:, :, 2] < 125, stalled=False))
        self.assertEqual(flower_corner_heading(hsv, hsv[:, :, 2] < 125, stalled=True), 0.)
        # 水量相同但水在外侧，或花下全部是陆地，均不可补转。
        hsv[70:110, 266:310] = (107, 104, 208)
        hsv[70:110, 290:300] = (90, 195, 75)
        self.assertIsNone(flower_corner_heading(hsv, hsv[:, :, 2] < 125, stalled=True))
        hsv[70:110, 290:300] = (107, 104, 208)
        self.assertIsNone(flower_corner_heading(hsv, hsv[:, :, 2] < 125, stalled=True))

    def test_snow_brick_courtyard_masks_snow_lip_and_rejects_tilted_straight(self):
        hsv = np.full((200, 320, 3), (170, 50, 55), np.uint8)
        for x in range(320):
            edge = round(105 + 0.35 * (x - 160))
            hsv[:max(0, edge - 14), x] = (94, 190, 82)
            hsv[max(0, edge - 14):max(0, edge - 5), x] = (110, 68, 185)
            hsv[max(0, edge - 5):max(0, edge), x] = (110, 130, 80)
        wet, snow_strip = farm._shore_masks(hsv)
        self.assertIsNotNone(snow_strip)
        self.assertTrue(farm._tilted_straight_edge(wet))
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(bank_view(frame.image)[0])

    def test_bright_blue_snow_corner_stripped_relative_to_teal_pool(self):
        # 模拟做客庭院：前方池水偏青绿 (H=94, S=178, V=89)，左下蓝光雪角/蓝砖 (H=108, S=190, V=123)
        hsv = np.full((200, 320, 3), (94, 178, 89), np.uint8)
        hsv[125:, :155] = (108, 190, 123)
        wet, blue_land = farm._shore_masks(hsv)
        self.assertIsNotNone(blue_land)
        self.assertEqual(cv2.countNonZero(wet[137:162, 36:135]), 0)
        self.assertTrue(bank_view(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))[0])
        # 若池水自身跨到蓝域 (H=102..106)，不触发相对色差剥离，防止误伤深蓝水域。
        deep = np.full((200, 320, 3), (101, 185, 90), np.uint8)
        deep[125:, :155] = (108, 190, 123)
        self.assertIsNone(farm._shore_masks(deep)[1])

    def test_daylight_corner_under_waterfall_shadow(self):
        hsv = np.full((200, 320, 3), (35, 38, 184), np.uint8)
        hsv[25:93] = (85, 150, 78)
        hsv[80:170, 178:] = (66, 117, 115)
        corner = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(self.patrol.watch(corner, .05))
        self.assertTrue(self.patrol.watch(corner, .15))
        self.assertEqual(self.patrol.reason, "corner")
        # 右后方虽有绿色，但和前方的水不相连。
        hsv[99:123] = (35, 38, 184)
        self.assertFalse(bank_view(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), stalled=True)[0])

    def test_flower_requires_stems_and_both_banks(self):
        for land in [(58, 169, 112), (35, 38, 190)]:
            with self.subTest(land=land):
                hsv = np.full((200, 320, 3), (34, 36, 190), np.uint8)
                hsv[50:] = (62, 110, 112)
                for x in range(320):
                    hsv[round(111+.52*abs(x-160)):, x] = land
                def frame():
                    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
                self.assertFalse(bank_view(frame().image)[0])
                cv2.ellipse(hsv, (160, 25), (9, 5), 0, 0, 360, (6, 136, 236), -1)
                self.assertFalse(bank_view(frame().image)[0])
                hsv[30:37, 155:165] = (52, 129, 93)
                marked = frame()
                self.ctx.input = MockInputController()
                patrol = FarmPatrol(self.ctx)
                self.assertFalse(patrol.watch(marked, .05))
                self.assertTrue(patrol.watch(marked, .15))
                self.assertEqual(patrol.reason, "corner")
                with patch.object(patrol, "_ready", return_value=marked), \
                        patch.object(patrol, "_align", return_value=channel()):
                    patrol._turn_corner(scan=False)
                total = sum(v["dx"] for _, op, v in self.ctx.input.events if op == "move_relative")
                self.assertAlmostEqual(total, 20*(90-np.degrees(np.arctan(.52/.75))), delta=50)
                hsv[122:] = land
                self.assertFalse(bank_view(frame().image, stalled=True)[0])

    def test_dim_flower_recovers_angle_when_grass_is_marked_as_water(self):
        for color in [(4, 155, 68), (165, 104, 76), (174, 89, 98),
                      (141, 110, 145), (151, 129, 214)]:
            with self.subTest(color=color):
                frame = marked_pool(color=color)
                hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)
                wet = np.indices(hsv.shape[:2])[0] >= 50
                saved = wet.copy()
                heading = flower_corner_heading(hsv, wet)
                self.assertAlmostEqual(heading, np.degrees(np.arctan(.52/.75)), delta=2)
                np.testing.assert_array_equal(wet, saved)
                self.assertTrue(bank_view(frame.image)[0])
        self.assertFalse(bank_view(marked_pool(color=None).image)[0])
        self.assertFalse(bank_view(marked_pool(slope=0).image, stalled=True)[0])

    def test_centered_marker_on_indistinguishable_green_needs_confirmation(self):
        same = (64, 121, 90)
        visible = marked_pool(land=same)
        blank = marked_pool(land=same, color=None)
        self.assertFalse(self.patrol.watch(visible, .05))
        self.assertFalse(self.patrol.watch(blank, .10))
        self.assertFalse(self.patrol.watch(visible, .15))
        self.assertTrue(self.patrol.watch(visible, .20))
        self.assertEqual(self.patrol.reason, "corner")
        with patch.object(self.patrol, "_ready", return_value=visible), \
                patch.object(self.patrol, "_align", return_value=channel()):
            self.patrol._turn_corner(scan=False)
        self.assertEqual(self.patrol.corners, 1)
        # 巡岸主循环每次重新横移前会清除上次停步原因。
        self.patrol.reason = ""
        self.assertFalse(self.patrol.watch(visible, .05))
        self.assertFalse(self.patrol.watch(visible, .10))

    def test_dim_flower_rejects_icons_and_clear_straight_banks(self):
        for case in (dict(stem=False), dict(cx=198), dict(color=(118, 160, 93)),
                     dict(color=(145, 105, 205), stem=False), dict(color=(130, 110, 145)),
                     dict(color=(145, 105, 205), water=(64, 121, 155)),
                     dict(color=(165, 104, 76), land=(104, 73, 194), slope=0)):
            with self.subTest(case=case):
                frame = marked_pool(**case)
                self.assertFalse(bank_view(frame.image, stalled=True)[0])

    def test_bright_marker_stays_separate_from_red_wall_in_shadow(self):
        frame = marked_pool(land=(36, 58, 170), color=(6, 136, 236))
        hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)
        hsv[30:36, 156:164] = (50, 142, 67)
        hsv[25:29, 169:220] = (8, 110, 78)
        self.assertTrue(bank_view(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))[0])

    def test_blue_paving_and_shadow_do_not_make_a_corner(self):
        # 夜间直岸，左后暗草、右后亮草，蓝色路面横穿两侧。
        hsv = np.full((200, 320, 3), (63, 141, 85), np.uint8)
        hsv[:, :135] = (61, 151, 79)
        hsv[42:108] = (97, 207, 80)
        hsv[119:136] = (107, 164, 130)
        def frame():
            return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        for stalled in (False, True):
            corner, edge, _ = bank_view(frame().image, stalled=stalled)
            self.assertFalse(corner)
            self.assertAlmostEqual(edge, .535)
        # 真角处草边斜着切入路面，仍应连续确认后转向。
        for y in range(90, 169):
            hsv[y, 182+(y-90)//3:] = (96, 208, 75)
        self.assertFalse(self.patrol.watch(frame(), .05))
        self.assertTrue(self.patrol.watch(frame(), .15))
        self.assertEqual(self.patrol.reason, "corner")

    def test_side_water_by_post_is_rechecked_before_moving(self):
        hsv = np.full((200, 320, 3), (62, 142, 95), np.uint8)
        hsv[22:101, 133:280] = (98, 206, 80)
        hsv[112:, 198:] = (92, 199, 72)
        hsv[50:132, 145:183] = (48, 128, 113)
        for side in (1, -1):
            p = FarmPatrol(self.ctx)
            post = Frame(cv2.cvtColor(hsv[:, ::side], cv2.COLOR_HSV2BGR))
            self.assertFalse(bank_view(post.image, stalled=True)[0])
            self.assertTrue(p.watch(post, .15))
            self.assertEqual(p.reason, "align")
            straight = channel()
            with patch.object(p, "_ready", side_effect=[post, post, straight]), \
                    patch.object(p, "_rotate") as rotate, patch.object(p, "_step") as step:
                self.assertIs(p._align(), straight)
                rotate.assert_called_once_with(38*side)
                step.assert_not_called()
            with patch.object(p, "_ready", side_effect=[post, straight]), \
                    patch.object(p, "_rotate") as rotate:
                p._align()
                rotate.assert_not_called()

    def test_night_shore_drift_corrected_before_blockage(self):
        hsv = np.full((200, 320, 3), (63, 141, 85), np.uint8)
        for x in range(320):
            hsv[32:round(100-.2*(x-160)), x] = (95, 209, 77)
        skew = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertTrue(self.patrol.watch(skew, .12))
        self.assertEqual(self.patrol.reason, "align")
        with patch.object(self.patrol, "_ready", side_effect=[skew, channel()]), \
                patch.object(self.patrol, "_rotate") as rotate:
            self.patrol._align()
            self.assertAlmostEqual(rotate.call_args.args[0], -15, delta=1.)

    def test_blue_night_corner_with_grass_on_left(self):
        hsv = np.full((200, 320, 3), (61, 150, 80), np.uint8)
        hsv[25:86] = (90, 203, 81)
        hsv[96:103, :120] = (109, 140, 178)
        hsv[83:165, 179:] = (93, 199, 64)
        def frame():
            return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertTrue(bank_view(frame().image)[0])
        self.assertFalse(self.patrol.watch(frame(), .05))
        self.assertTrue(self.patrol.watch(frame(), .16))
        self.assertEqual(self.patrol.reason, "corner")
        hsv[83:165, :135] = (93, 199, 64)
        self.assertFalse(bank_view(frame().image, stalled=True)[0])

    def test_farm_pose_does_not_walk_after_distant_target(self):
        ctx = self.ctx
        ctx.last_frame = ctx.grab_frame.return_value = channel()
        ctx.character_facing = "sea"
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.live.follow_shadow", return_value=(162, 63)):
            self.assertIsNone(prepare_cast_pose(ctx, (160, 35)))
            self.assertEqual(prepare_cast_pose(ctx, (162, 63)), (162, 63))
            self.assertFalse(ctx.input.events)
            ctx.character_facing = "right"
            self.assertEqual(prepare_cast_pose(ctx, (162, 63)), (162, 63))
            self.assertEqual([e[1] for e in ctx.input.events], ["key_down", "key_up"])
            ctx.wait_interruptible.assert_any_call(.075)
            self.assertFalse(ctx.input._pressed_keys)

    def test_no_approach_on_stable_bank(self):
        frame = channel()
        with patch.object(self.patrol, "_step") as step, \
                patch("petit_fish.navigation.farm.bank_view", return_value=(False, .505, .35)):
            self.patrol._approach(frame)
            step.assert_not_called()

    def test_grass_at_posts_turns_right_even_with_opposite_waterfall(self):
        frame = channel(grass=True, slope=.62, post=97)
        cv2.line(frame.image, (0, 95), (180, 10), (230, 235, 245), 5)
        self.assertFalse(bank_view(frame.image)[0])
        self.assertAlmostEqual(grass_bank_angle(frame.image), -39.6, delta=2.)
        with patch.object(self.patrol, "_ready", return_value=frame), \
                patch.object(self.patrol, "_rotate") as turn, \
                patch("petit_fish.navigation.farm.shore_tilt", return_value=21.) as far_bank:
            self.patrol._align()
        self.assertAlmostEqual(turn.call_args.args[0], 39.6, delta=2.)
        far_bank.assert_not_called()

    def test_deep_snow_edge_still_triggers_alignment(self):
        frame = channel(slope=.30)
        self.assertGreaterEqual(bank_view(frame.image)[1], .63)
        self.assertTrue(self.patrol.watch(frame, .11))
        self.assertEqual(self.patrol.reason, "align")

    def test_stuck_timer_and_flicker_do_not_refill_retreat(self):
        p = self.patrol
        frame = channel()
        p.retries, p.retreat_left = 2, .04
        self.assertFalse(p.watch(frame, .1))
        frame.image[80:97, 80:93] = 255
        self.assertTrue(p.watch(frame, 3.2))
        self.assertEqual(p.reason, "stuck")
        self.assertEqual((p.retries, p.retreat_left), (2, .04))

    def test_real_progress_restores_budget_after_two_changes(self):
        p = self.patrol
        p.bypasses, p.retreat_left = 1, 0.
        p._stationary(channel(post=247).image, 2.)
        p._stationary(channel(post=188).image, 2.8)
        self.assertEqual(p.retreat_left, 0.)
        p._stationary(channel(post=64).image, 3.6)
        self.assertEqual((p.bypasses, p.retreat_left), (0, .64))

    def test_divider_cannot_trigger_corner_or_endless_retreat(self):
        p = self.patrol
        frame = channel(divider=True)
        self.assertTrue(on_divider_lip(frame.image))
        with patch.object(p, "_ready", return_value=frame), patch.object(p, "_step") as step, \
                patch.object(p, "_rotate") as rotate:
            for attempt in range(4):
                p.elapsed = attempt*3.
                p._approach(frame, stuck=True)
            events = len(step.call_args_list)
            with self.assertRaisesRegex(ValueError, "地形仍未移动"):
                p._approach(frame, stuck=True)
            self.assertEqual(events, len(step.call_args_list))
        rotate.assert_not_called()
        self.assertIsNone(p.turn_dx)
        back = [c.args[1] for c in step.call_args_list if c.args[0] == "s"]
        self.assertLessEqual(max(back), .22)
        self.assertAlmostEqual(sum(back), .64)

    def test_corner_probe_credits_partial_turn(self):
        for tries, angle in ((0, 32), (1, 48), (2, 20)):
            with self.subTest(angle=angle):
                p = FarmPatrol(self.ctx)
                p.bypasses = tries
                self.ctx.input = MockInputController()
                with patch.object(p, "_ready", return_value=channel(corner=True)), \
                        patch.object(p, "_align", return_value=channel()):
                    p._bypass(channel())
                    self.assertEqual(p.turn_dx, angle*20)
                    p._turn_corner(scan=False)
                turns = [data["dx"] for _, op, data in self.ctx.input.events if op == "move_relative"]
                self.assertEqual(sum(turns), 1800)
                self.assertEqual(p.corners, 1)

    def test_pale_pool_turn_after_fence(self):
        # 录像约第 29 秒。右后侧的水色比前方更黄，草地饱和度更高。
        hsv = np.full((200, 320, 3), (49, 118, 120), np.uint8)
        hsv[35:112] = (62, 73, 150)
        hsv[90:116, 109:145] = (20, 115, 92)
        def frame():
            return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(bank_view(frame().image)[0])
        self.assertGreater(bank_view(frame().image)[2], .50)
        # 右侧有类似浅水的独立浅色地块，和前方水道不相连。
        hsv[137:177, 184:] = (54, 74, 125)
        self.assertFalse(bank_view(frame().image, stalled=True)[0])
        hsv[100:177, 184:] = (54, 74, 125)
        self.assertTrue(bank_view(frame().image)[0])
        self.assertFalse(self.patrol.watch(frame(), .1))
        self.assertTrue(self.patrol.watch(frame(), .2))
        self.assertEqual(self.patrol.reason, "corner")

    def test_dark_lawn_and_green_water_same_brightness(self):
        # 录像 00:51，草地的 H/V 都接近池水，但饱和度高约 60。
        hsv = np.full((200, 320, 3), (58, 169, 112), np.uint8)
        hsv[35:104] = (62, 108, 110)
        hsv[128:160, 71:88] = (104, 44, 178)
        def frame():
            return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(bank_view(frame().image)[0])
        hsv[85:175, 180:] = (54, 119, 121)
        self.assertFalse(self.patrol.watch(frame(), .05))
        self.assertTrue(self.patrol.watch(frame(), .13))
        self.assertEqual(self.patrol.reason, "corner")
        hsv[85:175, :135] = (62, 108, 110)
        self.assertFalse(bank_view(frame().image, stalled=True)[0])

    def test_returning_camera_confirms_corner_without_another_step(self):
        p = self.patrol
        p.bypasses = 2
        straight, corner = channel(), channel(corner=True)
        with patch.object(p, "_rotate") as rotate, patch.object(p, "_step") as step, \
                patch.object(p, "_ready", side_effect=[straight, straight, corner, corner]):
            p._bypass(straight)
        self.assertEqual(rotate.call_args_list, [call(20), call(-20)])
        self.assertEqual(p.turn_dx, 0)
        step.assert_not_called()

    def test_last_review_rejects_flash_and_does_not_repeat_completed_turn(self):
        straight, corner = channel(), channel(corner=True)
        for turn_dx, frames in [(None, [straight, corner]), (1800, [corner, corner])]:
            with self.subTest(turn_dx=turn_dx):
                p = FarmPatrol(self.ctx)
                p.turn_dx = turn_dx
                with patch.object(p, "_ready", side_effect=frames), patch.object(p, "_step") as step:
                    with self.assertRaisesRegex(ValueError, "地形仍未移动"):
                        p._review_blockage(straight)
                self.assertEqual(p.turn_dx, turn_dx)
                step.assert_not_called()

    def test_single_corner_flash_returns_to_original_heading(self):
        p = self.patrol
        straight = channel()
        with patch.object(p, "_rotate") as rotate, patch.object(p, "_step"), \
                patch.object(p, "_ready", side_effect=[channel(corner=True)]+[straight]*8):
            p._bypass(straight)
        self.assertEqual(rotate.call_args_list, [call(32), call(-32)])
        self.assertIsNone(p.turn_dx)

    def test_water_loss_during_bypass_only_looks_around(self):
        p = self.patrol
        dry = Frame(np.full((200, 320, 3), 228, np.uint8))
        with patch.object(p, "_step") as step, patch.object(p, "_rotate") as rotate, \
                patch.object(p, "_ready", side_effect=[dry, channel()]+[dry]*5):
            with self.assertRaisesRegex(ValueError, "未看到水道"):
                p._pass_obstacle(channel(), 3, .30)
        step.assert_called_once_with("d", .30)
        self.assertEqual(sum(c.args[0] for c in rotate.call_args_list), 0)

    def test_pause_and_stop_break_turn_and_release_step_key(self):
        p = self.patrol
        with patch.object(p, "_ready", return_value=channel()):
            self.ctx.engine.is_paused = True
            with self.assertRaises(ValueError):
                p._rotate(32)
            self.assertFalse(self.ctx.input.events)
            self.ctx.engine.is_paused = False
            self.ctx.wait_interruptible.return_value = False
            with self.assertRaises(ValueError):
                p._step("d", .3)
            self.assertEqual([event[1] for event in self.ctx.input.events], ["key_down", "key_up"])
            self.ctx.is_stopped.return_value = True
            with self.assertRaises(ValueError):
                p._rotate(32)
            self.assertEqual(len(self.ctx.input.events), 2)

    def test_blocked_reviews_cycle_probe_angles_and_archive_frame(self):
        p = self.patrol
        p.bypasses = 2
        p.rest_rounds = 4  # 模拟已经进入 45s 退避且上限不再增加
        straight = channel()
        self.ctx.archiver = MagicMock()
        seen_angles = []
        with patch.object(p, "_rotate", side_effect=lambda a: seen_angles.append(a)), \
                patch.object(p, "_ready", return_value=straight):
            for _ in range(4):
                with self.assertRaisesRegex(ValueError, "地形仍未移动"):
                    p._bypass(straight)
        self.assertEqual(seen_angles, [20, -20, 32, -32, 48, -48, 20, -20])
        self.assertEqual(p.blocked_reviews, 4)
        self.assertEqual(self.ctx.archiver.archive_error.call_count, 2)
        self.assertEqual(
            [c.args[0] for c in self.ctx.archiver.archive_error.call_args_list],
            ["FarmBankBlocked", "FarmBankBlocked"],
        )
        # 一旦确认拐角，计数清零
        with patch.object(p, "_ready", return_value=channel(corner=True)):
            p._bypass(straight)
        self.assertEqual(p.blocked_reviews, 0)
