"""走线巡钓的独立画面回放，所有按键均写入模拟控制器。"""
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import FishingMode, FishingStats, Frame
from petit_fish.fishing.actions import FishingContext
from petit_fish.fishing.live import _find_fish, prepare_cast_pose, verify_cast_target
from petit_fish.gui.dashboard import LABEL_TO_MODE, MODE_TO_LABEL
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.navigation.white_line import LinePatrol, water_views
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow, farm_water_at
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.ground_line import choose_line, ground_bend, ground_lines


def path_frame(x=480, top=20, slope=0., sides=(), water=(66, 117, 144), pair=False, gap=175):
    hsv = np.full((600, 960, 3), (38, 183, 156), np.uint8)
    if -1 in sides:
        hsv[118:450, :480-gap] = water
    if 1 in sides:
        hsv[118:450, 480+gap:] = water
    for start in ([x, x+196] if pair else [x]):
        a = (round(start+(top-384)*slope), top)
        b = (round(start+216*slope), 599)
        cv2.line(hsv, a, b, (42, 46, 141), 62)
        cv2.line(hsv, a, b, (25, 30, 245), 12)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


def thin_bend(side, y, covered=False, linked=True):
    # 暮色下横线远窄于竖线，弯心有一段错位，远端略有倾斜。
    img = np.full((600, 960, 3), (48, 102, 100), np.uint8)
    stem = np.array([(480, 599), (480, y+22)], np.int32)
    arm = np.array([(480+side*74, y), (480+side*451, y+9)], np.int32)
    link = np.array([stem[-1], (480+side*62, y+20), arm[0]], np.int32)
    for color, a, b in [((70, 62, 70), 50, 20), ((209, 184, 179), 11, 2)]:
        cv2.polylines(img, [stem], False, color, a)
        cv2.polylines(img, [arm, link] if linked else [arm], False, color, b)
    if covered:
        cv2.rectangle(img, (418, 210), (542, 447), (82, 39, 37), -1)
    return Frame(img)


def fish_road(pos=(620, 320), sides=(-1, 1), gap=60):
    frame = path_frame(sides=sides, gap=gap)
    cv2.ellipse(frame.image, pos, (25, 11), 13, 0, 360, (81, 73, 23), -1)
    return frame


def pond(water=(66, 117, 144), fish=(93, 184, 81)):
    hsv = np.full((600, 960, 3), (40, 180, 185), np.uint8)
    hsv[60:350] = water
    if fish:
        cv2.ellipse(hsv, (480, 208), (25, 11), 13, 0, 360, fish, -1)
    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


class LineTests(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": "line"})
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        ctx.is_live = ctx.wait_interruptible.return_value = True
        ctx.stats = FishingStats()
        ctx.input = MockInputController()
        ctx.fish_detector = FishShadowDetector(ctx.config.fish_shadow)
        ctx.skip_fish_until = 0.
        FishingContext._init_navigator(ctx)
        ctx.coastline_navigator = CoastlineVisualNavigator(ctx)
        self.driver = ctx.river
        for module in ["navigation.white_line", "navigation.farm", "navigation.coastline", "fishing.live"]:
            hud = patch(f"petit_fish.{module}.classify_hud", return_value=Hud.READY)
            hud.start()
            self.addCleanup(hud.stop)

    def yaw(self):
        return sum(data["dx"] for _, op, data in self.ctx.input.events if op == "move_relative")

    def test_mode_and_single_line_selection(self):
        self.assertEqual(self.ctx.config.mode, FishingMode.LINE)
        self.assertEqual(LABEL_TO_MODE[MODE_TO_LABEL["line"]], "line")
        self.assertIsInstance(self.driver, LinePatrol)
        for x, direction in [(405, "a"), (360, "d")]:
            self.ctx.input = MockInputController()
            lines = ground_lines(path_frame(x, pair=True).image)
            self.assertEqual(len(lines), 2)
            chosen = choose_line(lines)
            self.assertTrue(self.driver._correct(chosen))
            self.assertEqual(self.ctx.input.events[0][2]["key"], direction)
            self.assertIsNone(choose_line([p for p in lines if p is not chosen], chosen))

    def test_lost_line_never_moves_or_switches(self):
        self.driver.path = choose_line(ground_lines(path_frame().image))
        self.ctx.grab_frame.return_value = path_frame(x=677)
        self.assertFalse(self.driver.seek())
        self.ctx.engine.stop.assert_called_once()
        self.assertFalse(any(e[1] in ("key_down", "move_relative") for e in self.ctx.input.events))

    def test_foam_is_not_a_path(self):
        hsv = np.full((600, 960, 3), (94, 190, 108), np.uint8)
        hsv[:, 302:357] = (105, 222, 155)
        hsv[:, 323:338] = (100, 121, 255)
        self.assertIsNone(choose_line(ground_lines(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))))

    def test_shadow_on_paving_does_not_end_a_straight_path(self):
        hsv = np.full((600, 960, 3), (62, 127, 82), np.uint8)
        hsv[:, 472:529] = (112, 166, 78)
        hsv[:, 494:507] = (110, 138, 204)
        cv2.circle(hsv, (500, 63), 12, (25, 142, 252), 4)
        for end in (168, 247, 600):
            image = hsv.copy()
            image[end:, 494:507] = (107, 89, 230)
            frame = Frame(cv2.cvtColor(image, cv2.COLOR_HSV2BGR))
            self.ctx.grab_frame.return_value = frame
            _, line = self.driver._locate()
            self.assertLess(line.top, .20)
            self.assertIsNone(self.driver.bend)
        self.assertEqual(self.yaw(), 0)

    def test_straight_line_continues_through_short_color_break(self):
        hsv = cv2.cvtColor(path_frame().image, cv2.COLOR_BGR2HSV)
        hsv[:170, 450:511] = (112, 165, 75)
        hsv[:170, 474:487] = (110, 173, 220)
        line = choose_line(ground_lines(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)),
                           choose_line(ground_lines(path_frame().image)))
        self.assertIsNotNone(line)
        self.assertLess(line.top, .26)

    def test_blue_stripe_surrounded_by_water_is_not_paving(self):
        hsv = np.full((600, 960, 3), (100, 172, 81), np.uint8)
        hsv[:, 474:487] = (110, 138, 204)
        self.assertFalse(ground_lines(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)))

    def test_reversal_waits_for_stable_view_and_flips_lateral(self):
        driver = self.driver
        self.ctx.grab_frame.return_value = path_frame(x=540)
        driver.path = choose_line(ground_lines(self.ctx.grab_frame.return_value.image))
        driver._reverse()
        self.assertTrue(driver.after_turn)
        blank = Frame(np.zeros((600, 960, 3), np.uint8))
        self.ctx.grab_frame.side_effect = [blank]*5+[path_frame(x=420)]
        _, found = driver._locate()
        self.assertAlmostEqual(found.lateral, -.10, delta=.01)
        self.assertFalse(driver.after_turn)
        self.assertEqual(self.yaw(), 3600)
        self.assertFalse(self.ctx.input._pressed_keys)

    def test_walk_and_reverse_before_leaving_line(self):
        ctx = self.ctx
        straight, end = path_frame(), path_frame(top=181)
        def grab():
            if abs(self.yaw()) >= 3600:
                return straight
            return end if self.driver.steps else straight
        ctx.grab_frame.side_effect = grab
        ctx.is_stopped.side_effect = lambda: self.driver.steps >= 2
        self.driver.seek()
        self.assertEqual(ctx.stats.waypoints_reached, 1)
        self.assertEqual(self.yaw(), 3600)
        self.assertEqual([e[2]["key"] for e in ctx.input.events if e[1] == "key_down"], ["w", "w"])
        ctx.engine.stop.assert_not_called()

    def test_detect_both_sides_while_walking_and_restore_on_miss(self):
        ctx = self.ctx
        empty = path_frame(sides=(-1, 1), gap=60)
        line = choose_line(ground_lines(empty.image))
        for _ in range(3):
            self.assertIsNone(self.driver._walking_target(empty, line))
        self.assertEqual(self.yaw(), 0)
        blank = pond(fish=None)
        ctx.grab_frame.side_effect = lambda: blank if abs(self.yaw()) > 700 else empty
        totals = []
        for idx, pos in enumerate([(340, 320), (620, 320)]):
            self.driver.travel = idx * 2.0
            self.driver._reset_focus()
            road = fish_road(pos)
            self.assertIsNone(self.driver._walking_target(road, line))
            target = self.driver._walking_target(road, line)
            self.assertIsNotNone(target)
            with patch.object(self.driver, "_scan", side_effect=lambda: totals.append(self.yaw())):
                self.assertFalse(self.driver._observe(road, target))
            self.assertIsNone(self.driver.expected)
            self.assertIsNone(self.driver._walking_target(road, line))
            self.assertEqual(self.yaw(), 0)
        self.assertEqual(len(totals), 2)
        self.assertLess(totals[0]*totals[1], 0)
        self.assertFalse(any(e[1] == "key_down" for e in ctx.input.events))

    def test_forward_held_until_fish_appears(self):
        ctx, driver = self.ctx, self.driver
        road = path_frame(sides=(-1, 1), gap=60)
        fish = fish_road((620, 320))
        ctx.grab_frame.side_effect = lambda: fish if driver.steps >= 18 else road
        ctx.is_stopped.side_effect = lambda: driver.steps > 25
        with patch("petit_fish.navigation.white_line.perf_counter", side_effect=lambda: driver.steps*.06), \
                patch.object(driver, "_scan", return_value=False), \
                patch.object(driver, "_turn", side_effect=lambda *a, **kw: self.assertFalse(ctx.input._pressed_keys)) as turn:
            driver.seek()
        self.assertTrue(turn.called)
        self.assertGreater(turn.call_args_list[0].args[0], 0)
        self.assertEqual(len([op for _, op, _ in ctx.input.events if op == "key_down"]), 2)
        self.assertIsNone(ctx.coastline_navigator._forward_timer)
        self.assertFalse(ctx.input._pressed_keys)

    def test_walking_skips_unreachable_far_fish(self):
        ctx, driver = self.ctx, self.driver
        far = fish_road((774, 210), sides=(-1, 1), gap=175)
        ctx.grab_frame.return_value = far
        ctx.is_stopped.side_effect = lambda: driver.steps >= 5
        with patch.object(driver, "_turn") as turn:
            driver.seek()
        turn.assert_not_called()
        self.assertFalse(ctx.input._pressed_keys)

    def test_running_detector_checks_every_frame_before_turning(self):
        driver = self.driver
        road = path_frame(sides=(1,), gap=60)
        fish = fish_road((620, 320))
        line = choose_line(ground_lines(road.image))
        with patch.object(self.ctx.fish_detector, "detect", wraps=self.ctx.fish_detector.detect) as detect:
            for frame in (road, fish, road, fish):
                self.assertIsNone(driver._walking_target(frame, line))
            self.assertIsNotNone(driver._walking_target(fish, line))
        self.assertEqual(detect.call_count, 5)
        self.assertEqual(self.yaw(), 0)

    def test_offset_corners_turn_once_and_keep_walking(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                ctx = self.ctx
                ctx.input = MockInputController()
                driver = ctx.river = LinePatrol(ctx)
                def grab():
                    if self.yaw() == side*1800:
                        return path_frame()
                    y = min(318, 100+driver.steps*46)
                    pts = np.array([(480, 599), (480, y+90), (480+side*96, y+65),
                                    (480+side*96, y), (480+side*460, y)], np.int32)
                    hsv = np.full((600, 960, 3), (38, 183, 156), np.uint8)
                    cv2.polylines(hsv, [pts], False, (42, 46, 141), 62)
                    cv2.polylines(hsv, [pts], False, (25, 30, 245), 12)
                    return Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
                ctx.grab_frame.side_effect = grab
                ctx.is_stopped.side_effect = lambda: driver.steps >= 7
                driver.seek()
                self.assertEqual(self.yaw(), side*1800)
                self.assertEqual(driver.steps, 7)
                self.assertFalse(ctx.input._pressed_keys)
                ctx.engine.stop.assert_not_called()

    def test_thin_dusk_bends_stay_locked_behind_character(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                ctx = self.ctx
                ctx.input = MockInputController()
                driver = ctx.river = LinePatrol(ctx)
                rows = (100, 129, 151, 186, 226, 268, 315)
                def grab():
                    if self.yaw() == side*1800:
                        return path_frame()
                    return thin_bend(side, rows[min(driver.steps, len(rows)-1)], covered=True)
                ctx.grab_frame.side_effect = grab
                ctx.is_stopped.side_effect = lambda: driver.steps >= 8
                driver.seek()
                self.assertEqual(self.yaw(), side*1800)
                self.assertEqual(driver.steps, 8)
                self.assertIsNone(driver.bend)
                self.assertFalse(ctx.input._pressed_keys)
                ctx.engine.stop.assert_not_called()

    def test_exit_visible_on_last_recheck_prevents_reversal(self):
        end = path_frame(top=181)
        driver = self.driver
        approach = choose_line(ground_lines(path_frame().image))
        driver.path = choose_line(ground_lines(end.image), approach)
        self.assertIsNotNone(driver.path)
        self.ctx.grab_frame.side_effect = [end, thin_bend(-1, 160)]
        self.assertFalse(driver._confirm_end(driver.path))
        self.assertEqual(driver.bend.side, -1)
        self.assertEqual(self.yaw(), 0)

    def test_unconnected_stripe_does_not_make_corner(self):
        for side in (-1, 1):
            image = thin_bend(side, 142, linked=False).image
            self.assertIsNone(ground_bend(image, choose_line(ground_lines(image))))

    def test_lock_then_restore_scan_and_cast_yaw(self):
        ctx = self.ctx
        road, water = fish_road((620, 320), sides=(1,)), pond()
        def grab():
            ctx.last_frame = water if self.yaw() > 400 else road
            return ctx.last_frame
        ctx.grab_frame.side_effect = grab
        self.assertTrue(self.driver.seek())
        self.assertIsNotNone(ctx.patrol_lock)
        self.assertGreater(self.yaw(), 400)
        self.assertIsNotNone(verify_cast_target(ctx, self.driver.locked_at))
        ctx.input.move_relative(-65, 0)
        self.driver.aim_turn -= 65
        self.driver._recenter()
        self.assertEqual(self.yaw(), 0)
        self.assertAlmostEqual(self.driver._locate()[1].lateral, 0., delta=.01)
        self.assertEqual([e[2]["key"] for e in ctx.input.events if e[1] == "key_down"], ["w"])

    def test_water_and_fish_adapt_together(self):
        for color, body in [
            ((90, 100, 126), (100, 156, 90)),
            ((87, 166, 193), (96, 188, 102)),
            ((65, 76, 142), (93, 119, 103)),
            ((76, 138, 170), (91, 191, 102)),
            ((81, 164, 115), (95, 213, 71)),
            ((94, 193, 103), (106, 230, 96)),
            ((102, 190, 49), (108, 221, 39)),
        ]:
            with self.subTest(water=color):
                _, sides = water_views(path_frame(sides=(-1,), water=color).image)
                self.assertEqual(set(sides), {-1})
                frame = pond(color, body)
                result = _find_fish(self.ctx, frame)
                self.assertTrue(result.hit)
                self.assertTrue(farm_water_at(frame, result.box.center))
                self.assertIsNotNone(follow_shadow(frame, result.box.center, farm=True, river=True))
                self.assertFalse(_find_fish(self.ctx, pond(color, None)).hit)

    def test_grass_between_road_and_water_blocks_cast(self):
        ctx = self.ctx
        frame = pond()
        frame.image[266:] = frame.image[-1, 0]
        result = _find_fish(ctx, frame)
        self.assertTrue(result.hit)
        ctx.target_fish = result.detail["best"]
        ctx.last_frame = ctx.grab_frame.return_value = frame
        self.driver.select_target(result, frame)
        self.assertFalse(result.hit)
        self.assertIsNone(prepare_cast_pose(ctx, (480, 208)))
        self.assertIsNone(verify_cast_target(ctx, (480, 208)))
        self.assertFalse(ctx.input.events)

    def test_near_fish_kept_when_far_fish_also_visible(self):
        frame = pond()
        cv2.ellipse(frame.image, (583, 122), (25, 11), 13, 0, 360, (81, 73, 23), -1)
        result = _find_fish(self.ctx, frame)
        self.assertEqual(len(result.detail["candidates"]), 2)
        self.driver.select_target(result, frame, previous=(583, 122))
        self.assertTrue(result.hit)
        self.assertEqual(len(result.detail["candidates"]), 1)
        self.assertAlmostEqual(result.box.center[1], 208, delta=4)

    def test_pause_during_side_look_restores_only_issued_input(self):
        ctx = self.ctx
        ctx.grab_frame.return_value = fish_road((620, 320), sides=(1,))
        def wait(_):
            if self.yaw():
                ctx.engine.is_paused = True
                return False
            return True
        ctx.wait_interruptible.side_effect = wait
        self.assertFalse(self.driver.seek())
        self.assertEqual(self.yaw(), self.driver.aim_turn)
        self.assertGreater(self.yaw(), 0)
        ctx.engine.stop.assert_not_called()
        ctx.engine.is_paused = False
        ctx.wait_interruptible.side_effect = None
        self.driver._recenter()
        self.assertEqual(self.yaw(), 0)
