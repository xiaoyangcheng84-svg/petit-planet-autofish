"""Synthetic, input-responsive drag tests. No game window, OS input or personal media."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, FishingStats, FishingMode
from petit_fish.fishing.actions import ResumeFishingRecognizer, BiteFusionRecognizer
from petit_fish.vision.bite_detector import BiteFusionDetector
from petit_fish.fishing.live import align, cast, prepare_cast_pose, scan_ready
from petit_fish.platform.input_ctrl import MockInputController, PostMessageController, SendInputController
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud, classify_hud, cast_marker
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.cast_aim import solid_ring, follow_shadow


def template(name):
    return imread_unicode(ROOT / f"assets/templates/{name}.png")


def scene(fish=None, marker=None, solid=False, held=False):
    img = np.full((800, 1280, 3), (140, 98, 4), np.uint8)
    cx = 1196 if held else 1128
    img[723:773, cx:cx+53] = template("hud_rod")
    if fish is not None:
        cv2.ellipse(img, fish, (15, 24), 0, 0, 360, (94, 58, 6), -1)
    if marker:
        x, y = marker
        img[y-19:y+18, x-15:x+15] = template("cast_float")
        for a in range(0, 360, 15):
            cv2.ellipse(img, (x, y+8), (58, 34), 0, a, a+(15 if solid else 6), (245, 245, 245), 2)
    return Frame(img)


class TestDrag(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode":"patrol"})
        ctx.fish_detector = FishShadowDetector(ctx.config.fish_shadow)
        ctx.input = MockInputController()
        ctx.is_stopped.return_value = False
        ctx.cast_failures = 0
        ctx.stats = FishingStats()
        ctx.config.cast.use_power_bar = False
        self.target = (550, 205)
        ctx.last_frame = scene(self.target)
        ctx.target_fish = scan_ready(ctx, ctx.last_frame).detail["best"]
        self.clock = 0.
        def wait(t):
            self.clock += max(t, .05)
            return True
        ctx.wait_interruptible.side_effect = wait

    def run_cast(self):
        with patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: self.clock
            return cast(self.ctx, self.target)

    def test_drag_feedback(self):
        # The marker moves only in response to actual recorded input while held.
        for gain in (.32, 1., 2.3):
            with self.subTest(gain=gain):
                start = np.array([654, 308])
                marker = start.copy()
                def update(op, data):
                    if op == "move_relative":
                        self.assertTrue(self.ctx.input.is_button_down())
                        marker[:] += np.rint(np.array([data["dx"], data["dy"]])*gain).astype(int)
                self.ctx.input = MockInputController(on_event=update)
                def grab():
                    if not self.ctx.input.is_button_down():
                        return scene(held=True)
                    hit = np.linalg.norm(marker + [0, 8] - self.target) < 25
                    return scene(self.target, tuple(marker), solid=hit, held=True)
                self.ctx.grab_frame.side_effect = grab
                self.assertTrue(self.run_cast())
                events = self.ctx.input.events
                self.assertEqual(events[0][1], "mouse_down")
                self.assertEqual(events[-1][1], "mouse_up")
                self.assertLess(np.linalg.norm(marker+[0, 8]-self.target), 25)
                self.assertGreater(len(events), 3)
                for _, op, data in events[1:-1]:
                    self.assertEqual(op, "move_relative")
                    self.assertLessEqual(np.hypot(data["dx"], data["dy"]), self.ctx.config.cast.drag_max_step+1)
                self.assertFalse(self.ctx.input.is_button_down())

    def test_no_release_as_success_for_missing_dashed_or_off_target_marker(self):
        self.ctx.skip_fish_until = 0.0
        for marker, solid in [(None, False), ((550, 197), False), ((680, 300), True)]:
            f = scene(self.target, marker, solid, True)
            self.assertEqual(classify_hud(f), Hud.CAST)
            self.ctx.target_fish = scan_ready(self.ctx, self.ctx.last_frame).detail["best"]
            self.ctx.grab_frame.return_value = f
            self.ctx.config.cast.max_hold_ms = 520
            self.assertFalse(self.run_cast())
            self.assertEqual(self.ctx.stats.casts, 0)
            self.assertFalse(self.ctx.input.is_button_down())
        # 连续抛竿受阻自动跳过当前鱼影并继续巡逻，绝不触发 engine.pause 停机
        self.ctx.engine.pause.assert_not_called()
        self.assertGreater(self.ctx.skip_fish_until, 0.0)

    def test_fixed_near_pond_fish_without_steps(self):
        f = scene((800,450))
        self.assertFalse(scan_ready(self.ctx, f).hit)
        self.ctx.config.mode = FishingMode.FIXED
        self.ctx.last_frame = f
        target = self.ctx.target_fish = scan_ready(self.ctx, f).detail["best"]
        self.assertEqual(align(self.ctx, target.center, use_current=True), target.center)
        self.assertEqual(prepare_cast_pose(self.ctx, target.center), target.center)
        self.assertFalse(self.ctx.input.events)

    def test_fixed_manual_cast_and_bite_at_scaled_ui(self):
        self.ctx.is_live = True
        self.ctx.config.mode = FishingMode.FIXED
        self.ctx.bite_detector = BiteFusionDetector(self.ctx.config.bite)
        for scale in (.8, 1., 1.25):
            im = np.full((800,1280,3), (140,98,4), np.uint8)
            rod = cv2.resize(template("hud_rod"), None, fx=scale, fy=scale)
            y, x = round(800-77*scale), round(1280-84*scale)
            im[y:y+len(rod), x:x+rod.shape[1]] = rod
            recognize = ResumeFishingRecognizer()
            self.assertFalse(recognize.analyze(self.ctx, Frame(im,1.), {}).hit)
            self.assertTrue(recognize.analyze(self.ctx, Frame(im,1.48), {}).hit)
            self.assertFalse(BiteFusionRecognizer().analyze(self.ctx, Frame(im), {}).hit)
            factor = scale*800/1080
            hook = cv2.resize(template("real_bite_hook"), None, fx=factor, fy=factor)
            im[420:420+len(hook), 245:245+hook.shape[1]] = hook
            self.assertTrue(BiteFusionRecognizer().analyze(self.ctx, Frame(im), {}).hit)

    def test_prepare_cast_pose_turns_character_toward_sea_and_steps_for_far_fish(self):
        # 1) 横移后身体朝右侧，抛竿前自动轻点 w 扭正朝向
        self.ctx.character_facing = "right"
        self.ctx.last_frame = scene((640, 320))
        self.ctx.target_fish = scan_ready(self.ctx, self.ctx.last_frame).detail["best"]
        self.ctx.grab_frame.return_value = self.ctx.last_frame
        pt = prepare_cast_pose(self.ctx, (640, 320))
        self.assertIsNotNone(pt)
        self.assertEqual(self.ctx.character_facing, "sea")
        keys_down = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("w", keys_down)

        # 2) 鱼影太远 (y < 0.32*h) 自动向前走近水线
        self.ctx.input = MockInputController()
        far_frame = scene((640, 180))
        self.ctx.last_frame = far_frame
        self.ctx.grab_frame.return_value = far_frame
        pt_far = prepare_cast_pose(self.ctx, (640, 180))
        self.assertIsNotNone(pt_far)
        self.assertIn("w", [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"])

    def test_turn_does_not_cast_at_vanished_fish(self):
        self.ctx.character_facing = "right"
        self.ctx.grab_frame.return_value = scene()
        self.assertIsNone(prepare_cast_pose(self.ctx, self.target))
        self.assertFalse(self.ctx.input.is_button_down())

    def test_diagonal_approach_finishes_facing_water(self):
        self.ctx.character_facing = "right"
        self.ctx.grab_frame.return_value = self.ctx.last_frame
        self.assertIsNotNone(prepare_cast_pose(self.ctx, (550, 205)))
        self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"], ["w"])

    def test_moving_fish_does_not_trigger_false_range_limit(self):
        # 旧逻辑在第 10 次拖动时误判受限。鱼影每帧向右游，浮漂仅响应约 12%。
        pos = np.array([645., 279.])
        fish = [780, 287]
        self.target = tuple(fish)
        self.ctx.last_frame = scene(self.target)
        self.ctx.target_fish = scan_ready(self.ctx, self.ctx.last_frame).detail["best"]
        steps = []
        def move(op, data):
            if op == "move_relative":
                steps.append(data["dx"])
                pos[:] += np.array([data["dx"], data["dy"]])*.12
                if len(steps) <= 12:
                    fish[0] += 10
        def grab():
            if not self.ctx.input.is_button_down():
                return scene(held=True)
            return scene(tuple(fish), tuple(np.rint(pos).astype(int)), abs(pos[0]-fish[0]) < 30, True)
        self.ctx.input = MockInputController(on_event=move)
        self.ctx.grab_frame.side_effect = grab
        self.assertTrue(self.run_cast())
        self.assertGreater(max(steps), 95)
        self.assertLess(abs(pos[0]-fish[0]), 30)
        self.assertLess(len(steps), 24)

    def test_edge_cast_centers_and_invalidates_old_heading(self):
        x = [1130.]
        def move(op, data):
            if op == "move_relative":
                x[0] -= data["dx"]*1280/3150
        self.ctx.character_facing = "sea"
        self.ctx.input = MockInputController(on_event=move)
        self.ctx.grab_frame.side_effect = lambda: scene((round(x[0]), 230))
        aligned = align(self.ctx, (1130, 230))
        self.assertIsNotNone(aligned)
        self.assertLess(abs(aligned[0]-640), 44)
        self.assertLessEqual(len(self.ctx.input.events), 10)
        self.assertEqual(self.ctx.character_facing, "unknown")

    def test_upper_edge_tracking_requires_a_known_fish(self):
        self.ctx.last_frame = scene((668, 142))
        self.ctx.target_fish = scan_ready(self.ctx, self.ctx.last_frame).detail["best"]
        high = scene((661, 93))
        self.assertFalse(scan_ready(self.ctx, high).hit)
        self.ctx.grab_frame.return_value = high
        self.assertIsNotNone(align(self.ctx, (668, 142)))
        self.ctx.grab_frame.return_value = scene()
        self.assertIsNone(align(self.ctx, (661, 93)))

    def test_mouse_substeps_preserve_diagonal_displacement(self):
        ctrl = SendInputController(self.ctx.config.input, MagicMock(), lambda: None)
        ctrl._ensure_focus = MagicMock(return_value=True)
        ctrl._send = MagicMock()
        with patch("petit_fish.platform.input_ctrl.time.sleep"):
            ctrl.move_relative(-223, 2)
        sent = [call.args[0].union.mi for call in ctrl._send.call_args_list]
        self.assertEqual((sum(p.dx for p in sent), sum(p.dy for p in sent)), (-223, 2))

    def test_interruption_releases_input(self):
        self.ctx.grab_frame.side_effect = [scene(self.target, (640, 299), False, True), None]
        self.assertFalse(self.run_cast())
        self.assertEqual([e[1] for e in self.ctx.input.events], ["mouse_down", "move_relative", "mouse_up"])
        self.assertFalse(self.ctx.input.is_button_down())

    def test_partial_occlusion_and_wide_marker(self):
        f = scene((878, 264), (860, 256), True, True)
        for scale in (.9, 1., 2.):
            img = Frame(cv2.resize(f.image, None, fx=scale, fy=scale))
            marker = cast_marker(img)
            self.assertIsNotNone(marker)
            self.assertTrue(solid_ring(img, marker))
            point = follow_shadow(img, (int(878*scale), int(264*scale)))
            self.assertLess(np.linalg.norm(np.subtract(point, marker))/scale, 37)

    def test_brighter_offshore_water_and_foot_filter(self):
        f = scene()
        f.image[109:265, :] = (163, 113, 5)
        cv2.ellipse(f.image, (720, 195), (15, 20), 0, 0, 360, (139, 94, 5), -1)
        cv2.ellipse(f.image, (950, 475), (19, 27), 0, 0, 360, (76, 53, 5), -1)
        self.assertLessEqual(np.linalg.norm(np.subtract(scan_ready(self.ctx, f).box.center, (720, 195))), 2)
        self.assertIsNone(follow_shadow(f, (530, 194)))

    def test_nearby_fish_does_not_require_camera_turn(self):
        centered = (612, 205)
        self.ctx.grab_frame.return_value = scene(centered)
        self.assertIsNotNone(align(self.ctx, centered))
        self.assertFalse(self.ctx.input.events)

    def test_edge_target_turn_with_fast_and_slow_camera(self):
        for yaw in (75, 100, 270, 1200, 2200):
            with self.subTest(yaw=yaw):
                pos = [1120.]
                def turn(op, data):
                    self.assertEqual(op, "move_relative")
                    pos[0] -= data["dx"]*1280/yaw
                def grab():
                    return scene((round(pos[0]), 253))
                self.ctx.input = MockInputController(on_event=turn)
                self.ctx.grab_frame.side_effect = grab
                self.ctx.target_fish = scan_ready(self.ctx, grab()).detail["best"]
                result = align(self.ctx, self.ctx.target_fish.center)
                self.assertIsNotNone(result)
                self.assertLessEqual(abs(result[0]-640), 128)

    def test_keyboard_press_spans_frames_and_releases_on_exception(self):
        ctrl = SendInputController(self.ctx.config.input, MagicMock(), lambda: None)
        ctrl._send = MagicMock()
        with patch("petit_fish.platform.input_ctrl.time.sleep", side_effect=InterruptedError) as sleep:
            with self.assertRaises(InterruptedError):
                ctrl.press_key("e", 10)
        self.assertGreaterEqual(sleep.call_args.args[0], .120)
        self.assertEqual(ctrl._send.call_count, 2)
        self.assertFalse(ctrl._pressed_keys)

    def test_post_message_drag_button_flag(self):
        controller = PostMessageController(self.ctx.config.input, MagicMock())
        with patch.object(controller, "_hwnd", return_value=123), patch(
                "petit_fish.platform.input_ctrl.win32api.PostMessage") as post:
            controller.mouse_down()
            controller.move_relative(8, -4)
            self.assertEqual(post.call_args.args[2], 1)
            controller.mouse_up()
            controller.move_relative(0, 1)
            self.assertEqual(post.call_args.args[2], 0)
