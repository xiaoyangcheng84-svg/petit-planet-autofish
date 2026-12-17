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

    def test_interrupted_bypass_does_not_keep_walking(self):
        f = Frame(ramp())
        self.ctx.grab_frame.side_effect = [f, None]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            self.assertFalse(self.nav._bypass_pier(inspect_pier(f.image,True)))
        self.assertFalse(self.ctx.input._pressed_keys)
        self.assertEqual([e[2]['key'] for e in self.ctx.input.events if e[1]=='key_down'], ['s'])

    def test_partial_view_of_deck_rechecks_during_crossing(self):
        # 实机先看到上层码头，横移两步才看清贴近角色的栏杆。
        def ramp_at(bottom):
            return PierView(-4., bottom, .88, 0., bool(bottom), .032)
        sequence = [.64, .47, .45, .93, .82, .60, .43] + [0.]*10
        self.ctx.grab_frame.return_value = Frame(ramp())
        self.ctx.fish_detector.extract_coastline.return_value = shore()
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.navigation.coastline.inspect_pier", side_effect=list(map(ramp_at, sequence))):
            self.assertTrue(self.nav._bypass_pier(ramp_at(.64)))
        keys = [e[2]['key'] for e in self.ctx.input.events if e[1]=='key_down']
        self.assertEqual(keys, list("sddsssdddddd"))
        self.assertEqual(self.nav.direction, "clockwise")
        self.assertFalse(self.ctx.input._pressed_keys)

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

    def test_rail_retreat_brakes_before_turn_and_blocks_reentry(self):
        self.ctx.grab_frame.return_value = Frame(ramp())
        self.ctx.skip_fish_until = 0.
        self.ctx.fish_detector.extract_coastline.return_value = shore(.42, .36)
        wall = PierView(0., 0., .41, 0., False, .09, -1)
        clear = PierView(0., 0., .55, 0., False, .21)
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",side_effect=[wall,clear,clear]):
            self.assertTrue(self.nav._leave_corner(wall))
        self.assertEqual(self.nav.direction, "ccw")
        self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"],list("ssa"))
        self.assertFalse(self.ctx.input._pressed_keys)
        self.assertEqual(self.nav.coast_controls(shore(.27),self.nav._forward_allowed-.3)[2:],(False,None))

    def test_rail_retreat_stops_if_hud_is_lost(self):
        self.ctx.grab_frame.return_value = None
        self.assertFalse(self.nav._leave_corner(PierView(0.,0.,.45,0.,False,.08,1)))
        self.assertFalse(self.ctx.input._pressed_keys)
        self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"],["s"])

    def test_pier_uses_measured_progress_beyond_four_back_steps(self):
        # 19:59:18 的前五次实测值。后续模拟桥口遮住海面，跨过后桥出现在另一侧。
        for direction, key in (("clockwise", "d"), ("ccw", "a")):
            nav = CoastlineVisualNavigator(self.ctx, direction)
            self.ctx.input = MockInputController()
            self.ctx.grab_frame.return_value = Frame(ramp())
            lost = shore(.5, 0.)
            self.ctx.fish_detector.extract_coastline.side_effect = [lost]*4 + [shore()]
            steps = iter([.88, .86, .80, .70, .58, .46, 0., 0., 0., 0.])
            def observe(image, right, **opts):
                bottom = next(steps) if right == (direction == "clockwise") else .62
                return PierView(1.5, bottom, .84, 0., bool(bottom), 0.)
            with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                 patch("petit_fish.navigation.coastline.inspect_pier", side_effect=observe):
                self.assertTrue(nav._bypass_pier(PierView(1.5,.88,.84,0.,True,.10)))
            keys = [e[2]['key'] for e in self.ctx.input.events if e[1]=='key_down']
            self.assertEqual(keys, list("sssss"+key*3+"w"))
            self.assertEqual(nav.direction, direction)
            self.assertFalse(self.ctx.input._pressed_keys)

    def test_stalled_pier_reverses_once_without_pushing(self):
        view = PierView(0., .81, .78, 0., True, .01)
        self.ctx.grab_frame.return_value = Frame(ramp())
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",return_value=view):
            self.assertTrue(self.nav._bypass_pier(view))
        self.assertEqual(self.nav.direction,"ccw")
        self.assertEqual([e[2]['key'] for e in self.ctx.input.events if e[1]=='key_down'], list("ssa"))
        self.assertFalse(self.ctx.input._pressed_keys)

    def test_bad_turn_is_undone_before_leaving_pier(self):
        view = PierView(-36.6, .64, .8, 0., True, .04)
        lost = PierView(0., 0., .8, 0., False, .0)
        self.ctx.grab_frame.return_value = Frame(ramp())
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",side_effect=[lost,lost,view,view,lost,lost,view,view,lost,lost,view]), \
             patch.object(self.ctx.input, "move_relative") as turn:
            self.assertTrue(self.nav._bypass_pier(view, Frame(ramp())))
        self.assertEqual([c.args[0] for c in turn.call_args_list], [-35,35]*3)
        self.assertEqual(self.nav.direction, "ccw")
        self.assertFalse(self.ctx.input._pressed_keys)

    def test_lost_boards_at_logged_angle_recover_original_direction(self):
        # 20:53:55 的入射角与下沿，后续模拟转镜时板缝丢失，退一步后重新出现。
        initial = PierView(22.5, .61, .75, 0., True, .07)
        lost = PierView(0., 0., .80, 0., False, .08)
        aligned = PierView(5., .52, .78, 0., True, .10)
        entrance = PierView(4., .41, .80, 0., True, .10)
        sequence = [lost, lost, initial, aligned, entrance, lost, lost, lost, initial]
        self.nav.direction = "ccw"
        self.ctx.grab_frame.return_value = Frame(ramp())
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",side_effect=sequence):
            self.assertTrue(self.nav._bypass_pier(initial, Frame(ramp())))
        self.assertEqual(self.nav.direction, "ccw")
        self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"],list("ssaaa"))
        self.assertFalse(self.ctx.input._pressed_keys)

    def test_ramp_has_priority_over_rail(self):
        view = PierView(2., .75, .75, 0., True, .12, -1)
        self.ctx.is_live = True
        self.ctx.grab_frame.side_effect = [Frame(ramp()), Frame(ramp()), None]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",return_value=view), \
             patch.object(self.nav, "_bypass_pier",return_value=True) as bypass, \
             patch.object(self.nav, "_leave_corner") as escape:
            self.nav.patrol_step_until_fish()
        bypass.assert_called_once()
        escape.assert_not_called()
        self.assertEqual(self.nav.direction, "clockwise")

    def test_rail_reacquires_entrance_before_reversing(self):
        wall = PierView(0., 0., .52, 0., False, .06, -1)
        entry = PierView(3., .64, .70, 0., True, .13)
        f = Frame(ramp())
        self.ctx.grab_frame.return_value = f
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.inspect_pier",return_value=entry), \
             patch.object(self.nav, "_bypass_pier",return_value=True) as bypass:
            self.assertTrue(self.nav._leave_corner(wall))
        bypass.assert_called_once_with(entry,f)
        self.assertEqual(self.nav.direction,"clockwise")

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

    def test_search_is_bounded_and_waits_for_confirmed_water(self):
        lost = shore(.5, 0.)
        for i in range(65):
            if i % 7 == 0:
                self.nav._reset_motion()
            status, dx, side, key = self.nav.coast_controls(lost, 1.+i*.25)
            self.assertFalse(side)
            self.assertIsNone(key)
        self.assertEqual((status, dx), ("WAIT_SEA", 0))
        self.assertEqual(self.nav.coast_controls(shore(), 18.)[0], "CHECK_SEA")
        self.assertEqual(self.nav.coast_controls(lost, 18.3)[0], "WAIT_SEA")
        self.assertEqual(self.nav.coast_controls(shore(), 19.)[0], "CHECK_SEA")
        self.assertEqual(self.nav.coast_controls(shore(), 19.2)[0], "COAST_SLIDE")

    def test_camera_returns_to_start_ends_search(self):
        rng = np.random.default_rng(7)
        start = rng.integers(0,256,(300,480,3),dtype=np.uint8)
        for i in range(9):
            self.nav.coast_controls(shore(.5, 0.), 1.+i*.25)
            self.nav._check_sweep(start if i in (0,8) else 255-start)
        self.assertEqual(self.nav.coast_controls(shore(.5, 0.), 4.), ("WAIT_SEA", 0, False, None))

    def test_no_retreat_onto_grass(self):
        view = PierView(0., .9, .28, .38, True, .05)
        with patch("petit_fish.navigation.coastline.classify_hud",return_value=Hud.READY), \
                patch("petit_fish.navigation.coastline.inspect_pier",return_value=view):
            self.assertTrue(self.nav._bypass_pier(view))
        self.assertFalse(any(e[1]=='key_down' for e in self.ctx.input.events))
        self.assertEqual(self.nav.direction, 'ccw')
