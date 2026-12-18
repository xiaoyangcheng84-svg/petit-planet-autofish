"""黄昏实机漏检的合成回归画面，不依赖用户截图或真实输入。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, FishingStats
from petit_fish.fishing.live import align, cast, scan_ready
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.vision.fish_shadow import CoastlineObservation, FishShadowDetector
from petit_fish.vision.fishing_hud import Hud
from test_drag import scene


def dusk_scene(fish=True, *, x=213, y=310, mirror=False):
    # 暮色的平静水域在画面一侧，任务栏挡去左上角，靠近岸边透出草色。
    im = np.full((600, 960, 3), (57, 103, 72), np.uint8)
    yy, xx = np.mgrid[:600,:960]
    water = xx < max(x+42,310) - .03*yy
    value = (100 - .085*yy).astype(np.float32)
    im[water] = np.stack([value*.62, value*.79, value], axis=2)[water]
    if fish:
        cv2.ellipse(im, (x,y), (23,11), 8, 0, 360, (47,39,36), -1)
        cv2.fillPoly(im, [np.array([(x-16,y),(x-34,y-8),(x-34,y+6)])], (47,39,36))
    return Frame(cv2.flip(im, 1) if mirror else im)


class TestDuskPatrol(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.config = load_config()
        ctx.config.settle.auto_eat_food = False
        ctx.is_live = True
        ctx.skip_fish_until = 0.
        ctx.is_stopped.return_value = False
        ctx.input = MockInputController()
        ctx.stats = FishingStats()
        ctx.target_fish = None
        ctx.fish_detector = FishShadowDetector(ctx.config.fish_shadow)
        self.nav = CoastlineVisualNavigator(ctx)

    def test_lock_edge_fish_before_turning(self):
        for mirror in (False, True):
            f = dusk_scene(y=317, mirror=mirror)
            self.ctx.grab_frame.side_effect = [f, f, None]
            with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
                self.assertTrue(self.nav.patrol_step_until_fish(3., 0.))
            self.assertFalse(any(e[1] in ("key_down", "move_relative") for e in self.ctx.input.events))
            self.assertIsNotNone(follow_shadow(f, self.ctx.target_fish.center))
            self.assertAlmostEqual(self.ctx.target_fish.center[1], 317, delta=4)

    def test_water_without_fish_guides_turn_and_flat_sand_is_rejected(self):
        for mirror, sign in ((False,-1), (True,1)):
            f = dusk_scene(fish=False, mirror=mirror)
            self.assertFalse(self.ctx.fish_detector.detect(f).hit)
            obs = self.ctx.fish_detector.extract_coastline(f)
            self.assertGreater(obs.water_ratio, .12)
            self.assertGreater(self.nav.coast_controls(obs, 2.+sign*.3)[1]*sign, 0)
        sand = np.full((600,960,3), (52,62,80), np.uint8)
        self.assertFalse(self.ctx.fish_detector.extract_coastline(Frame(sand)).has_water)

    def test_align_side_fish_stops_before_player_mask(self):
        x = [154.]
        def move(op, data):
            if op == "move_relative":
                x[0] -= data["dx"]*960/1200
        self.ctx.input = MockInputController(on_event=move)
        self.ctx.grab_frame.side_effect = lambda: dusk_scene(x=round(x[0]), y=317)
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
            self.ctx.target_fish = scan_ready(self.ctx, self.ctx.grab_frame()).detail["best"]
            result = align(self.ctx, self.ctx.target_fish.center)
        self.assertIsNotNone(result)
        self.assertTrue(.36 <= result[0]/960 < .43)
        self.assertLess(len(self.ctx.input.events), 9)

    def test_low_side_fish_in_grey_green_water_before_night(self):
        im = np.full((600,960,3), (57,103,72), np.uint8)
        for y in range(600):
            v = round(120-.14*y)
            im[y,:240] = (v-3,v,v-19)
        cv2.ellipse(im, (66,403), (26,13), -10, 0, 360, (45,35,20), -1)
        cv2.fillPoly(im, [np.array([(47,406),(25,400),(25,415)])], (45,35,20))
        for mirror in (False,True):
            f = Frame(cv2.flip(im,1) if mirror else im)
            with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
                r = scan_ready(self.ctx, f)
            self.assertTrue(r.hit)
            self.assertTrue(self.nav.can_lock_fish(self.ctx.fish_detector.extract_coastline(f)))
            self.assertIsNotNone(follow_shadow(f, r.box.center))
            self.assertAlmostEqual(r.box.center[1], 403, delta=5)
        im[375:430,:130] = (62,65,46)
        im[384:422,32:96] = (45,35,20)
        # 矩形暗柱没有鱼的轮廓，不能仅凭颜色放行。
        self.assertFalse(self.ctx.fish_detector.detect(Frame(im), max_y_ratio=.56, patrol_sides=True).hit)

    def test_dusk_shoal_is_tracked_during_drag(self):
        target = (696, 300)
        def render(held, marker=None):
            hit = marker is not None and np.linalg.norm(marker+[0,8]-target) < 27
            f = scene(marker=tuple(marker) if marker is not None else None, solid=hit, held=held)
            water = np.all(f.image == (140,98,4), axis=2)
            panel = np.full_like(f.image, (54,62,78))
            for pt in ((662,295),(692,312),(717,290),(726,313)):
                cv2.ellipse(panel, pt, (13,6), 10, 0, 360, (53,47,48), -1)
            f.image[water] = panel[water]
            return f
        ctx = self.ctx
        ctx.last_frame = render(False)
        ctx.target_fish = MagicMock(label="shoal")
        ctx.cast_failures = 0
        marker = np.array([640,334])
        def move(op, data):
            if op == "move_relative":
                self.assertTrue(ctx.input.is_button_down())
                marker[:] += np.rint(np.array([data["dx"], data["dy"]])*.66).astype(int)
        ctx.input = MockInputController(on_event=move)
        ctx.grab_frame.side_effect = lambda: render(True, marker if ctx.input.is_button_down() else None)
        with patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = (i*.025 for i in range(500))
            self.assertTrue(cast(ctx, target))
        self.assertTrue(any(e[1] == "move_relative" for e in ctx.input.events))
        self.assertFalse(ctx.input.is_button_down())

    def test_no_blind_spin_or_restart_on_edge_flicker(self):
        lost = CoastlineObservation(False, 0., (.5,.5), .5, 0.)
        edge = CoastlineObservation(True, .14, (.21,.4), .45, 2.)
        sequence = [edge]*5+[lost]*3
        commands = []
        for i in range(80):
            if i%8 == 0:
                self.nav._reset_motion()
            commands.append(self.nav.coast_controls(sequence[i%8], 1.+i*.3))
        self.assertLessEqual(sum(bool(cmd[1]) for cmd in commands), self.nav._MAX_IDLE_TURNS)
        self.assertTrue(all(not side and key is None for _, _, side, key in commands))
        self.assertEqual(commands[-1], ("WAIT_SEA",0,False,None))
        found = CoastlineObservation(True, .42, (.53,.3), .45, 0.)
        for t in (27.,27.3,27.6,27.9):
            status, _, side, _ = self.nav.coast_controls(found, t)
        self.assertTrue(side)
        self.assertEqual(self.nav._idle_turns, 0)

    def test_lost_after_turn_retraces_once_then_stops(self):
        edge = CoastlineObservation(True, .21, (.24,.4), .46, 0.)
        lost = CoastlineObservation(False, 0., (.5,.5), .5, 0.)
        self.assertLess(self.nav.coast_controls(edge, 2.)[1], 0)
        turns = [self.nav.coast_controls(lost, 2.45+i*.25)[1] for i in range(25)]
        self.assertGreater(turns[0], 0)
        self.assertLessEqual(sum(map(abs, turns)), 9*48)
        self.assertFalse(any(turns[10:]))


if __name__ == "__main__":
    unittest.main()
