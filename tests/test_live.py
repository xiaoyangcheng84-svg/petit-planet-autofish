"""实机分支回归。合成图只包含颜色与局部 HUD，不读取个人录像。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, TensionZone, RecognitionResult, FishingStats, ReelCommand, TensionSample
from petit_fish.fishing.actions import AimAndCastAction, SkipSettlementAction, ResumeFishingRecognizer
from petit_fish.fishing.live import reel, scan_ready
from petit_fish.fishing.tension_controller import TensionReelController
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.bite_detector import BiteFusionDetector
from petit_fish.vision.fish_shadow import FishShadowDetector, CoastlineObservation
from petit_fish.vision.fishing_hud import Hud, classify_hud, catch_banner, cast_marker, low_stamina_hud
from petit_fish.vision.line_color import LineTracker, read_line
from petit_fish.vision.roi import imread_unicode


def water():
    return np.full((800, 1280, 3), (140, 98, 4), np.uint8)


def ready():
    img = water()
    rod = imread_unicode(ROOT / "assets/templates/hud_rod.png")
    img[723:773, 1128:1181] = rod
    return Frame(img)


class TestLive(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.ctx = MagicMock()
        self.ctx.config = self.cfg
        self.ctx.input = MockInputController()
        self.ctx.is_stopped.return_value = False
        self.ctx.is_live = True
        self.ctx.stats = FishingStats()
        self.ctx.tension_controller = TensionReelController(self.cfg.tension)
        self.ctx.fish_detector = FishShadowDetector(self.cfg.fish_shadow)
        self.ctx.target_fish = None
        self.ctx.navigator = None

    def test_left_hook_and_no_yellow_blob_trigger(self):
        detector = BiteFusionDetector(self.cfg.bite)
        img = water()
        cv2.circle(img, (271, 445), 24, (25, 205, 255), -1)
        self.assertFalse(detector.detect_hook(Frame(img)).hit)
        tpl = imread_unicode(ROOT / "assets/templates/real_bite_hook.png")
        img[420:470, 245:291] = cv2.resize(tpl, (46, 50))
        self.assertTrue(detector.detect_hook(Frame(img)).hit)

    def test_line_color_both_sides(self):
        colors = [((244, 238, 226), TensionZone.SAFE), ((138, 248, 222), TensionZone.WARNING),
                  ((159, 104, 223), TensionZone.DANGER), ((10, 10, 248), TensionZone.DANGER)]
        for bgr, expected in colors:
            for rev in (False, True):
                img = water()
                cv2.line(img, (235, 485), (995, 210), bgr, 2, cv2.LINE_AA)
                sample = read_line(Frame(cv2.flip(img, 1) if rev else img))
                self.assertNotEqual(sample.color, "unknown")
                self.assertEqual(sample.sample.zone, expected)

    def test_nearly_horizontal_red_line_and_yellow_above_shallows(self):
        img = np.full_like(water(), (176, 181, 90))
        img[:270] = (245,235,218)
        cv2.line(img, (310,340), (1030,359), (135,125,221), 2, cv2.LINE_AA)
        self.assertEqual(read_line(Frame(img)).color, "red")
        img[270:] = (176,181,90)
        cv2.line(img, (290,290), (970,495), (130,230,214), 2, cv2.LINE_AA)
        self.assertEqual(read_line(Frame(img)).color, "yellow")

    def test_flat_line_beats_wave_and_rod(self):
        for bgr, expected in [((160,136,176), "red"), ((255,249,192), "white")]:
            img = water()
            cv2.line(img, (640,197), (990,246), (255,250,224), 3)
            cv2.line(img, (274,421), (507,324), (112,88,242), 4)
            cv2.line(img, (508,324), (1042,329), bgr, 2)
            self.assertEqual(read_line(Frame(img)).color, expected)

    def test_lost_color_cannot_hold_forever(self):
        ctrl = self.ctx.tension_controller
        white = TensionSample(0., 0., 0., 0., TensionZone.SAFE, 0)
        lost = TensionSample(.5, .5, .5, 0., TensionZone.WARNING, 0)
        self.assertEqual(ctrl.step_live(white, 1.).command, ReelCommand.HOLD)
        self.assertEqual(ctrl.step_live(lost, 1.06).command, ReelCommand.HOLD)
        self.assertEqual(ctrl.step_live(lost, 1.15).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(lost, 1.29).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(lost, 1.43).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(white, 1.45).command, ReelCommand.HOLD)

    def test_unknown_is_not_a_permanent_tap_source(self):
        ctrl = self.ctx.tension_controller
        lost = TensionSample(.5, .5, .5, 0., TensionZone.WARNING, 0)
        ctrl.step_live(TensionSample(1.,1.,1.,0.,TensionZone.DANGER,200), 0.)
        for t in (.2,.42,.68,1.,2.,4.):
            self.assertEqual(ctrl.step_live(lost,t).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(TensionSample(0.,0.,0.,0.,TensionZone.SAFE,0),4.3).command,
                         ReelCommand.HOLD)

    def test_slow_frames_recover_from_red_on_wide_screens(self):
        for w,h in ((960,540),(1920,1080),(3440,1440),(2560,1600)):
            tracker = LineTracker()
            colors = []
            for t, color in [(1., (155,88,233)),(1.5,(243,237,229)),(2.,(243,237,229))]:
                img = np.full((h,w,3),(140,98,4),np.uint8)
                cv2.line(img,(w//2-h//5,h//2),(w//2+h//5,h//3),color,2,cv2.LINE_AA)
                colors.append(tracker.read(Frame(img,t)).color)
            self.assertEqual(colors,['red','red','white'])

    def test_column_in_cropped_margin_and_grass_filter(self):
        from petit_fish.core.types import FishShadowCandidate, PixelRect
        from petit_fish.vision.fish_shadow import _attached_to_scenery
        c = FishShadowCandidate(PixelRect(430,84,20,24),.8,False,.001,'fish_shadow')
        im = np.full((600,960,3),(138,100,3),np.uint8)
        im[84:108,430:450] = (86,62,14)
        self.assertFalse(_attached_to_scenery(im,c))
        im[58:84,427:453] = (64,53,51)
        self.assertTrue(_attached_to_scenery(im,c))
        hsv = np.full((600,960,3),(95,224,125),np.uint8)
        hsv[60:122:3,419:460,2] = 100
        hsv[84:108,430:450] = (96,225,90)
        self.assertTrue(_attached_to_scenery(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),c))
        hsv[84:108,430:450] = (103,220,82)
        self.assertFalse(_attached_to_scenery(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),c))

    def test_bridge_shadow_crosses_scan_boundary_but_fish_remains_isolated(self):
        from petit_fish.core.types import FishShadowCandidate, PixelRect
        from petit_fish.vision.fish_shadow import _attached_to_scenery
        sea = np.full((600, 960, 3), (98, 224, 112), np.uint8)
        sea[38:87, 415:522] = (99, 216, 87)
        sea[84:98, 442:503] = (98, 205, 81)
        sea[84:102, 655:699] = (101, 222, 102)
        sea[68:84, 660:694] = (101, 224, 106)
        im = cv2.cvtColor(sea, cv2.COLOR_HSV2BGR)
        for label in ("fish_shadow", "shoal", "gold_fish"):
            shadow = FishShadowCandidate(PixelRect(442,84,61,14), .83, label == "gold_fish", .0012, label)
            self.assertTrue(_attached_to_scenery(im, shadow))
        fish = FishShadowCandidate(PixelRect(655,84,44,18), .82, False, .001, "fish_shadow")
        self.assertFalse(_attached_to_scenery(im, fish))

    def test_daytime_pier_reflection_rejected_locally(self):
        from petit_fish.core.types import FishShadowCandidate, PixelRect
        from petit_fish.vision.fish_shadow import _attached_to_scenery
        sea = np.full((600, 960, 3), (94, 192, 175), np.uint8)
        sea[140:182, 490:680] = (14, 150, 185)
        sea[197:211, 550:575] = (89, 152, 134)
        sea[197:211, 730:755] = (89, 152, 134)
        im = cv2.cvtColor(sea, cv2.COLOR_HSV2BGR)
        for x, blocked in ((550, True), (730, False)):
            target = FishShadowCandidate(PixelRect(x,197,25,14), .75, False, .001, "fish_shadow")
            self.assertEqual(_attached_to_scenery(im, target), blocked)

    def test_bright_horizon_does_not_mask_red_line(self):
        img = water()
        img[:272] = (250, 240, 227)
        cv2.line(img, (205,235), (700,465), (118,99,235), 2, cv2.LINE_AA)
        for f in (Frame(img), Frame(cv2.flip(img, 1))):
            self.assertEqual(read_line(f).color, "red")

    def test_red_object_not_a_line_and_lost_signal_not_safe(self):
        img = water()
        cv2.circle(img, (640, 360), 95, (40, 45, 245), -1)
        sample = read_line(Frame(img))
        self.assertEqual(sample.color, "unknown")
        self.assertEqual(sample.sample.zone, TensionZone.WARNING)

    def test_map_and_empty_sea_never_cast(self):
        img = water()
        cv2.circle(img, (1229, 38), 16, (250, 250, 250), -1)
        cv2.circle(img, (48, 265), 10, (250, 250, 250), -1)
        f = Frame(img)
        self.assertEqual(classify_hud(f), Hud.MAP)
        self.assertFalse(scan_ready(self.ctx, f).hit)
        self.assertEqual(classify_hud(ready()), Hud.READY)
        self.assertFalse(scan_ready(self.ctx, ready()).hit)
        self.ctx.grab_frame.return_value = f
        nav = CoastlineVisualNavigator(self.ctx)
        self.assertFalse(nav.patrol_step_until_fish())
        self.assertFalse(AimAndCastAction().run(self.ctx, RecognitionResult(False), {}))
        self.assertFalse(any(e[1].endswith("down") for e in self.ctx.input.events))

    def test_snow_and_bright_menus_are_not_map_controls(self):
        img = np.full_like(water(), (207, 230, 242))
        self.assertEqual(classify_hud(Frame(img)), Hud.UNKNOWN)
        img = water()
        cv2.rectangle(img, (1200, 0), (1279, 90), (223, 240, 255), -1)
        cv2.putText(img, "SNOW", (20, 270), 0, .7, (240, 240, 255), 3)
        self.assertEqual(classify_hud(Frame(img)), Hud.UNKNOWN)
        img = water()
        for pt in [(1222, 40), (47, 265)]:
            cv2.circle(img, pt, 21, (42,46,53), -1)
        for a, b in [((1213,31),(1231,49)), ((1213,49),(1231,31)),
                     ((47,258),(47,272)), ((40,265),(54,265))]:
            cv2.line(img,a,b,(240,250,255),6)
        self.assertEqual(classify_hud(Frame(img)), Hud.MAP)

    def test_resume_fishing_rejects_a_single_flicker(self):
        recog = ResumeFishingRecognizer()
        states = [Hud.READY, Hud.CAST, Hud.READY, Hud.CAST, Hud.CAST, Hud.REEL]
        with patch("petit_fish.fishing.actions.classify_hud", side_effect=states):
            result = [recog.analyze(self.ctx, Frame(water(), n*.08), {}).hit for n in range(len(states))]
        self.assertEqual(result, [False, False, False, False, True, True])

    def test_lost_target_cancels_cast(self):
        f = ready()
        cv2.ellipse(f.image, (675, 228), (12, 26), 5, 0, 360, (91, 56, 5), -1)
        res = scan_ready(self.ctx, f)
        self.assertTrue(res.hit)
        self.ctx.target_fish = res.detail["best"]
        self.ctx.grab_frame.return_value = ready()
        self.assertFalse(AimAndCastAction().run(self.ctx, res, {}))
        self.assertFalse(self.ctx.input.events)

    def test_separate_small_fish_form_one_target(self):
        f = ready()
        for x, y in [(615, 202), (639, 206), (662, 212), (636, 223)]:
            cv2.ellipse(f.image, (x, y), (3, 8), 5, 0, 360, (101, 66, 7), -1)
        res = scan_ready(self.ctx, f)
        self.assertTrue(res.hit)
        self.assertEqual(res.detail["best"].label, "shoal")

    def test_coast_controls_distance_and_corner(self):
        nav = CoastlineVisualNavigator(self.ctx)
        def control(x, y, ratio=.44):
            return nav.coast_controls(CoastlineObservation(ratio>0, ratio, (x,.28),y,0.), 5.)
        self.assertEqual(control(.53, .42), ("COAST_RUN", 0, True, None))
        self.assertEqual(control(.55, .60)[-1], "s")
        self.assertEqual(control(.55, .27)[-1], "w")
        turn = control(.23, .27)
        self.assertLess(turn[1], 0)
        self.assertFalse(turn[2])
        self.assertFalse(control(.5, .5, 0.)[2])

    def test_turning_to_find_sea_is_not_a_collision(self):
        nav = CoastlineVisualNavigator(self.ctx)
        lost = CoastlineObservation(False, 0., (.5,.5),.5,0.)
        for t in range(5,13):
            status, _, strafe, adjust = nav.coast_controls(lost, float(t))
            self.assertEqual((status, strafe, adjust), ("SEEK_SEA", False, None))
        self.assertTrue(nav._unstuck_hop(lost, ready()))
        self.assertEqual(self.ctx.stats.unstuck_recoveries, 0)
        self.assertFalse(any(e[1]=="key_down" for e in self.ctx.input.events))

    def test_coast_return_before_sideways_movement(self):
        nav = CoastlineVisualNavigator(self.ctx)
        def sample(t,x,ratio,y):
            return nav.coast_controls(CoastlineObservation(True,ratio,(x,.24),y,0.),t)
        self.assertEqual(sample(1., .27, .08, .33)[0], "FACE_SEA")
        self.assertEqual(sample(2., .44, .06, .24)[2:], (False, "w"))
        self.assertEqual(sample(2.25, .49, .28, .28)[2:], (False, "w"))
        self.assertEqual(sample(3., .49, .28, .34)[2:], (False, None))
        self.assertEqual(sample(4., .51, .39, .43)[2:], (True, None))

    def test_shallows_with_waves_do_not_keep_walking_forward(self):
        nav = CoastlineVisualNavigator(self.ctx)
        def sample(t, ratio, x=.6):
            return nav.coast_controls(CoastlineObservation(ratio>.04, ratio,(x,.22),.284,-1.), t)
        self.assertEqual(sample(1., .24)[0], "RETURN_SEA")
        self.assertEqual(sample(1.45, .22)[0], "RETURN_SEA")
        self.assertEqual(sample(1.96, .23), ("CHECK_SEA", 0, False, None))
        self.assertEqual(sample(2.16, .22)[0], "CHECK_SEA")
        self.assertEqual(sample(2.29, .09)[2:], (False, None))
        self.assertEqual(sample(2.32, .09)[2:], (False, "w"))
        self.assertEqual(sample(2.46, 0.)[2:], (False, None))

    def test_bypass_stops_when_water_disappears(self):
        nav = CoastlineVisualNavigator(self.ctx)
        f = ready()
        self.ctx.grab_frame.return_value = f
        self.ctx.fish_detector = MagicMock()
        self.ctx.fish_detector.extract_coastline.return_value = CoastlineObservation(False,0.,(.5,.5),.5,0.)
        self.assertTrue(nav._unstuck_hop(CoastlineObservation(True,.35,(.5,.3),.4,0.), f))
        keys = [e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"]
        self.assertEqual(keys.count("d"), 1)
        self.assertNotIn("s", keys)
        self.assertNotIn("shift", keys)

    def test_float_and_banner(self):
        img = water()
        self.assertIsNone(cast_marker(Frame(img)))
        img[244:281, 611:641] = imread_unicode(ROOT / "assets/templates/cast_float.png")
        self.assertEqual(cast_marker(Frame(img)), (626, 263))
        self.assertFalse(catch_banner(Frame(img)))
        cv2.circle(img, (44, 453), 16, (85, 129, 225), -1)
        cv2.putText(img, "FISH", (77, 459), 0, .6, (244, 248, 254), 2)
        self.assertTrue(catch_banner(Frame(img)))

    def test_line_track_ignores_longer_wave_and_single_flash(self):
        tracker = LineTracker()
        def sample(t, red=True, wave=False):
            img = water()
            if wave:
                cv2.line(img, (20, 198), (1240, 218), (255, 252, 244), 3)
            color = (135, 105, 230) if red else (245, 241, 228)
            cv2.line(img, (394, 330), (928, 356), color, 2, cv2.LINE_AA)
            return tracker.read(Frame(img, t)).color
        self.assertEqual(sample(0.), "red")
        self.assertEqual(sample(.05, wave=True), "red")
        self.assertEqual(sample(.10, False), "red")
        self.assertEqual(sample(.15), "red")
        self.assertEqual(sample(.20, False), "red")
        self.assertEqual(sample(.25, False), "white")
        self.assertEqual(sample(.30), "red")

    def test_line_track_accepts_short_segment_only_near_previous_axis(self):
        tracker = LineTracker()
        img = water()
        cv2.line(img, (470, 332), (988, 332), (154, 138, 236), 2)
        self.assertEqual(tracker.read(Frame(img, .2)).color, "red")
        img[:, :825] = (140,98,4)
        self.assertEqual(tracker.read(Frame(img, .25)).color, "red")
        self.assertEqual(tracker.read(Frame(img, 1.)).color, "unknown")

    def test_reel_icon_flicker_releases_then_resumes(self):
        img = water()
        cv2.line(img, (320, 320), (961, 338), (246, 240, 228), 2)
        self.ctx.last_frame = Frame(img)
        self.ctx.grab_frame.return_value = Frame(img)
        self.ctx.wait_interruptible.return_value = True
        with patch("petit_fish.fishing.live.classify_hud",
                   side_effect=[Hud.REEL, Hud.REEL, Hud.UNKNOWN, Hud.REEL, Hud.MAP]):
            self.assertTrue(reel(self.ctx))
        self.assertEqual([e[1] for e in self.ctx.input.events], ["mouse_down","mouse_up"]*2)
        self.assertEqual(self.ctx.last_reel_outcome, "lost_hud")
        self.assertFalse(self.ctx.input.is_button_down())

    def test_reel_exit_does_not_count_as_catch(self):
        self.ctx.last_frame = ready()
        self.ctx.grab_frame.return_value = ready()
        with patch("petit_fish.fishing.live.classify_hud", side_effect=[Hud.CAST,Hud.REEL,Hud.READY]):
            self.assertTrue(reel(self.ctx))
        self.assertEqual(self.ctx.last_reel_outcome, "unconfirmed")
        self.assertEqual(self.ctx.stats.catches, 0)
        self.assertFalse(self.ctx.input.is_button_down())

    def test_reward_banner_does_not_press_space(self):
        self.ctx.grab_frame.return_value = ready()
        self.ctx.last_reel_outcome = "caught"
        self.assertTrue(SkipSettlementAction().run(self.ctx, RecognitionResult(True, algorithm="CatchBanner"), {}))
        self.assertEqual(self.ctx.stats.catches, 1)
        self.assertFalse(self.ctx.input.events)

    def test_red_repeats_taps_without_extending_cooldown(self):
        ctrl = self.ctx.tension_controller
        red = TensionSample(1., 1., 1., 0., TensionZone.DANGER, 100)
        unknown = TensionSample(.5, .5, .5, 0., TensionZone.WARNING, 0)
        yellow = TensionSample(.39, .39, .39, 0., TensionZone.WARNING, 0)
        white = TensionSample(0., 0., 0., 0., TensionZone.SAFE, 0)
        self.assertEqual(ctrl.step_live(white, .9).command, ReelCommand.HOLD)
        self.assertEqual(ctrl.step_live(yellow, .95).command, ReelCommand.HOLD)
        gap = ctrl.config.red_gap_ms / 1000.0
        for t in [1., 1. + gap * 0.4, 1. + gap * 0.8]:
            self.assertEqual(ctrl.step_live(red, t).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(red, 1. + gap + 0.01).command, ReelCommand.TAP)
        ctrl.tap_released(1.21)
        # 红线期间单帧丢色 (unknown) 保持泄力不误长按，随后红线继续短按
        self.assertEqual(ctrl.step_live(unknown, 1.21 + gap + 0.01).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(red, 1.21 + gap + 0.02).command, ReelCommand.TAP)
        # 鱼线退回黄线或白线时立即停止短按并恢复持续长按
        self.assertEqual(ctrl.step_live(yellow, 1.38).command, ReelCommand.HOLD)
        self.assertEqual(ctrl.step_live(white, 1.40).command, ReelCommand.HOLD)
        self.assertEqual(ctrl.step_live(red, 1.45).command, ReelCommand.RELEASE)
        ctrl.reset()
        self.assertEqual(ctrl.step_live(red, 2.).command, ReelCommand.RELEASE)

    def test_red_slow_frames_and_interrupt(self):
        self.ctx.last_frame = ready()
        img = water()
        cv2.line(img, (235, 485), (995, 210), (159, 104, 223), 2)
        self.ctx.grab_frame.return_value = Frame(img)
        clock = [0.]
        taps = []
        def wait(dt):
            clock[0] += dt
            if self.ctx.input.is_button_down():
                taps.append(dt)
                return len(taps) < 3
            clock[0] += .25
            return True
        self.ctx.wait_interruptible.side_effect = wait
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.REEL), \
             patch("petit_fish.fishing.live.time.perf_counter", side_effect=lambda: clock[0]):
            self.assertFalse(reel(self.ctx))
        self.assertEqual(taps, [self.cfg.tension.red_tap_ms/1000]*3)
        self.assertEqual([e[1] for e in self.ctx.input.events], ["mouse_down","mouse_up"]*3)
        self.assertFalse(self.ctx.input.is_button_down())

    def test_reel_aborted_releases_button(self):
        self.ctx.last_frame = ready()
        self.ctx.grab_frame.return_value = None
        self.assertTrue(reel(self.ctx))
        self.assertFalse(self.ctx.input.is_button_down())
        self.assertEqual(self.ctx.stats.catches, 0)

    def test_white_line_ignores_edge_yellow_rod_and_yellow_holds_continuously(self):
        img = water()
        # 主海面为长白线，最右侧边缘有一段米黄色鱼竿杆身干扰
        cv2.line(img, (260, 440), (880, 290), (244, 238, 226), 2, cv2.LINE_AA)
        cv2.line(img, (930, 320), (1070, 355), (130, 235, 225), 3, cv2.LINE_AA)
        self.assertEqual(read_line(Frame(img)).color, "white")

        # 白线掠过明亮青色天空/海面时仍准确识别为白线，不会闪红
        sky = np.full((800, 1280, 3), (232, 194, 88), np.uint8)
        cv2.line(sky, (260, 360), (920, 240), (244, 238, 226), 2, cv2.LINE_AA)
        self.assertEqual(read_line(Frame(sky)).color, "white")

        # 白线与黄线全程持续长按（绝不短按），红线退回黄线立刻恢复长按
        ctrl = self.ctx.tension_controller
        ctrl.reset()
        red = TensionSample(1., 1., 1., 0., TensionZone.DANGER, 100)
        yellow = TensionSample(.39, .39, .39, 0., TensionZone.WARNING, 0)
        for t in (0.1, 0.3, 0.6, 0.9):
            self.assertEqual(ctrl.step_live(yellow, t).command, ReelCommand.HOLD)
        self.assertEqual(ctrl.step_live(red, 1.0).command, ReelCommand.RELEASE)
        self.assertEqual(ctrl.step_live(red, 1.15).command, ReelCommand.TAP)
        ctrl.tap_released(1.20)
        self.assertEqual(ctrl.step_live(yellow, 1.25).command, ReelCommand.HOLD)

    def test_white_sidebar_panel_not_misclassified_as_reel_and_vertical_fish_detected(self):
        img = water()
        # 右侧打开全白菜单抽屉覆盖右下角，不应误判为 Hud.REEL
        img[:, 920:] = (232, 238, 242)
        self.assertEqual(classify_hud(Frame(img)), Hud.UNKNOWN)

        # 竖向窄黑鱼影应被正常检出
        f = ready()
        cv2.ellipse(f.image, (640, 250), (5, 19), 0, 0, 360, (92, 58, 5), -1)
        res = scan_ready(self.ctx, f)
        self.assertTrue(res.hit)

    def test_bridge_left_sea_close_to_shore_avoids_forward(self):
        nav = CoastlineVisualNavigator(self.ctx)
        obs = CoastlineObservation(True, 0.08, (0.26, 0.65), 0.52, -9.5)
        self.assertTrue(nav._unstuck_hop(obs))
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("d", downs)
        self.assertNotIn("w", downs)

    def test_zero_stamina_on_sand_and_one_retry(self):
        from petit_fish.fishing.food import eat_food
        low = ready()
        low.image[590:720,990:1155] = (85,127,180)
        cv2.putText(low.image, "0", (1022,660), 0, .74, (42,98,191), 3)
        cv2.putText(low.image, "Z", (1087,688), 0, .5, (235,245,255), 2)
        self.assertTrue(low_stamina_hud(low))
        self.ctx.last_eat_time = self.ctx.eat_backoff_until = 0.
        self.ctx.grab_frame.return_value = low
        self.assertTrue(eat_food(self.ctx))
        self.assertFalse(eat_food(self.ctx))
        self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"], ["z","z"])
        self.assertEqual(self.ctx.stats.stamina_refills, 0)

    def test_stamina_message_after_cast_releases_mouse_first(self):
        from petit_fish.fishing.live import cast
        ctx = self.ctx
        ctx.last_eat_time = ctx.eat_backoff_until = 0.
        ctx.last_frame = ctx.grab_frame.return_value = ready()
        ctx.target_fish = MagicMock()
        ctx.ocr.recognize.return_value = RecognitionResult(True,.98,detail={"matched_texts":["力气不足"]})
        ctx.config.cast.max_hold_ms = 600
        with patch("petit_fish.fishing.live.follow_shadow",return_value=None), patch(
                "petit_fish.fishing.live.time") as clock:
            clock.perf_counter.side_effect = [10.,10.1,10.5,10.7,10.71]
            self.assertFalse(cast(ctx,(400,330)))
        self.assertEqual([e[1] for e in ctx.input.events],["mouse_down","mouse_up","key_down","key_up"])
        self.assertEqual(ctx.input.events[-2][2]["key"],"z")

    def test_low_stamina_hud_and_scene_similarity_stuck_detection(self):
        # 1) 空白海面不应误触发低体力
        base = ready()
        self.assertFalse(low_stamina_hud(base))

        # 2) 右下角 Z 食物槽左侧出现白色高体力数字 (15) 不触发；出现橙红低体力数字 (0) + 白色 Z 图标则触发
        high = ready()
        cv2.putText(high.image, "15", (1012, 658), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 3)
        cv2.putText(high.image, "Z", (1088, 704), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2)
        self.assertFalse(low_stamina_hud(high))

        low = ready()
        # OpenCV BGR 橙红色 (B=30, G=105, R=225 -> H≈11, S≈221, V=225)
        cv2.putText(low.image, "0", (1018, 658), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 105, 225), 3)
        cv2.putText(low.image, "Z", (1088, 704), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2)
        self.assertTrue(low_stamina_hud(low))

        # 3) 锚点地形相似度：同场景微抖动仍 >=0.85（触发卡死），大幅位移场景显著下降
        scene_a = np.full((800, 1280, 3), (120, 90, 40), dtype=np.uint8)
        cv2.rectangle(scene_a, (120, 180), (540, 520), (190, 160, 130), -1)
        cv2.circle(scene_a, (950, 340), 110, (55, 75, 160), -1)
        scene_jitter = np.roll(scene_a, 18, axis=1)
        scene_moved = np.full((800, 1280, 3), (120, 90, 40), dtype=np.uint8)
        cv2.rectangle(scene_moved, (760, 400), (1180, 680), (40, 155, 85), -1)
        cv2.circle(scene_moved, (220, 260), 95, (210, 195, 175), -1)
        sig_a = CoastlineVisualNavigator._scene_signature(scene_a)
        sig_j = CoastlineVisualNavigator._scene_signature(scene_jitter)
        sig_m = CoastlineVisualNavigator._scene_signature(scene_moved)
        self.assertGreater(CoastlineVisualNavigator._scene_similarity(sig_a, sig_j), 0.85)
        self.assertLess(CoastlineVisualNavigator._scene_similarity(sig_a, sig_m), 0.50)

    def test_solid_ring_handles_luminous_fish_bridging_center(self):
        from petit_fish.vision.cast_aim import solid_ring
        img = water()
        # 实线圈 + 高亮发光稀有鱼横跨上沿并连接到中心浮漂 (90, 73)
        cv2.ellipse(img, (640, 308), (60, 38), 0, 0, 360, (245, 250, 245), 3)
        cv2.ellipse(img, (640, 286), (12, 26), 0, 0, 360, (185, 250, 245), -1)
        self.assertTrue(solid_ring(Frame(img), (640, 300)))

        # 虚线圈即使周围有明亮鱼体也不得误判为实线圈
        dashed = water()
        for deg in range(0, 360, 20):
            cv2.ellipse(dashed, (640, 308), (60, 38), 0, deg, deg + 9, (245, 250, 245), 3)
        cv2.ellipse(dashed, (640, 262), (12, 20), 0, 0, 360, (185, 250, 245), -1)
        self.assertFalse(solid_ring(Frame(dashed), (640, 300)))

    def test_luminous_rare_fish_detected_and_tracked(self):
        from petit_fish.vision.cast_aim import follow_shadow
        f = ready()
        # 在平滑海面上绘制浅黄绿高亮发光稀有鱼影（外围金绿光晕 + 纯白高亮度核，模拟实机发光鱼）
        cv2.ellipse(f.image, (620, 260), (11, 22), 15, 0, 360, (175, 252, 244), -1)
        cv2.ellipse(f.image, (620, 260), (6, 14), 15, 0, 360, (205, 255, 250), -1)
        res = scan_ready(self.ctx, f)
        self.assertTrue(res.hit)
        best = res.detail["best"]
        self.assertTrue(best.is_gold)
        self.assertEqual(best.label, "gold_fish")
        self.assertLess(abs(best.center[0] - 620), 15)
        self.assertLess(abs(best.center[1] - 260), 15)

        # 拖竿期间使用 luminous=True 可稳定跟踪移动后的发光鱼
        moved = ready()
        cv2.ellipse(moved.image, (636, 252), (11, 22), 15, 0, 360, (175, 252, 244), -1)
        cv2.ellipse(moved.image, (636, 252), (6, 14), 15, 0, 360, (205, 255, 250), -1)
        pt = follow_shadow(moved, (620, 260), luminous=True)
        self.assertIsNotNone(pt)
        self.assertLess(abs(pt[0] - 636), 12)
        self.assertLess(abs(pt[1] - 252), 12)

        # 湖面/海面正常均匀低饱和阳光反光斑 (H≈30, S≈29, V≈247) 不得误识别为发光稀有鱼
        glare = ready()
        cv2.ellipse(glare.image, (620, 260), (22, 10), 0, 0, 360, (219, 247, 247), -1)
        glare_res = scan_ready(self.ctx, glare)
        self.assertFalse(glare_res.hit)

    def test_auto_equip_rod_via_tab_wheel(self):
        from petit_fish.fishing.live import ensure_rod_equipped
        from petit_fish.vision.fishing_hud import has_other_tool_hud

        # 1) 手持鱼竿 / 空白海面 / 右侧白菜单抽屉均不得触发切竿
        self.assertFalse(has_other_tool_hud(ready()))
        self.assertFalse(has_other_tool_hud(Frame(water())))
        drawer = water()
        drawer[:, 920:] = (232, 238, 242)
        self.assertFalse(has_other_tool_hud(Frame(drawer)))

        # 2) 右下角存在冲刺图标但无鱼竿图标（手持其他工具）应识别为 other tool
        other = water()
        cv2.rectangle(other, (1210, 735), (1234, 765), (242, 248, 250), -1)
        other_frame = Frame(other)
        self.assertTrue(has_other_tool_hud(other_frame))

        # 3) ensure_rod_equipped 按住 Tab -> 上移鼠标 (0, -180) -> 松开 Tab -> 切回持竿
        self.ctx.last_equip_rod_at = 0.0
        self.ctx.grab_frame.side_effect = [other_frame, ready()]
        ok = ensure_rod_equipped(self.ctx, other_frame)
        self.assertTrue(ok)
        kinds = [e[1] for e in self.ctx.input.events]
        self.assertEqual(kinds, ["key_down", "move_relative", "key_up"])
        self.assertEqual(self.ctx.input.events[0][2]["key"], "tab")
        self.assertEqual((self.ctx.input.events[1][2]["dx"], self.ctx.input.events[1][2]["dy"]), (0, -180))
        self.assertEqual(self.ctx.input.events[2][2]["key"], "tab")

    def test_stats_floating_overlay_format_and_lifecycle(self):
        from petit_fish.core.types import PixelRect
        from petit_fish.gui.overlay import StatsFloatingOverlay, format_stats_hud

        c0, s0, e0 = format_stats_hud({"catches": 0, "gold_catches": 0, "casts": 0, "catches_per_hour": 0.0})
        self.assertEqual((c0, s0, e0), ("0 条", "0 次", "0.0 条/时"))

        c1, s1, e1 = format_stats_hud({"catches": 8, "gold_catches": 2, "casts": 10, "catches_per_hour": 42.5})
        self.assertEqual(c1, "8 条 (金 2)")
        self.assertEqual(s1, "10 次")
        self.assertEqual(e1, "42.5 条/时 · 80%")

        overlay = StatsFloatingOverlay(master=None)
        try:
            overlay.show(PixelRect(100, 50, 1280, 720))
            self.assertTrue(overlay.visible)
            overlay.update_stats({"catches": 8, "gold_catches": 2, "casts": 10, "catches_per_hour": 42.5})
            overlay.hide()
            self.assertFalse(overlay.visible)
        finally:
            overlay.destroy()
