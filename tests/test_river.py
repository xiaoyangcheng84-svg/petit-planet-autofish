"""河鱼路线关键路径，使用本地底图和模拟输入。"""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import FishingMode, Frame, FishShadowCandidate, PixelRect, Pose2D, RecognitionResult
from petit_fish.fishing.actions import RouteNavigateAction, SpotExhaustedRecognizer
from petit_fish.fishing.live import _scan_limit, prepare_cast_pose
from petit_fish.navigation.river import ShorePath, RiverDriver
from petit_fish.navigation.river_map import RiverMap, sample_arrow
from petit_fish.navigation.schema import NavigationRoute, RiverSettings, RouteInfo, Waypoint
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.roi import imread_unicode

ROOT = Path(__file__).resolve().parents[1]


def route(travel="circuit"):
    settings = RiverSettings(travel=travel, water_side="inside" if travel == "circuit" else "right")
    return NavigationRoute(name="鱼塘", info=RouteInfo(river=settings),
                           positions=[Waypoint(x=x, y=y, id=i, high_bank=i==2) for i, (x, y) in
                                      enumerate([(80,80),(250,80),(250,250),(80,250)], 1)])


class RiverTest(unittest.TestCase):
    def test_circuit_and_reverse(self):
        path = ShorePath(route())
        pos = Pose2D(100, 81, 90)
        self.assertEqual(path.locate(pos)[1].id, 2)
        self.assertEqual(path.side, 1)
        outer = route()
        outer.info.river.water_side = "outside"
        self.assertEqual(ShorePath(outer).side, -1)
        outer.positions.reverse()
        self.assertEqual(ShorePath(outer).side, 1)
        for _ in range(4):
            path.advance()
        self.assertEqual(path.index, 0)
        path = ShorePath(route("return"))
        path.locate(pos)
        for _ in range(3):
            path.advance()
        self.assertEqual(path.direction, -1)
        self.assertEqual(path.locate(Pose2D(81, 250, -90))[1].id, 3)
        with self.assertRaises(ValueError):
            path.locate(Pose2D(160, 160, 90))

    def test_map_shift_rotation_and_missing_arrow(self):
        base = cv2.resize(imread_unicode(ROOT/"assets/maps/yuanhangxing_island.png"), (960,600))
        frame = base.copy()
        arrow = np.int32([[19,0],[-11,-11],[-6,0],[-11,11]])
        cv2.fillPoly(frame, [arrow+(503,298)], (0,122,255))
        cal = sample_arrow(frame, (503,298), (522,298), (0,0), 1.)
        matcher = RiverMap(base, cal)
        shifted = cv2.warpAffine(base, np.float32([[1,0,43],[0,1,24]]), (960,600))
        with self.assertRaises(ValueError):
            matcher.locate(shifted)
        cv2.fillPoly(shifted, [arrow @ np.int32([[0,1],[-1,0]])+(433,310)], (0,122,255))
        pose = matcher.locate(shifted)
        self.assertAlmostEqual(pose.x, 390, delta=2)
        self.assertAlmostEqual(pose.y, 286, delta=2)
        self.assertAlmostEqual(pose.yaw_deg, 90, delta=6)

    def test_stop_on_fish_without_spot_and_resume(self):
        ctx = MagicMock()
        ctx.config = load_config(root=ROOT)
        ctx.config.mode = FishingMode.ROUTE
        ctx.is_stopped.return_value = ctx.engine.is_paused = False
        ctx.skip_fish_until = 0.
        frame = Frame(np.zeros((600,960,3),np.uint8))
        ctx.grab_frame.return_value = frame
        r = route()
        with patch("petit_fish.navigation.river.imread_unicode", return_value=frame.image):
            ctx.river = RiverDriver(ctx, r)
        fish = FishShadowCandidate(PixelRect(430,220,26,18), .89, False, .001, "river_blue")
        hit = RecognitionResult(True, detail={"best":fish, "candidates":[fish]})
        with patch.object(ctx.river, "_peek", return_value=Pose2D(130,80,90)), \
                patch("petit_fish.navigation.river.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
            ctx.fish_detector.detect.return_value = hit
            self.assertTrue(RouteNavigateAction().run(ctx, hit, {}))
        ctx.input.key_up.assert_called_once_with("a")
        self.assertTrue(ctx.river.high_bank)
        self.assertFalse(SpotExhaustedRecognizer().analyze(ctx, frame, {}).hit)
        ctx.patrol_lock = None
        self.assertTrue(SpotExhaustedRecognizer().analyze(ctx, frame, {}).hit)
        self.assertEqual(ctx.river.path.index, 0)
        ctx.coastline_navigator.patrol_step_until_fish.assert_not_called()

    def test_first_pose_is_start_and_map_pan_is_not_walking(self):
        from petit_fish.navigation.river_map import StartMap
        base = np.full((640, 960, 3), (225, 235, 220), np.uint8)
        cv2.rectangle(base, (112,110), (220,220), (84,154,22), -1)
        cv2.rectangle(base, (160,140), (230,190), (220,230,226), -1)
        points = route().positions
        matcher = StartMap(base, points)
        for pan in (0, 32):
            frame = cv2.warpAffine(base, np.float32([[1,0,pan],[0,1,0]]), (960,640))
            cv2.fillPoly(frame, [np.int32([[85+pan,98],[109+pan,98],[97+pan,110]])], (38,166,250))
            matcher.register(frame)
            pose = matcher.locate(frame)
            self.assertAlmostEqual(pose.x, points[0].x, delta=3)
            self.assertAlmostEqual(pose.y, points[0].y, delta=3)

    def test_step_only_once(self):
        ctx = MagicMock()
        ctx.skip_fish_until = 0.
        ctx.config = load_config(root=ROOT)
        ctx.project_root = ROOT
        r = route()
        r.positions[0].action = "jump"
        with patch("petit_fish.navigation.river.imread_unicode", return_value=np.zeros((400, 400, 3), np.uint8)):
            driver = RiverDriver(ctx, r)
        with patch("petit_fish.navigation.river.time.perf_counter", side_effect=[1.,1.5,1.5,2.,2.5,2.5]):
            driver._walk("a", .25, False)
            driver._walk("a", .25, False)
        ctx.input.press_key.assert_called_once_with("space", hold_ms=75)

    def test_busy_stop_key_prevents_live_input(self):
        from petit_fish.fishing.runner import FishingSessionRunner
        runner = MagicMock(spec=FishingSessionRunner)
        runner._enable_hotkeys = True
        runner._hotkeys = None
        runner.config = load_config(root=ROOT, extra_overrides={"hotkeys": {"toggle_overlay": "F7"}})
        runner.context = SimpleNamespace(is_live=True)
        runner.capture = MagicMock()
        runner.prepare_hotkeys = lambda: FishingSessionRunner.prepare_hotkeys(runner)
        runner.is_running = False
        with patch("petit_fish.fishing.runner.GlobalHotkeyManager") as hotkeys:
            hotkeys.return_value.register.side_effect = [100,101,102]
            hotkeys.return_value.start.return_value = {100,102}
            with self.assertRaisesRegex(RuntimeError, "F10"):
                FishingSessionRunner.start(runner)
            self.assertEqual([c.args[0] for c in hotkeys.return_value.register.call_args_list],
                             ["F9", "F10", "F8"])
            hotkeys.return_value.stop.assert_called_once()
            runner.capture.close.assert_called_once()
            runner._run_worker.assert_not_called()

    def test_snow_step_shadow_is_not_a_river(self):
        from petit_fish.vision.fish_shadow import segment_river
        hsv = np.full((200, 300, 3), (102,134,189), np.uint8)
        cv2.ellipse(hsv, (185,96), (25,10), 15, 0, 360, (99,134,166), -1)
        cfg = load_config(root=ROOT).fish_shadow
        def count_water():
            mask, _ = segment_river(hsv, (300,200), PixelRect(0,0,300,200), cfg)
            return np.count_nonzero(mask)
        self.assertEqual(count_water(), 0)
        hsv[30:140,110:260] = (93,177,84)
        self.assertGreater(count_water(), 8000)

    def test_sideways_character_arrow_does_not_turn_camera_or_trigger_map_loop(self):
        ctx = MagicMock()
        ctx.config = load_config(root=ROOT)
        ctx.config.mode = FishingMode.ROUTE
        ctx.engine.is_paused = ctx.is_stopped.return_value = False
        ctx.wait_interruptible.return_value = True
        ctx.skip_fish_until = 0.
        r = route()
        r.positions[1].x = 570
        with patch("petit_fish.navigation.river.imread_unicode", return_value=np.zeros((600,800,3), np.uint8)):
            driver = RiverDriver(ctx, r)
        driver._peek = MagicMock(side_effect=[Pose2D(80,80,90), Pose2D(185,80,0)])
        def walk(key, seconds, scan, sprint):
            driver.walk_time = seconds
            return driver._walk.call_count == 3
        driver._walk = MagicMock(side_effect=walk)
        self.assertTrue(driver.seek())
        self.assertEqual(driver._peek.call_count, 2)
        self.assertFalse(any(c.args[3] for c in driver._walk.call_args_list))
        self.assertEqual(driver.camera, 90)
        self.assertTrue(all(c.args[0] == "a" for c in driver._walk.call_args_list))
        ctx.input.move_relative.assert_not_called()

    def test_height_is_local(self):
        ctx = SimpleNamespace(config=load_config(root=ROOT), river=SimpleNamespace(high_bank=False),
                              is_stopped=lambda:False, last_frame=Frame(np.zeros((600,960,3), np.uint8)))
        ctx.config.mode = FishingMode.ROUTE
        self.assertEqual(_scan_limit(ctx), .56)
        ctx.river.high_bank = True
        self.assertEqual(_scan_limit(ctx), .68)
        with patch("petit_fish.fishing.live.classify_hud", return_value=Hud.READY):
            self.assertEqual(prepare_cast_pose(ctx, (530,365)), (530,365))

    def test_first_sprint_measured_separately(self):
        ctx = MagicMock()
        with patch("petit_fish.navigation.river.imread_unicode", return_value=np.zeros((400,400,3),np.uint8)):
            d = RiverDriver(ctx, route())
        d._peek = MagicMock(side_effect=[Pose2D(80,80,90), Pose2D(185,80,0), Pose2D(341,80,0)])
        d._fix_position()
        for pace, run in [(100, False), (165, True)]:
            d.walked = 1.05
            d.measured = [(pace*d.walked, 0, run)]
            self.assertTrue(d._need_fix())
            d._fix_position()
        self.assertTrue(d.run_measured)
        self.assertLess(d.speed[True], 165)
        self.assertEqual(d.speed[False], 100)
        d.walked = 1.05
        d.measured = [(156, 0, True)]
        self.assertFalse(d._need_fix())

    def test_custom_outer_route_saved_and_opened_without_map(self):
        from tempfile import TemporaryDirectory
        from petit_fish.vision.roi import imwrite_unicode
        with TemporaryDirectory() as folder:
            ctx = MagicMock()
            ctx.config = load_config(root=ROOT)
            ctx.project_root = Path(folder)
            original = route()
            original.info.map_image = "assets/maps/river/custom.png"
            original.info.river.water_side = "outside"
            original.info.river.walk_px_s = 82
            original.positions[2].action = "jump"
            frame = Frame(np.zeros((360, 480, 3),np.uint8))
            self.assertTrue(imwrite_unicode(ctx.project_root/original.info.map_image,frame.image))
            saved = original.to_file(ctx.project_root/"assets/routes/自己的渔场.json")
            loaded = NavigationRoute.from_file(saved)
            self.assertEqual(loaded, original)
            driver = RiverDriver(ctx, loaded)
            ctx.last_frame = ctx.grab_frame.return_value = frame
            with patch("petit_fish.navigation.river.classify_hud",return_value=Hud.READY):
                driver._fix_position()
            self.assertEqual(driver.speed[False],82)
            self.assertEqual(driver.path.side,-1)
            self.assertEqual(driver.pose.source,"river_estimate")
            driver.walked = 30.
            self.assertFalse(driver._need_fix())
            ctx.input.press_key.assert_not_called()

    def test_blue_river_fish_with_no_brightness_contrast(self):
        from petit_fish.vision.fish_shadow import FishShadowDetector
        from petit_fish.vision.cast_aim import follow_shadow
        hsv = np.full((600,960,3), (92,178,89), np.uint8)
        cv2.ellipse(hsv,(330,226),(22,10),15,0,360,(109,201,89),-1)
        frame = Frame(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR))
        d = FishShadowDetector(load_config(root=ROOT).fish_shadow)
        hit = d.detect(frame, river=True)
        self.assertTrue(hit.hit)
        self.assertEqual(hit.detail["best"].label, "river_blue")
        self.assertAlmostEqual(follow_shadow(frame,(328,220),river=True)[0],330,delta=3)
        hsv[:] = (98,184,111)
        cv2.ellipse(hsv,(817,155),(24,10),6,0,360,(103,215,127),-1)
        frame = Frame(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR))
        self.assertTrue(d.detect(frame, river=True).hit)
        self.assertAlmostEqual(follow_shadow(frame,(812,155),river=True)[0],817,delta=3)
