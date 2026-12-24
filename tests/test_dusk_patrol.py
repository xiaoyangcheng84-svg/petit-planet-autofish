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
        # 通用版默认进入淡水渔场，这组用例专门复现黄昏的沿海巡钓。
        ctx.config = load_config(extra_overrides={"mode": "patrol"})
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
        self.assertEqual(commands[-1], ("RECOVER_SEA",0,False,None))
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

    def test_face_sea_oscillation_damps_step_size(self):
        # 复现高灵敏度/弯岸左右来回过冲：反向转镜时步幅自动衰减，不再 ±82px 震荡耗尽 13 步
        left_edge = CoastlineObservation(True, .22, (.28, .40), .44, -18.)
        right_edge = CoastlineObservation(True, .22, (.78, .40), .44, 18.)
        # 首次小步试转（38），第二次同向较大步（82），随后反向应自动阻尼缩小
        dx1 = self.nav.coast_controls(right_edge, 1.0)[1]
        dx2 = self.nav.coast_controls(right_edge, 1.25)[1]
        dx3 = self.nav.coast_controls(left_edge, 1.50)[1]
        dx4 = self.nav.coast_controls(right_edge, 1.75)[1]
        self.assertGreater(dx1, 0)
        self.assertGreater(dx2, abs(dx1))
        self.assertLess(dx3, 0)
        self.assertLess(abs(dx3), abs(dx2))
        self.assertGreater(dx4, 0)
        self.assertLess(abs(dx4), abs(dx3))

    def test_auto_recover_sea_repositions_visible_corner_without_manual_wait(self):
        # 复现实机 19:20:39 折返后急弯 FACE_SEA 达 13 步：自动移位 + 阻尼对海，不卡死等人工
        corner = CoastlineObservation(True, .18, (.26, .42), .51, -24.5)
        centered = CoastlineObservation(True, .44, (.53, .32), .44, 3.0)
        self.nav._idle_turns = self.nav._MAX_IDLE_TURNS
        self.ctx.wait_interruptible.return_value = True
        self.ctx.grab_frame.return_value = Frame(np.full((300, 480, 3), 80, np.uint8))
        self.ctx.fish_detector = MagicMock()
        self.ctx.fish_detector.extract_coastline.return_value = centered
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            ok = self.nav._auto_recover_sea(corner, self.ctx.grab_frame.return_value)
        self.assertTrue(ok)
        self.assertEqual(self.nav._idle_turns, 0)
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("d", downs)
        self.assertIn("s", downs)
        # 恢复后立即可以正常沿岸巡逻
        status, _, side, _ = self.nav.coast_controls(centered, 10.0)
        self.assertEqual(status, "COAST_RUN")
        self.assertTrue(side)

    def test_auto_recover_sea_when_lost_sweeps_opposite_and_locks_ocean(self):
        # 复现实机 18:30:18 脱困退步后丢海(海面=4%)：单向寻海失败后自动向反方向 360° 巡扫找回海面
        lost = CoastlineObservation(False, .04, (.5, .5), .5, 0.)
        found = CoastlineObservation(True, .38, (.54, .32), .43, 2.0)
        self.nav._last_sea_side = 1
        self.nav._seek_steps = self.nav._MAX_SEARCH_STEPS
        self.ctx.wait_interruptible.return_value = True
        rng = np.random.default_rng(42)
        frames = [Frame(rng.integers(0, 255, (300, 480, 3), dtype=np.uint8)) for _ in range(10)]
        self.ctx.grab_frame.side_effect = frames
        # 前 2 步无水，第 3 步发现海面 + 复核确认 + 对海居中
        self.ctx.fish_detector = MagicMock()
        self.ctx.fish_detector.extract_coastline.side_effect = [lost, lost, found, found, found]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            ok = self.nav._auto_recover_sea(lost, frames[0])
        self.assertTrue(ok)
        self.assertEqual(self.nav._idle_turns, 0)
        self.assertEqual(self.nav._seek_steps, 0)
        turns = [e[2]["dx"] for e in self.ctx.input.events if e[1] == "move_relative"]
        self.assertTrue(turns and turns[0] < 0, "首轮 360° 巡扫应优先向先前失败的反方向转动")

    def test_auto_recover_sea_after_backup_steps_forward_when_occluded_360(self):
        # 退步进树丛后 360° 全向无海：自动向前走出遮挡，不死等手动操作
        lost = CoastlineObservation(False, .0, (.5, .5), .5, 0.)
        self.nav._last_backed_at = 100.0
        self.ctx.wait_interruptible.return_value = True
        rng = np.random.default_rng(77)
        base = rng.integers(0, 255, (300, 480, 3), dtype=np.uint8)
        other = 255 - base
        # 模拟转满一圈回到初始画面 (step 10 回到 base)
        seq = [Frame(other)] * 10 + [Frame(base)] * 12
        self.ctx.grab_frame.side_effect = seq
        self.ctx.fish_detector = MagicMock()
        self.ctx.fish_detector.extract_coastline.return_value = lost
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
             patch("petit_fish.navigation.coastline.time.perf_counter", return_value=105.0):
            ok = self.nav._auto_recover_sea(lost, Frame(base))
        self.assertTrue(ok)
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("w", downs, "刚刚后退导致遮挡时，全向寻海未见海应自动前移脱出遮挡")

    def test_unfitted_coastline_fallback_never_triggers_step_land_and_caps_consecutive_backups(self):
        # 1) 全水面 ROI 未拟合出真实岸线（y=0.68 兜底值）必须标记 coast_fitted=False，并走侧移而非 STEP_LAND 按 S
        from petit_fish.core.types import PixelRect
        from petit_fish.vision.fish_shadow import FishShadowDetector

        full_water = np.full((372, 880), 255, np.uint8)
        raw_obs = FishShadowDetector._coast_geometry(
            full_water, PixelRect(40, 36, 880, 372), Frame(np.zeros((600, 960, 3), np.uint8))
        )
        self.assertTrue(raw_obs.has_water)
        self.assertFalse(raw_obs.coast_fitted)
        self.assertAlmostEqual(raw_obs.coast_y_center_norm, 0.68, places=2)
        status, _, side, key = self.nav.coast_controls(raw_obs, 1.0)
        self.assertEqual(status, "COAST_SLIDE")
        self.assertTrue(side)
        self.assertIsNone(key)

        # 2) 真实拟合岸线贴脚时最多连续后退 2 次，第 3 次强制改为侧移脱出，避免原地反复按 S 退入内陆
        close_real = CoastlineObservation(True, .68, (.53, .36), .63, 2.5, coast_fitted=True)
        r1 = self.nav.coast_controls(close_real, 2.0)
        r2 = self.nav.coast_controls(close_real, 3.0)
        r3 = self.nav.coast_controls(close_real, 4.0)
        self.assertEqual((r1[0], r1[3]), ("STEP_LAND", "s"))
        self.assertEqual((r2[0], r2[3]), ("STEP_LAND", "s"))
        self.assertEqual((r3[0], r3[2], r3[3]), ("COAST_SLIDE", True, None))
        for now in (7., 12., 17.):
            self.assertEqual(self.nav.coast_controls(close_real, now)[0], "COAST_SLIDE")

    def test_360_sweep_requires_real_coastline_and_recover_avoids_direction_ping_pong(self):
        # 1) 360° 巡扫遇到未拟合岸线的纯水面兜底值 (coast_fitted=False, y=0.68, slope=0) 不可误判成功，须继续扫到真实岸线
        lost = CoastlineObservation(False, .0, (.5, .5), .5, 0., coast_fitted=False)
        unfitted = CoastlineObservation(True, .72, (.53, .37), .68, 0., coast_fitted=False)
        real_coast = CoastlineObservation(True, .40, (.53, .31), .43, 4.2, coast_fitted=True)
        self.nav._last_sea_side = 1
        self.ctx.wait_interruptible.return_value = True
        rng = np.random.default_rng(101)
        frames = [Frame(rng.integers(0, 255, (300, 480, 3), dtype=np.uint8)) for _ in range(12)]
        self.ctx.grab_frame.side_effect = frames
        self.ctx.fish_detector = MagicMock()
        self.ctx.fish_detector.extract_coastline.side_effect = [unfitted, unfitted, real_coast, real_coast, real_coast]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            ok = self.nav._auto_recover_sea(lost, frames[0])
        self.assertTrue(ok)
        turns = [e[2]["dx"] for e in self.ctx.input.events if e[1] == "move_relative"]
        self.assertGreaterEqual(len(turns), 3, "遇到纯水面兜底值不应提前停止，须继续扫到第 3 步真实岸线")

        # 2) 多轮移位对海恢复时在第 2 轮切一次方向后，第 3/4 轮必须保持同向持续脱出，绝不每轮左右来回拉锯
        self.nav._recover_rounds = 0
        self.nav.direction = "clockwise"
        corner = CoastlineObservation(True, .20, (.22, .40), .42, -26.0, coast_fitted=True)
        self.ctx.grab_frame.side_effect = None
        self.ctx.grab_frame.return_value = Frame(np.full((300, 480, 3), 80, np.uint8))
        self.ctx.fish_detector.extract_coastline.side_effect = None
        self.ctx.fish_detector.extract_coastline.return_value = corner
        dirs = []
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            for _ in range(4):
                self.nav._auto_recover_sea(corner, self.ctx.grab_frame.return_value)
                dirs.append(self.nav.direction)
        self.assertEqual(dirs, ["clockwise", "ccw", "ccw", "ccw"])

    def test_daytime_sunlit_rippled_ocean_with_blue_sky_detects_ocean_not_sky(self):
        # 复现实机晴天平视海面（上方蓝天 + 中部反差波浪青蓝海面 + 下方橙色沙滩）：拒绝蓝天误判、准确检出大片晴天海面
        from petit_fish.vision.fish_shadow import FishShadowDetector

        im = np.zeros((600, 960, 3), np.uint8)
        im[:185] = (242, 235, 190)  # 晴天顶部蓝天 (V≈242, S≈55)
        im[185:415] = (162, 152, 72)  # 晴天青蓝海面 (H≈93, S≈142, V≈162)
        for y in range(192, 412, 9):
            cv2.line(im, (0, y), (959, y), (195, 186, 108), 2)  # 日照波纹 (std ≈ 10~13)
        im[415:] = (74, 102, 168)  # 橙色沙滩
        det = FishShadowDetector(self.ctx.config.fish_shadow)
        obs = det.extract_coastline(Frame(im))
        self.assertTrue(obs.has_water)
        self.assertGreaterEqual(obs.water_ratio, 0.30, "晴天平视波浪海面必须完整检出")
        self.assertGreaterEqual(obs.coast_y_center_norm, 0.55, "岸线应在真实海滩交界处而非顶部蓝天 (0.15)")

    def test_inland_escape_runs_outward_across_rounds_and_stops_immediately_on_sea(self):
        # 深入岸上多轮 360° 均未见海时，必须持续换向朝前奔跑（绝不原地左右切 a/d 抵消），且一见海面立即停步对海
        lost = CoastlineObservation(False, .0, (.5, .5), .5, 0., coast_fitted=False)
        found = CoastlineObservation(True, .38, (.53, .35), .45, 2.0, coast_fitted=True)
        self.ctx.wait_interruptible.return_value = True
        rng = np.random.default_rng(202)
        base = rng.integers(0, 255, (300, 480, 3), dtype=np.uint8)
        other = 255 - base
        self.ctx.fish_detector = MagicMock()
        # 第 1 轮（无近期后退）未见海 -> 第 2 轮偏转后向前奔跑，第 2 帧即发现海面并立即刹车
        self.nav._inland_runs = 1
        self.ctx.grab_frame.side_effect = [Frame(other)] * 10 + [Frame(base)] + [Frame(other), Frame(base), Frame(base)]
        self.ctx.fish_detector.extract_coastline.side_effect = [lost] * 11 + [lost, found, found]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY):
            ok = self.nav._auto_recover_sea(lost, Frame(base))
        self.assertTrue(ok)
        downs = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertIn("w", downs, "多轮内陆返海应持续朝前奔跑脱出内陆")
        self.assertEqual(self.nav._inland_runs, 0, "重见海面后应清零内陆逃脱轮次")


if __name__ == "__main__":
    unittest.main()
