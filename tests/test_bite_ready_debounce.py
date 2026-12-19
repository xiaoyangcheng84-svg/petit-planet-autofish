"""实机咬钩防抖、右下角高亮圆盘检测及平斜率岸线兜底回归测试。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import FishingMode, FishingStats, FishShadowCandidate, Frame, PixelRect, RecognitionResult
from petit_fish.fishing.actions import AimAndCastAction, BiteFusionRecognizer, HookAndTensionReelAction
from petit_fish.fishing.live import cast as live_cast
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fish_shadow import CoastlineObservation
from petit_fish.vision.fishing_hud import Hud, cast_bite_button
from petit_fish.vision.roi import imread_unicode


def _water(bgr: tuple[int, int, int] = (140, 98, 4)) -> np.ndarray:
    return np.full((800, 1280, 3), bgr, np.uint8)


def _cast_frame(bg_bgr: tuple[int, int, int] = (72, 74, 22), lit: bool = False, scale: float = 1.0) -> Frame:
    img = _water(bg_bgr)
    rod = imread_unicode(ROOT / "assets/templates/hud_rod.png")
    if scale != 1.0:
        rod = cv2.resize(rod, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    rh, rw = rod.shape[:2]
    cx = img.shape[1] - round(57 * scale)
    cy = img.shape[0] - round(53 * scale)
    if lit:
        # 模拟咬钩瞬间右下角圆盘亮起的 360° 黄绿色发光外圈
        cv2.circle(img, (cx, cy), round(33 * scale), (95, 195, 165), max(4, round(6 * scale)))
    y0, x0 = cy - rh // 2, cx - rw // 2
    patch = img[y0:y0 + rh, x0:x0 + rw]
    mask = cv2.inRange(rod, (130, 166, 178), (255, 255, 255)) > 0
    patch[mask] = rod[mask]
    return Frame(img)


class TestBiteReadyDebounce(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.ctx = MagicMock()
        self.ctx.config = self.cfg
        self.ctx.is_live = True
        self.ctx.is_stopped.return_value = False
        self.ctx.stats = FishingStats()
        self.ctx.input = MockInputController()
        self.ctx.bite_detector.detect_hook.return_value = RecognitionResult(False, algorithm="HookBubble")

    def test_ready_debounce_ignores_brief_flicker_and_logs_confirmed_exit(self):
        recog = BiteFusionRecognizer()
        frame = Frame(_water(), timestamp=1.0)
        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.actions.cast_bite_button", return_value=(False, 0.0)):
            self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.00), {}).hit)
            self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.15), {}).hit)
            self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.35), {}).hit)
            # 超过 0.40s 且连续 >= 3 帧后确认回到持竿待机界面
            res = recog.analyze(self.ctx, Frame(_water(), 1.42), {})
            self.assertTrue(res.hit)
            self.assertEqual(res.algorithm, Hud.READY.name)
            # 确认返回后内部计数已重置，下一次单帧 READY 不会立刻触发
            self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.50), {}).hit)

        with self.assertLogs("petit_fish.actions", level="INFO") as logs:
            ok = HookAndTensionReelAction().run(self.ctx, res, {})
        self.assertTrue(ok)
        self.assertEqual(self.ctx.last_reel_outcome, "unconfirmed")
        self.assertEqual(self.ctx.stats.missed_bites, 1)
        self.assertTrue(any("持竿待机界面" in line for line in logs.output))
        del frame

    def test_ready_streak_resets_on_cast_and_immediate_on_reel_or_hook(self):
        recog = BiteFusionRecognizer()
        with patch("petit_fish.fishing.actions.cast_bite_button", return_value=(False, 0.0)):
            with patch("petit_fish.fishing.actions.classify_hud", side_effect=[Hud.READY, Hud.READY, Hud.CAST, Hud.READY, Hud.READY, Hud.REEL]):
                self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.0), {}).hit)
                self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.3), {}).hit)
                self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.5), {}).hit)
                self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 1.6), {}).hit)
                self.assertFalse(recog.analyze(self.ctx, Frame(_water(), 2.1), {}).hit)
                reel_res = recog.analyze(self.ctx, Frame(_water(), 2.2), {})
                self.assertTrue(reel_res.hit)
                self.assertEqual(reel_res.algorithm, Hud.REEL.name)

            self.ctx.bite_detector.detect_hook.return_value = RecognitionResult(True, score=0.88, algorithm="HookBubble")
            with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.READY):
                hook_res = recog.analyze(self.ctx, Frame(_water(), 3.0), {})
                self.assertTrue(hook_res.hit)
                self.assertEqual(hook_res.algorithm, "HookBubble")

    def test_cast_bite_button_detects_lime_ring_and_rejects_plain_backgrounds(self):
        for bg in ((72, 74, 22), (82, 118, 86), (60, 95, 145)):
            for scale in (0.8, 1.0, 1.2):
                hit_off, _ = cast_bite_button(_cast_frame(bg, lit=False, scale=scale))
                self.assertFalse(hit_off, msg=f"false positive bg={bg} scale={scale}")
                hit_on, score_on = cast_bite_button(_cast_frame(bg, lit=True, scale=scale))
                self.assertTrue(hit_on, msg=f"missed lit ring bg={bg} scale={scale}")
                self.assertGreaterEqual(score_on, 0.75)

        recog = BiteFusionRecognizer()
        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.CAST):
            res = recog.analyze(self.ctx, _cast_frame((72, 74, 22), lit=True), {})
        self.assertTrue(res.hit)
        self.assertEqual(res.algorithm, "BiteButton")

    def test_flat_fallback_shore_never_steps_back(self):
        nav = CoastlineVisualNavigator(self.ctx)
        flat_obs = CoastlineObservation(True, 0.78, (0.53, 0.45), 0.68, 0.0, coast_fitted=True)
        status, _, strafe, adjust = nav.coast_controls(flat_obs, 5.0)
        self.assertEqual((status, strafe, adjust), ("COAST_SLIDE", True, None))

        self.ctx.wait_interruptible.return_value = True
        self.ctx.fish_detector.extract_coastline.return_value = flat_obs
        with patch.object(nav, "_hold_keys", return_value=True) as hold, \
                patch.object(nav, "_center_sea_damped", return_value=True):
            self.assertTrue(nav._auto_recover_sea(flat_obs, Frame(_water())))
        self.assertNotIn("s", hold.call_args.args[0])

    def test_aim_abort_sets_patrol_cooldown_and_resets_slope(self):
        self.ctx.config.mode = FishingMode.PATROL
        self.ctx.target_fish = FishShadowCandidate(PixelRect(250, 150, 40, 20), 0.9, False, 0.002, "fish_shadow")
        self.ctx.skip_fish_until = 0.0
        nav = CoastlineVisualNavigator(self.ctx)
        nav._slope = 18.5
        self.ctx.coastline_navigator = nav
        with patch("petit_fish.fishing.actions.live.align", return_value=None):
            ok = AimAndCastAction().run(self.ctx, RecognitionResult(True, box=self.ctx.target_fish.box), {})
        self.assertFalse(ok)
        self.assertGreater(self.ctx.skip_fish_until, 0.0)
        self.assertEqual(nav._slope, 0.0)
        self.assertGreater(nav._last_turn, 0.0)

        # FIXED 模式不施加巡逻跳过冷却
        self.ctx.config.mode = FishingMode.FIXED
        self.ctx.skip_fish_until = 0.0
        self.ctx.target_fish = FishShadowCandidate(PixelRect(250, 150, 40, 20), 0.9, False, 0.002, "fish_shadow")
        with patch("petit_fish.fishing.actions.live.align", return_value=None):
            self.assertFalse(AimAndCastAction().run(self.ctx, RecognitionResult(True, box=self.ctx.target_fish.box), {}))
        self.assertEqual(self.ctx.skip_fish_until, 0.0)

    def test_patrol_defers_far_edge_fish_until_closer_to_center(self):
        self.ctx.wait_interruptible.return_value = True
        self.ctx.skip_fish_until = 0.0
        far_edge = FishShadowCandidate(PixelRect(240, 140, 40, 20), 0.9, False, 0.002, "fish_shadow")
        closer = FishShadowCandidate(PixelRect(580, 220, 40, 20), 0.9, False, 0.002, "fish_shadow")
        nav = CoastlineVisualNavigator(self.ctx)
        self.ctx.grab_frame.return_value = Frame(_water())
        self.ctx.fish_detector.extract_coastline.return_value = CoastlineObservation(True, 0.45, (0.53, 0.30), 0.44, 0.0)
        self.ctx.fish_detector.detect.side_effect = [
            RecognitionResult(True, 0.9, far_edge.box, "fish_shadow", {"best": far_edge}),
            RecognitionResult(True, 0.9, far_edge.box, "fish_shadow", {"best": far_edge}),
            RecognitionResult(True, 0.9, closer.box, "fish_shadow", {"best": closer}),
            RecognitionResult(True, 0.9, closer.box, "fish_shadow", {"best": closer}),
        ]
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.navigation.coastline.low_stamina_hud", return_value=False), \
                patch("petit_fish.navigation.coastline.inspect_pier", return_value=MagicMock(visible=False, dock=False, on_deck=False, rail_exit=None)):
            self.assertTrue(nav.patrol_step_until_fish(max_duration_sec=3.0, min_walk_sec=0.0))
        self.assertEqual(self.ctx.target_fish, closer)
        self.assertEqual(nav._slope, 0.0)

    def test_cast_rejects_stale_vanished_fish_and_leads_moving_fish(self):
        self.assertEqual(self.cfg.bite.max_wait_sec, 10.5)
        self.ctx.config.cast.use_power_bar = False
        self.ctx.config.cast.min_hold_ms = 240
        self.ctx.config.cast.max_hold_ms = 520
        self.ctx.config.cast.cast_settle_ms = 0
        self.ctx.cast_failures = 0
        self.ctx.skip_fish_until = 0.0
        target = (640, 260)
        self.ctx.target_fish = FishShadowCandidate(PixelRect(620, 240, 40, 40), 0.9, False, 0.002, "fish_shadow")
        rod = imread_unicode(ROOT / "assets/templates/hud_rod.png")
        init_img = _water()
        init_img[723:773, 1128:1181] = rod
        self.ctx.last_frame = Frame(init_img)
        cast_img = _water()
        cast_img[723:773, 1196:1249] = rod
        cast_f = Frame(cast_img)

        clock = [0.0]
        def wait(dt):
            clock[0] += max(dt, 0.05)
            return True
        self.ctx.wait_interruptible.side_effect = wait
        self.ctx.grab_frame.return_value = cast_f

        # 鱼刚游走消失时，禁止拿旧坐标 + 实线圈盲抛确认成功
        with patch("petit_fish.fishing.live.cast_marker", return_value=(640, 252)), \
                patch("petit_fish.fishing.live.solid_ring", return_value=True), \
                patch("petit_fish.fishing.live.follow_shadow", side_effect=[target, target, None, None, None, None, None, None, None, None]), \
                patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: clock[0]
            self.assertFalse(live_cast(self.ctx, target))
        self.assertEqual(self.ctx.stats.casts, 0)

        # 向右持续游动的鱼应触发提前量，瞄准点位于当前鱼影右侧
        clock[0] = 0.0
        self.ctx.input = MockInputController()
        self.ctx.target_fish = FishShadowCandidate(PixelRect(620, 240, 40, 40), 0.9, False, 0.002, "fish_shadow")
        seq = [(640, 260), (648, 260), (656, 260), (664, 260), (672, 260)]
        with patch("petit_fish.fishing.live.cast_marker", return_value=(664, 252)), \
                patch("petit_fish.fishing.live.solid_ring", return_value=False), \
                patch("petit_fish.fishing.live.follow_shadow", side_effect=seq + [None] * 10), \
                patch("petit_fish.fishing.live.time") as tm:
            tm.perf_counter.side_effect = lambda: clock[0]
            self.assertFalse(live_cast(self.ctx, target))
        moves = [e[2]["dx"] for e in self.ctx.input.events if e[1] == "move_relative"]
        # 当鱼影在 x=664 与浮漂 x=664 重合时，因存在向右提前量，仍应发出向右拖动 dx>0
        self.assertGreaterEqual(len(moves), 3, msg=f"expected >=3 drag steps, got {moves}")
        self.assertGreater(moves[-2], 0, msg=f"expected positive lead drag at fish==marker (664), got {moves}")

    def test_pier_sparse_or_steep_water_never_backs_up_or_resets_inland_rounds(self):
        nav = CoastlineVisualNavigator(self.ctx)
        # 1) 码头低海面占比 (11%) 或陡斜岸 (-35°) 禁止 STEP_LAND 后退，改横移
        for obs in (
            CoastlineObservation(True, 0.11, (0.53, 0.45), 0.67, -6.0),
            CoastlineObservation(True, 0.48, (0.53, 0.45), 0.68, -35.3),
        ):
            status, _, strafe, adjust = nav.coast_controls(obs, 5.0)
            self.assertEqual((status, strafe, adjust), ("COAST_SLIDE", True, None))

        # 2) _unstuck_hop 在海面仅 14% 时禁止带 s 后退
        nav._unstuck_level = 1
        low_sea = CoastlineObservation(True, 0.14, (0.53, 0.40), 0.50, -5.0, coast_y_right=0.52)
        self.ctx.wait_interruptible.return_value = True
        self.ctx.fish_detector.extract_coastline.return_value = low_sea
        with patch("petit_fish.navigation.coastline.classify_hud", return_value=Hud.READY), \
                patch.object(nav, "_hold_keys", return_value=True) as hold:
            self.assertTrue(nav._unstuck_hop(low_sea, Frame(_water())))
        self.assertNotIn("s", hold.call_args_list[0].args[0])

        # 3) 单帧假海面 (42%) 不能把 _inland_runs / _recover_rounds 清零
        nav._recover_rounds = 2
        nav._inland_runs = 2
        flash_sea = CoastlineObservation(True, 0.42, (0.53, 0.35), 0.50, 3.7)
        nav.coast_controls(flash_sea, 10.0)
        self.assertEqual(nav._recover_rounds, 2)
        self.assertEqual(nav._inland_runs, 2)


if __name__ == "__main__":
    unittest.main()
