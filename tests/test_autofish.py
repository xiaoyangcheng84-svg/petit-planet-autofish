"""Petit Planet AutoFish 完整单元测试与端到端物理仿真闭环测试。"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from petit_fish.core.config import AppConfig, load_config, save_profile_overlay
from petit_fish.core.types import (
    FishTargetFilter,
    Frame,
    NormalizedROI,
    PixelRect,
    ReelCommand,
    TensionSample,
    TensionZone,
)
from petit_fish.fishing.runner import create_simulator_runner
from petit_fish.fishing.tension_controller import TensionReelController
from petit_fish.navigation.localizer import MapMatchLocalizer, wrap_angle_deg
from petit_fish.navigation.schema import NavigationRoute
from petit_fish.pipeline.schema import PipelineSpec
from petit_fish.platform.hotkeys import parse_hotkey
from petit_fish.platform.input_ctrl import INPUT, MockInputController
from petit_fish.platform.window import WindowManager
from petit_fish.simulator.mock_game import MockPetitPlanetEnv
from petit_fish.vision.bite_detector import BiteFusionDetector
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.tension_meter import RedLineTensionMeter


class TestPlatformAndConfig(unittest.TestCase):
    def test_win32_sendinput_struct_size(self) -> None:
        if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
            # Windows x64 下 INPUT 结构体必须严格为 40 字节，否则 SendInput 返回 0
            self.assertEqual(ctypes.sizeof(INPUT), 40)

    def test_hotkey_parser(self) -> None:
        mods, vk = parse_hotkey("Ctrl+Shift+F10")
        self.assertGreater(mods, 0)
        self.assertEqual(vk, 0x79)  # VK_F10

    def test_profile_overlay_merge_and_save(self) -> None:
        cfg_default = load_config(profile_override="default_1080p", root=PROJECT_ROOT)
        cfg_night = load_config(profile_override="night_hdr", root=PROJECT_ROOT)
        self.assertLess(cfg_night.fish_shadow.dark_v_max, cfg_default.fish_shadow.dark_v_max)
        self.assertLess(cfg_night.tension.danger_enter, cfg_default.tension.danger_enter)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            p = save_profile_overlay("unit_tmp", {"tension": {"danger_enter": 0.52}}, root=tmp_root)
            self.assertTrue(p.exists())
            reloaded = load_config(profile_override="unit_tmp", root=tmp_root)
            self.assertAlmostEqual(reloaded.tension.danger_enter, 0.52)

    def test_normalized_roi_roundtrip(self) -> None:
        roi = NormalizedROI(0.25, 0.5, 0.4, 0.2)
        px = roi.to_pixels(1920, 1080)
        self.assertEqual(px, PixelRect(480, 540, 768, 216))
        back = NormalizedROI.from_pixels(px, 1920, 1080)
        self.assertAlmostEqual(back.x, 0.25, places=3)
        self.assertAlmostEqual(back.w, 0.4, places=3)

    def test_pipeline_json_specs_valid(self) -> None:
        for fname in ("fishing_fixed.json", "fishing_patrol.json", "fishing_route.json", "auto_navigate.json"):
            spec = PipelineSpec.from_file(PROJECT_ROOT / "assets/pipelines" / fname)
            self.assertIn(spec.entry, spec.nodes)
            self.assertGreaterEqual(len(spec.nodes), 1)

    def test_navigation_routes_json_valid(self) -> None:
        for fname in (
            "yuanhangxing_coast_loop.json",
            "coastal_dock_loop.json",
            "starry_canal_bridge.json",
            "beacon_homestead_to_pier.json",
        ):
            route = NavigationRoute.from_file(PROJECT_ROOT / "assets/routes" / fname)
            self.assertGreaterEqual(len(route.positions), 1)

    def test_mock_input_release_all(self) -> None:
        ctrl = MockInputController()
        ctrl.mouse_down("left")
        ctrl.key_down("d")
        self.assertTrue(ctrl.is_button_down("left"))
        ctrl.release_all()
        self.assertFalse(ctrl.is_button_down("left"))
        event_names = [e[1] for e in ctrl.events]
        self.assertIn("mouse_up", event_names)
        self.assertIn("key_up", event_names)

    def test_window_matcher_rejects_ide_and_accepts_game(self) -> None:
        wm = WindowManager(AppConfig().window)
        self.assertEqual(wm._score_window("星布谷地自动钓鱼 - Antigravity", "Antigravity.exe", "Chrome_WidgetWin_1"), 0)
        self.assertEqual(wm._score_window("星布谷地 攻略 - Chrome", "chrome.exe", "Chrome_WidgetWin_1"), 0)
        self.assertGreaterEqual(wm._score_window("星布谷地", "PetitPlanet.exe", "UnityWndClass"), 100)
        self.assertGreaterEqual(wm._score_window("Petit Planet", "SomeLauncher.exe", "UnityWndClass"), 60)


class TestVisionAndControl(unittest.TestCase):
    def test_fish_shadow_and_gold_priority(self) -> None:
        cfg = AppConfig()
        sim = MockPetitPlanetEnv(width=1280, height=720, seed=101, fast_mode=True)
        frame = Frame(image=sim.render_frame())

        cfg.fish_shadow.filter_mode = FishTargetFilter.GOLD_FIRST
        det = FishShadowDetector(cfg.fish_shadow, project_root=PROJECT_ROOT)
        res = det.detect(frame)
        self.assertTrue(res.hit)
        self.assertTrue(res.detail["is_gold"], "gold_first 应优先锁定金边鱼影")

        cfg.fish_shadow.filter_mode = FishTargetFilter.GOLD_ONLY
        det_gold = FishShadowDetector(cfg.fish_shadow, project_root=PROJECT_ROOT)
        res_gold = det_gold.detect(frame)
        self.assertTrue(res_gold.hit)
        self.assertTrue(res_gold.detail["is_gold"])

    def test_bite_fusion_detector_calm_vs_bite(self) -> None:
        cfg = AppConfig()
        detector = BiteFusionDetector(cfg.bite, project_root=PROJECT_ROOT)
        anchor = (640, 360)
        detector.reset(anchor_center=anchor)

        # 构造平静水面 + 红白浮漂帧（连续 6 帧不应误触发）
        calm = np.full((720, 1280, 3), (165, 148, 72), dtype=np.uint8)
        cv2.circle(calm, (640, 356), 8, (40, 45, 240), -1)
        cv2.circle(calm, (640, 364), 7, (240, 245, 250), -1)
        for idx in range(6):
            sample, _ = detector.update(Frame(image=calm.copy(), timestamp=idx * 0.03))
            self.assertFalse(sample.triggered)

        # 构造咬钩帧：浮漂下沉 18px + 亮白水花 + 顶部金色提示
        bite = np.full((720, 1280, 3), (165, 148, 72), dtype=np.uint8)
        cv2.circle(bite, (640, 374), 8, (40, 45, 240), -1)
        cv2.circle(bite, (640, 374), 30, (250, 252, 255), 6)
        cv2.circle(bite, (640, 215), 24, (20, 205, 255), -1)

        triggered = False
        for idx in range(3):
            sample, _ = detector.update(Frame(image=bite.copy(), timestamp=0.2 + idx * 0.03))
            if sample.triggered:
                triggered = True
                break
        self.assertTrue(triggered, "咬钩融合检测器应在连续咬钩帧内可靠触发")

    def test_tension_meter_and_hysteresis_controller(self) -> None:
        cfg = AppConfig()
        meter = RedLineTensionMeter(cfg.tension)
        ctrl = TensionReelController(cfg.tension)

        # 无红线 -> SAFE -> HOLD
        safe_img = np.full((720, 1280, 3), (120, 110, 60), dtype=np.uint8)
        s1, _ = meter.sample(Frame(image=safe_img, timestamp=1.0))
        self.assertEqual(s1.zone, TensionZone.SAFE)
        d1 = ctrl.step(s1, now=1.0)
        self.assertEqual(d1.command, ReelCommand.HOLD)

        # 大面积鲜红告警线 -> DANGER -> 立即 RELEASE
        danger_img = safe_img.copy()
        cv2.rectangle(danger_img, (440, 480), (830, 520), (25, 30, 245), -1)
        s2, _ = meter.sample(Frame(image=danger_img, timestamp=1.04))
        s2, _ = meter.sample(Frame(image=danger_img, timestamp=1.08))
        self.assertEqual(s2.zone, TensionZone.DANGER)
        d2 = ctrl.step(s2, now=1.08)
        self.assertEqual(d2.command, ReelCommand.RELEASE)

        # 验证 WARNING 区域抖竿 PWM 会交替输出 HOLD 与 RELEASE
        ctrl.reset()
        warn_sample = TensionSample(
            raw_ratio=0.45,
            filtered_tension=0.45,
            predicted_tension=0.48,
            slope=0.1,
            zone=TensionZone.WARNING,
            red_pixels=400,
        )
        cmds = {ctrl.step(warn_sample, now=2.0 + i * 0.04).command for i in range(10)}
        self.assertEqual(cmds, {ReelCommand.HOLD, ReelCommand.RELEASE})


class TestClosedLoopSimulation(unittest.TestCase):
    def test_fixed_mode_end_to_end_three_catches_zero_line_breaks(self) -> None:
        """完整闭环验收：寻鱼影 -> 力度条绿区抛竿 -> 咬钩提竿 -> 红线泄力 -> 跳过结算，连续钓起 3 条且 0 断线。"""
        cfg = load_config(
            profile_override="default_1080p",
            extra_overrides={
                "mode": "fixed",
                "pipeline_path": "assets/pipelines/fishing_fixed.json",
                "max_catches": 3,
                "fish_shadow": {"filter_mode": "gold_first"},
                "cast": {"cast_settle_ms": 180},
                "settle": {"post_catch_delay_ms": 120},
                "debug": {"save_error_frames": False, "draw_overlay": False},
            },
            root=PROJECT_ROOT,
        )
        sim = MockPetitPlanetEnv(width=1280, height=720, seed=77, fast_mode=True)
        runner = create_simulator_runner(cfg, sim, project_root=PROJECT_ROOT, enable_hotkeys=False)
        runner.start(blocking=True)

        stats = runner.context.stats
        self.assertEqual(stats.catches, 3)
        self.assertEqual(sim.sim_catches, 3)
        self.assertEqual(sim.sim_line_breaks, 0, "红线泄力控制器应保证仿真拉扯 0 断线")
        self.assertGreaterEqual(sim.sim_gold_catches, 2, "gold_first 策略应优先捕获金边稀有鱼")
        self.assertGreaterEqual(sim.sim_green_casts, 2, "动态力度条抛竿应命中绿色区间")

    def test_patrol_mode_moves_when_no_gold_fish_and_recovers(self) -> None:
        """验证巡逻管线：当水面没有金边鱼且策略为 gold_only 时，自动巡逻移动刷新鱼群并最终成功捕获。"""
        cfg = load_config(
            profile_override="canal_bridge",
            extra_overrides={
                "max_catches": 1,
                "fish_shadow": {"filter_mode": "gold_only"},
                "cast": {"cast_settle_ms": 160},
                "patrol": {"step_duration_ms": 120},
                "settle": {"post_catch_delay_ms": 100},
                "debug": {"save_error_frames": False, "draw_overlay": False},
            },
            root=PROJECT_ROOT,
        )
        sim = MockPetitPlanetEnv(width=1280, height=720, seed=88, fast_mode=True)
        # 故意把初始鱼群都设为非金边，迫使巡逻管线触发 PatrolStepAction 移动转镜刷新
        for f in sim._fishes:
            f.is_gold = False

        runner = create_simulator_runner(cfg, sim, project_root=PROJECT_ROOT, enable_hotkeys=False)
        runner.start(blocking=True)

        self.assertGreaterEqual(runner.context.patrol_step_idx, 1, "应至少触发一次巡逻步进动作")
        self.assertEqual(runner.context.stats.catches, 1)
        self.assertEqual(sim.sim_gold_catches, 1)
        self.assertEqual(sim.sim_line_breaks, 0)


class TestAutoNavigationAndPathing(unittest.TestCase):
    def test_minimap_localization_and_heading_on_yuanhangxing_map(self) -> None:
        """在拼接完成的「远航星」全岛实景大地图上验证纯视觉小地图定位与朝向解算精度。"""
        cfg = load_config(profile_override="route_coast", root=PROJECT_ROOT)
        localizer = MapMatchLocalizer(cfg.navigation, project_root=PROJECT_ROOT)
        self.assertTrue(localizer.has_map, "应成功加载远航星全岛参考地图")

        # 分别测试 3 处真实环岛沙滩坐标与不同世界朝向角
        samples = [(495.0, 815.0, -90.0), (235.0, 590.0, 180.0), (1380.0, 410.0, 0.0)]
        for tx, ty, tyaw in samples:
            sim = MockPetitPlanetEnv(width=1280, height=720, fast_mode=True, start_pos=(tx, ty), start_yaw=tyaw)
            localizer.reset_track()
            pose, _ = localizer.localize(Frame(image=sim.render_frame()))
            self.assertIsNotNone(pose)
            assert pose is not None
            pos_err = float(np.hypot(pose.x - tx, pose.y - ty))
            yaw_err = abs(wrap_angle_deg(pose.yaw_deg - tyaw))
            self.assertLess(pos_err, 12.0, f"位置误差过大: {pos_err:.1f}px at ({tx},{ty})")
            self.assertLess(yaw_err, 10.0, f"朝向角误差过大: {yaw_err:.1f}deg at yaw={tyaw}")

    def test_route_mode_multi_spot_with_obstacle_unstuck_and_fishing(self) -> None:
        """端到端验收：在远航星全岛地图上自动寻路 -> 撞障碍物自动脱困绕行 -> 连续抵达 2 个沙滩钓点并 0 断线钓起 2 条鱼。"""
        route = NavigationRoute.from_file(PROJECT_ROOT / "assets/routes/yuanhangxing_coast_loop.json")
        wp1, wp2, wp3 = route.positions[0], route.positions[1], route.positions[2]

        # 在起点到 wp1 之间放置一块实体岩石障碍物，测试分级防卡死脱困
        start_x, start_y = wp1.x + 120.0, wp1.y + 4.0
        obstacle_x, obstacle_y = wp1.x + 62.0, wp1.y + 2.0

        cfg = load_config(
            profile_override="route_coast",
            extra_overrides={
                "mode": "route",
                "pipeline_path": "assets/pipelines/fishing_route.json",
                "max_catches": 2,
                "cast": {"cast_settle_ms": 150},
                "settle": {"post_catch_delay_ms": 100},
                "navigation": {
                    "route_path": "assets/routes/yuanhangxing_coast_loop.json",
                    "default_spot_catches": 1,
                    "stuck_window_sec": 0.45,
                    "stuck_min_dist": 12.0,
                    "control_interval_ms": 25,
                },
                "debug": {"save_error_frames": False, "draw_overlay": False},
            },
            root=PROJECT_ROOT,
        )
        # 确保第 1、3 号钓点各钓 1 条即可触发换点
        sim = MockPetitPlanetEnv(
            width=1280,
            height=720,
            seed=99,
            fast_mode=True,
            start_pos=(start_x, start_y),
            start_yaw=0.0,  # 初始故意背对目标，测试自动调头转向
            obstacles=[(obstacle_x, obstacle_y, 26.0)],
        )
        runner = create_simulator_runner(cfg, sim, project_root=PROJECT_ROOT, enable_hotkeys=False)
        # 覆写 1 号钓点 max_catches=1 加快换点闭环验收
        assert runner.context.navigator is not None
        runner.context.navigator.route.positions[0].max_catches = 1
        runner.context.navigator.route.positions[2].max_catches = 1

        runner.start(blocking=True)

        stats = runner.context.stats
        self.assertEqual(stats.catches, 2, "应在 2 个不同钓点累计钓起 2 条鱼")
        self.assertGreaterEqual(stats.spots_visited, 2, "应通过自动寻路真实抵达至少 2 个不同沙滩钓点")
        self.assertGreaterEqual(stats.waypoints_reached, 3, "应依次经过 1号钓点 -> 2号西南弯角 -> 3号西岸钓点")
        self.assertEqual(sim.sim_line_breaks, 0, "多钓点全自动巡航拉扯应保持 0 断线")
        self.assertGreater(sim.sim_distance_walked, 220.0, "角色应在全岛地图上真实奔跑超过 220 像素")


if __name__ == "__main__":
    unittest.main(verbosity=2)
