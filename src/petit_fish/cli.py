"""命令行与桌面启动统一入口。"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk

from petit_fish.core.config import get_project_root, list_profiles, load_config
from petit_fish.core.types import FishTargetFilter, FishingMode
from petit_fish.fishing.runner import FishingSessionRunner, create_simulator_runner
from petit_fish.platform.dpi import enable_dpi_awareness
from petit_fish.platform.window import WindowManager
from petit_fish.simulator.mock_game import MockPetitPlanetEnv


def _run_doctor(profile: str | None) -> int:
    enable_dpi_awareness()
    cfg = load_config(profile_override=profile)
    print("=== Petit Planet AutoFish 环境自检 (Doctor) ===")
    print(f"项目目录      : {get_project_root()}")
    print(f"当前 Profile  : {cfg.profile} (可用预设: {', '.join(list_profiles())})")
    print(f"Pipeline 文件 : {cfg.pipeline_path}")
    print(f"截屏/输入后端 : {cfg.capture.backend} / {cfg.input.backend}")

    wm = WindowManager(cfg.window)
    info = wm.find_game_window(force_refresh=True)
    if info is None:
        print("游戏窗口检测  : 未检测到《星布谷地》(PetitPlanet.exe) 窗口")
    else:
        print(
            f"游戏窗口检测  : 已找到 [{info.title}] ({info.process_name}) "
            f"hwnd={info.hwnd} client={info.client_rect.w}x{info.client_rect.h}"
        )

        from petit_fish.platform.capture import Win32WindowCapture
        from petit_fish.platform.window import is_current_process_admin
        from petit_fish.vision.fishing_hud import classify_hud
        from petit_fish.vision.fish_shadow import FishShadowDetector
        print(f"窗口状态      : 前台={wm.is_foreground(info.hwnd)} 游戏提权={info.elevated} 工具提权={is_current_process_admin()}")
        cap = Win32WindowCapture(wm, mode=cfg.capture.backend, explicit_hwnd=info.hwnd)
        try:
            frame = cap.grab()
            if frame is None:
                print("抓帧失败，请将游戏切到前台后重试")
            else:
                print(f"只读诊断      : {frame.source} {frame.width}x{frame.height} {classify_hud(frame).value}")
                detector = FishShadowDetector(cfg.fish_shadow)
                result = detector.detect(frame)
                obs = detector.extract_coastline(frame)
                print(f"海面比例      : {obs.water_ratio:.1%}，候选鱼影 {result.detail.get('total_detected', 0)}")
        finally:
            cap.close()

    for pkg in ("cv2", "numpy", "PIL", "win32gui", "onnxruntime", "rapidocr_onnxruntime", "dxcam"):
        try:
            __import__(pkg)
            status = "OK"
        except Exception:
            status = "未安装 (可选)" if pkg in {"dxcam", "onnxruntime", "rapidocr_onnxruntime"} else "缺失"
        print(f"依赖 {pkg:<22}: {status}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="petit-fish",
        description="参考 MAA (MaaFramework) 与 BGI (BetterGI) 架构的《星布谷地》纯视觉自动钓鱼工具",
    )
    p.add_argument("--gui", action="store_true", help="启动桌面可视化控制台（无参数时默认）")
    p.add_argument("--cli", action="store_true", help="命令行无界面运行实机自动钓鱼")
    p.add_argument("--demo", action="store_true", help="在命令行运行内置物理仿真器闭环测试")
    p.add_argument("--calibrate", action="store_true", help="直接启动交互式 ROI / HSV / 模板校准器")
    p.add_argument("--doctor", action="store_true", help="执行环境、依赖与游戏窗口自检")
    p.add_argument("--profile", default=None, help="指定场景覆盖预设（如 default_1080p / route_coast / night_hdr / canal_bridge）")
    p.add_argument("--mode", choices=[m.value for m in FishingMode], default=None, help="运行模式：fixed / patrol / route / nav_only")
    p.add_argument("--route", default=None, help="指定 BGI 风格寻路路线 JSON 路径（如 assets/routes/yuanhangxing_coast_loop.json）")
    p.add_argument("--filter", choices=[f.value for f in FishTargetFilter], default=None, help="鱼影筛选：all / gold_first / gold_only")
    p.add_argument("--max-catches", type=int, default=None, help="最大钓获条数上限（0 表示无限）")
    p.add_argument("--headless-demo", action="store_true", help="无窗口快速运行仿真演练（适合自动化验收）")
    p.add_argument("--smoke-gui", action="store_true", help="启动 GUI 并执行短时初始化自检后自动退出")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.doctor:
        return _run_doctor(args.profile)

    overrides: dict[str, object] = {}
    if args.mode:
        mode_map = {
            FishingMode.FIXED.value: "assets/pipelines/fishing_fixed.json",
            FishingMode.PATROL.value: "assets/pipelines/fishing_patrol.json",
            FishingMode.ROUTE.value: "assets/pipelines/fishing_route.json",
            FishingMode.NAV_ONLY.value: "assets/pipelines/auto_navigate.json",
        }
        overrides["mode"] = args.mode
        overrides["pipeline_path"] = mode_map[args.mode]
    if args.route:
        overrides["navigation"] = {"route_path": args.route}
    if args.filter:
        overrides["fish_shadow"] = {"filter_mode": args.filter}
    if args.max_catches is not None:
        overrides["max_catches"] = args.max_catches

    if args.calibrate:
        enable_dpi_awareness()
        from petit_fish.gui.calibrator import InteractiveCalibratorWindow
        from petit_fish.platform.capture import Win32WindowCapture

        cfg = load_config(profile_override=args.profile, extra_overrides=overrides)
        root = tk.Tk()
        root.withdraw()
        wm = WindowManager(cfg.window)

        def _grab():
            cap = Win32WindowCapture(wm, mode=cfg.capture.backend)
            frame = cap.grab()
            cap.close()
            return frame.image if frame is not None else None

        win = InteractiveCalibratorWindow(root, cfg, grab_live_frame=_grab)
        win.protocol("WM_DELETE_WINDOW", root.destroy)
        root.mainloop()
        return 0

    if args.demo or args.headless_demo:
        if args.max_catches is None:
            overrides["max_catches"] = 3
        cfg = load_config(profile_override=args.profile, extra_overrides=overrides)
        sim = MockPetitPlanetEnv(width=1280, height=720, seed=2026, fast_mode=bool(args.headless_demo))
        runner = create_simulator_runner(cfg, sim, enable_hotkeys=False)
        try:
            runner.start(blocking=True)
        except KeyboardInterrupt:
            runner.stop()
        print("仿真统计:", runner.context.stats.snapshot())
        print(
            f"仿真器物理校验: catches={sim.sim_catches}, gold={sim.sim_gold_catches}, "
            f"green_casts={sim.sim_green_casts}, line_breaks={sim.sim_line_breaks}"
        )
        return 0

    if args.cli:
        cfg = load_config(profile_override=args.profile, extra_overrides=overrides)
        runner = FishingSessionRunner(cfg, enable_hotkeys=True)
        stats_hud = None
        if cfg.debug.show_stats_overlay:
            from petit_fish.gui.overlay import CliStatsOverlay

            stats_hud = CliStatsOverlay(
                stats_fn=lambda: runner.context.stats.snapshot(),
                rect_fn=runner.capture.get_client_rect,
                paused_fn=lambda: runner.engine.is_paused,
            )
            stats_hud.start()
        try:
            runner.start(blocking=True)
        except KeyboardInterrupt:
            runner.stop()
        finally:
            if stats_hud is not None:
                stats_hud.stop()
        return 0

    from petit_fish.gui.app import AutoFishGUI

    app = AutoFishGUI(initial_profile=args.profile)
    if args.smoke_gui:
        app.root.after(250, app._on_close)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
