"""命令行与桌面启动统一入口。"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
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
    p.add_argument("--river-trial", action="store_true", help="配合 --cli 实测已选河鱼路线，最多一分钟或一条鱼，保存本地诊断帧")
    p.add_argument("--river-lap", action="store_true", help="实测一圈，按真实位置接入并核验终点，限时四分钟")
    p.add_argument("--farm-trial", action="store_true", help="中央渔场试跑，四角后返回起始岸段，最多三分钟")
    p.add_argument("--lap-camera", type=float, help="单圈测试中断后指定当前镜头地图角度，东为 0，南为 90")
    p.add_argument("--river-map-check", action="store_true", help="仅检查实机地图与河鱼底图的比例和起点，不移动或抛竿")
    p.add_argument("--demo", action="store_true", help="在命令行运行内置物理仿真器闭环测试")
    p.add_argument("--calibrate", action="store_true", help="直接启动交互式 ROI / HSV / 模板校准器")
    p.add_argument("--doctor", action="store_true", help="执行环境、依赖与游戏窗口自检")
    p.add_argument("--profile", default=None, help="指定场景覆盖预设（如 default_1080p / route_coast / night_hdr / canal_bridge）")
    p.add_argument("--mode", choices=[m.value for m in FishingMode], default=None, help="运行模式：fixed / hook_only / patrol / farm / line / route / nav_only")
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
            FishingMode.HOOK_ONLY.value: "assets/pipelines/fishing_hook_only.json",
            FishingMode.PATROL.value: "assets/pipelines/fishing_patrol.json",
            FishingMode.ROUTE.value: "assets/pipelines/fishing_route.json",
            FishingMode.FARM.value: "assets/pipelines/fishing_route.json",
            FishingMode.LINE.value: "assets/pipelines/fishing_route.json",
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
        if args.farm_trial and (args.river_trial or args.river_map_check or args.river_lap):
            raise ValueError("渔场试跑和路线测试请分开使用。")
        if args.farm_trial:
            overrides.update(mode=FishingMode.FARM.value, max_duration_min=3, max_catches=0,
                             settle={"auto_eat_food": False, "auto_claim_daily": False},
                             debug={"draw_overlay": False, "log_dir": "logs/river_trial"})
        elif args.river_trial or args.river_map_check or args.river_lap:
            overrides.update(mode=FishingMode.ROUTE.value, max_duration_min=4 if args.river_lap else 1,
                             max_catches=0 if args.river_lap else 1,
                             settle={"auto_eat_food": False, "auto_claim_daily": False},
                             debug={"draw_overlay": False, "log_dir": "logs/river_trial"})
        cfg = load_config(profile_override=args.profile, extra_overrides=overrides)
        runner = FishingSessionRunner(cfg, enable_hotkeys=True)
        if args.river_map_check:
            return _check_river_map(runner)
        if args.farm_trial:
            return _river_trial(runner, farm=True)
        if args.river_trial or args.river_lap:
            if args.river_lap and runner.context.river and args.lap_camera is not None:
                runner.context.river.initial_yaw = args.lap_camera
            return _river_trial(runner, lap=args.river_lap)
        try:
            runner.start(blocking=True)
        except KeyboardInterrupt:
            runner.stop()
        return 0

    from petit_fish.gui.app import AutoFishGUI

    app = AutoFishGUI(initial_profile=args.profile)
    if args.smoke_gui:
        # 自动走完四个页面并读取菜品，任何 Tk 回调异常都必须让自检返回非零。
        errors = []
        app.root.report_callback_exception = lambda typ, exc, tb: errors.append(exc)
        for index in (1, 2, 3, 0):
            app._show_page(index)
            app.root.update_idletasks()
        app.cook_panel.config()
        if getattr(sys, "frozen", False):
            from petit_fish.core.types import Frame
            from petit_fish.vision.recognizers import shared_ocr
            from petit_fish.vision.roi import imread_unicode
            button = imread_unicode(app.project_root / "assets/cooking/ui/cook_start_btn.png")
            if button is None or not shared_ocr.recognize(Frame(button), ["烹饪"]).hit:
                raise RuntimeError("发行版无法识别内置烹饪按钮，请检查 RapidOCR 和资源文件。")
        app.root.after(250, app._on_close)
    app.run()
    if args.smoke_gui and errors:
        raise RuntimeError(f"GUI 自检失败 {errors[0]}") from errors[0]
    return 0


def _check_river_map(runner: FishingSessionRunner) -> int:
    from petit_fish.vision.fishing_hud import Hud, classify_hud
    from petit_fish.navigation.river_map import StartMap
    log = logging.getLogger("petit_fish.trial")
    ctx = runner.context
    ctx.bind_engine(runner.engine)
    opened = False
    try:
        driver = ctx.river
        if not driver or not isinstance(driver.map, StartMap):
            raise ValueError("请先选择自动定位的河鱼路线。")
        runner.prepare_hotkeys()
        frame = ctx.grab_frame()
        if frame is None or classify_hud(frame) in (Hud.CAST, Hud.REEL):
            raise ValueError("请在游戏前台空闲时检测。")
        if classify_hud(frame) != Hud.MAP:
            ctx.input.press_key(driver.settings.map_key)
            opened = True
        if driver._wait_hud(Hud.MAP) is None or not ctx.wait_interruptible(.3):
            raise ValueError("未识别大地图。")
        frame = ctx.grab_frame()
        if frame is None or classify_hud(frame) != Hud.MAP:
            raise ValueError("地图已关闭。")
        ctx.archiver.save_snapshot("RiverMap", frame.image)
        driver._auto_pose()
        x, y = driver.map.expected
        log.info("地图匹配 比例=%.3f 玩家原图位置=(%.1f,%.1f)", driver.map.scale, x, y)
        return 0
    except (RuntimeError, ValueError) as exc:
        log.warning("地图检测结束，%s", exc)
        return 1
    finally:
        try:
            if opened and not ctx.is_stopped() and not runner.engine.is_paused:
                check = ctx.grab_frame()
                if check is not None and classify_hud(check) == Hud.MAP:
                    ctx.input.press_key(driver.settings.close_key)
        finally:
            runner._cleanup()


def _river_trial(runner: FishingSessionRunner, lap=False, farm=False) -> int:
    """仅本轮限制时长与消耗，不改动用户配置。预览抽样保留到本机。"""
    import cv2
    log = logging.getLogger("petit_fish.trial")
    if runner.context.river is None:
        log.error("请选择河鱼路线。")
        runner.capture.close()
        return 1
    driver = runner.context.river
    if farm:
        driver.trial = True
    if lap:
        from petit_fish.navigation.river_map import StartMap
        if driver.by_time or not driver.path.closed or not isinstance(driver.map, StartMap):
            log.error("单圈实测需要自动地图校正的闭合岸线。")
            runner.capture.close()
            return 1
        driver.one_lap = True
        driver.map.bias = (0., 0.)
    last = {}

    def sample(event):
        stage = event.payload["stage"]
        if stage not in ("RiverScan", "RiverFish", "DragCast", "FarmTurn", "FarmEnd"):
            return
        now = time.monotonic()
        if now - last.get(stage, -10.) < (.35 if stage == "DragCast" else .70):
            return
        last[stage] = now
        raw = event.payload["raw_image"]
        w = min(960, raw.shape[1])
        small = cv2.resize(raw, (w, round(raw.shape[0]*w/raw.shape[1])), interpolation=cv2.INTER_AREA)
        small[round(.90*len(small)):] = 0
        runner.archiver.save_snapshot(stage, small)

    runner.event_bus.subscribe("preview", sample)
    timer = threading.Timer(180. if farm else 240. if lap else 60., runner.emergency_stop)
    timer.daemon = True
    timer.start()
    try:
        runner.start(blocking=True)
    finally:
        timer.cancel()
        s = runner.context.stats
        if lap:
            log.info("单圈确认=%s 开图%d次 共%.1f秒 最大抽样偏差%.1f 抛竿尝试%d",driver.lap_complete,
                     driver.map_reads,driver.map_time,driver.max_offset,driver.attempts)
        log.info("实测结束 %.1f秒 路点=%d 锁鱼=%d 有效抛竿=%d 咬钩=%d 钓获=%d",
                 s.elapsed_seconds, s.waypoints_reached, s.spots_visited, s.casts, s.bites, s.catches)
    return int((lap or farm) and not driver.lap_complete)


if __name__ == "__main__":
    sys.exit(main())
