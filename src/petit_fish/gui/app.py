"""星布谷地自动钓鱼主窗口与运行状态。"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import messagebox
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from petit_fish import __version__
from petit_fish.core.config import (
    AppConfig,
    get_project_root,
    list_profiles,
    load_config,
    resolve_project_path,
)
from petit_fish.core.events import Event, EventBus
from petit_fish.core.types import FishingMode
from petit_fish.fishing.runner import FishingSessionRunner, create_simulator_runner
from petit_fish.gui.calibrator import InteractiveCalibratorWindow
from petit_fish.gui.overlay import StatsFloatingOverlay, TransparentOverlayWindow
from petit_fish.gui.route_editor import RouteEditorWindow
from petit_fish.navigation.schema import list_routes
from petit_fish.platform.capture import Win32WindowCapture
from petit_fish.platform.dpi import enable_dpi_awareness
from petit_fish.platform.window import WindowManager, is_current_process_admin
from petit_fish.simulator.mock_game import MockPetitPlanetEnv


from .dashboard import LABEL_TO_MODE, MODE_LABELS, MODE_TO_LABEL, build_layout, MINT, GOLD
from .labels import PROFILES, STATES, ZONES, route_names, overlay_text, activity_text


class AutoFishGUI:
    """现代化暗色系自动钓鱼主控制台。"""

    def __init__(self, initial_profile: str | None = None, project_root: Path | None = None) -> None:
        enable_dpi_awareness()
        self.project_root = project_root or get_project_root()
        self.config = load_config(profile_override=initial_profile, root=self.project_root)

        self.root = tk.Tk()
        self.root.title(f"星布谷地 · 自动钓鱼 v{__version__}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        icon_path = resolve_project_path("assets/app_icon.ico", self.project_root)
        if icon_path.exists():
            try:
                self.root.iconbitmap(str(icon_path))
            except Exception:
                pass

        self.event_bus = EventBus()
        self._ui_queue: queue.Queue[Event] = queue.Queue(maxsize=240)
        self._runner: FishingSessionRunner | None = None
        self._sim_env: MockPetitPlanetEnv | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._overlay = TransparentOverlayWindow(self.root)
        self._stats_overlay = StatsFloatingOverlay(self.root)
        self._stats_overlay_tick = 0.0

        # Tkinter 绑定变量
        self.var_profile = tk.StringVar(value=self.config.profile)
        self.var_mode_label = tk.StringVar(value=MODE_TO_LABEL.get(self.config.mode.value, MODE_LABELS[0][0]))
        self.var_route = tk.StringVar(value=self.config.navigation.route_path)
        self.var_direction = tk.StringVar(value="面海向右" if self.config.patrol.direction == "clockwise" else "面海向左")
        self.var_localizer = tk.StringVar(value=self.config.navigation.localizer_backend)
        self.var_filter = tk.StringVar(value=self.config.fish_shadow.filter_mode.value)
        self.var_capture = tk.StringVar(value=self.config.capture.backend)
        self.var_input = tk.StringVar(value=self.config.input.backend)
        self.var_drag_gain = tk.DoubleVar(value=self.config.cast.drag_gain)
        self.var_use_power_bar = tk.BooleanVar(value=self.config.cast.use_power_bar)
        self.var_auto_eat = tk.BooleanVar(value=self.config.settle.auto_eat_food)
        self.var_auto_claim = tk.BooleanVar(value=self.config.settle.auto_claim_daily)
        self.var_enable_ocr = tk.BooleanVar(value=self.config.settle.enable_ocr)
        self.var_max_catches = tk.IntVar(value=self.config.max_catches)
        self.var_warn_enter = tk.DoubleVar(value=self.config.tension.warn_enter)
        self.var_danger_enter = tk.DoubleVar(value=self.config.tension.danger_enter)

        self.stat_state = tk.StringVar(value="等待开始")
        self.stat_catches = tk.StringVar(value="0 条 · 金边 0")
        self.stat_nav = tk.StringVar(value="尚未移动")
        self.stat_rate = tk.StringVar(value="每小时 0 条")
        self.stat_casts = tk.StringVar(value="0")
        self.stat_tension = tk.StringVar(value="尚未抛竿")
        self.var_window_status = tk.StringVar(value="尚未检测游戏窗口")

        self.event_bus.subscribe("*", self._enqueue_event)
        self._preview_overlays = []
        build_layout(self)
        self._refresh_window_status()
        self.root.after(30, self._drain_events)

    def _enqueue_event(self, event: Event) -> None:
        try:
            self._ui_queue.put_nowait(event)
        except queue.Full:
            # 丢弃过旧预览帧以保持 UI 零卡顿
            try:
                self._ui_queue.get_nowait()
                self._ui_queue.put_nowait(event)
            except Exception:
                pass

    def _append_log(self, line: str) -> None:
        self._log_box.configure(state="normal")
        self._log_box.insert("end", activity_text(line) + "\n")
        self._log_box.see("end")
        # 限制日志行数防止内存增长
        if int(self._log_box.index("end-1c").split(".")[0]) > 500:
            self._log_box.delete("1.0", "100.0")
        self._log_box.configure(state="disabled")

    def _reload_profile(self) -> None:
        prof = self.var_profile.get()
        self.config = load_config(profile_override=prof, root=self.project_root)
        self.var_mode_label.set(MODE_TO_LABEL.get(self.config.mode.value, MODE_LABELS[0][0]))
        self.var_route.set(self.config.navigation.route_path)
        self.var_direction.set("面海向右" if self.config.patrol.direction == "clockwise" else "面海向左")
        self.var_localizer.set(self.config.navigation.localizer_backend)
        self.var_filter.set(self.config.fish_shadow.filter_mode.value)
        self.var_capture.set(self.config.capture.backend)
        self.var_input.set(self.config.input.backend)
        self.var_use_power_bar.set(self.config.cast.use_power_bar)
        self.var_auto_eat.set(self.config.settle.auto_eat_food)
        self.var_auto_claim.set(self.config.settle.auto_claim_daily)
        self.var_enable_ocr.set(self.config.settle.enable_ocr)
        self.var_max_catches.set(self.config.max_catches)
        self.var_drag_gain.set(self.config.cast.drag_gain)
        self.var_warn_enter.set(self.config.tension.warn_enter)
        self.var_danger_enter.set(self.config.tension.danger_enter)
        self._append_log(f"已加载预设  {PROFILES.get(prof,prof)}")

    def _build_runtime_config(self) -> AppConfig:
        mode = LABEL_TO_MODE.get(self.var_mode_label.get(), FishingMode.PATROL.value)
        try:
            limit = self.var_max_catches.get()
        except (ValueError, tk.TclError):
            limit = 0
        limit = max(0, min(limit, 9999))
        self.var_max_catches.set(limit)
        pipeline_map = {
            FishingMode.FIXED.value: "assets/pipelines/fishing_fixed.json",
            FishingMode.PATROL.value: "assets/pipelines/fishing_patrol.json",
            FishingMode.ROUTE.value: "assets/pipelines/fishing_route.json",
            FishingMode.NAV_ONLY.value: "assets/pipelines/auto_navigate.json",
        }
        pipeline = pipeline_map.get(mode, "assets/pipelines/fishing_fixed.json")
        overrides: dict[str, Any] = {
            "mode": mode,
            "pipeline_path": pipeline,
            "max_catches": limit,
            "patrol": {"direction": "clockwise" if self.var_direction.get() == "面海向右" else "ccw"},
            "capture": {"backend": self.var_capture.get()},
            "input": {"backend": self.var_input.get()},
            "fish_shadow": {"filter_mode": self.var_filter.get()},
            "cast": {"use_power_bar": bool(self.var_use_power_bar.get()), "drag_gain": self.var_drag_gain.get()},
            "navigation": {
                "route_path": self.var_route.get(),
                "localizer_backend": self.var_localizer.get(),
            },
            "tension": {
                "warn_enter": float(self.var_warn_enter.get()),
                "danger_enter": float(self.var_danger_enter.get()),
            },
            "settle": {
                "auto_eat_food": bool(self.var_auto_eat.get()),
                "auto_claim_daily": bool(self.var_auto_claim.get()),
                "enable_ocr": bool(self.var_enable_ocr.get()),
            },
        }
        return load_config(
            profile_override=self.var_profile.get(),
            extra_overrides=overrides,
            root=self.project_root,
        )

    def _refresh_window_status(self) -> None:
        wm = WindowManager(self.config.window)
        info = wm.find_game_window(force_refresh=True)
        is_admin = False
        try:
            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            pass
        if info is None:
            text = "未找到游戏 · 打开游戏后重新检测"
        elif info.elevated and not is_admin:
            text = "已找到游戏 · 请用管理员身份启动工具"
        else:
            text = f"已连接游戏   {info.client_rect.w} × {info.client_rect.h}"
        self.window_badge.configure(fg=MINT if text.startswith("已连接") else GOLD)
        self.var_window_status.set(text)

    def _open_data_dir(self) -> None:
        try:
            os.startfile(str(self.project_root))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc), parent=self.root)

    def _show_doctor_dialog(self) -> None:
        wm = WindowManager(self.config.window)
        info = wm.find_game_window(force_refresh=True)
        try:
            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            is_admin = False
        deps = []
        comp_names = (
            ("cv2", "图像处理"),
            ("numpy", "数值计算"),
            ("PIL", "图片读取"),
            ("win32gui", "窗口控制"),
            ("onnxruntime", "识别引擎"),
            ("rapidocr_onnxruntime", "文字识别"),
        )
        for pkg, label in comp_names:
            try:
                __import__(pkg)
                deps.append(f"  - {label}: 就绪")
            except Exception:
                deps.append(f"  - {label}: 不可用")
        win_desc = (
            f"{info.title} ({info.process_name}) {info.client_rect.w}x{info.client_rect.h}"
            if info
            else "未检测到，打开游戏后请点击「重新检测」"
        )
        tip = "" if is_admin else "\n提示：若游戏以管理员权限运行，请右键本软件选择「以管理员身份运行」，防止键鼠输入被系统拦截。"
        msg = (
            f"版本: v{__version__}\n"
            f"软件目录: {self.project_root}\n"
            f"运行权限: {'管理员' if is_admin else '普通用户'}\n"
            f"当前预设: {PROFILES.get(self.var_profile.get(), self.var_profile.get())}\n"
            f"游戏窗口: {win_desc}\n\n"
            f"内置组件:\n" + "\n".join(deps) + tip
        )
        messagebox.showinfo("环境自检", msg, parent=self.root)

    def _set_running_buttons(self, running: bool) -> None:
        if running:
            self.stat_state.set("正在启动")
            self.stat_catches.set("0 条 · 金边 0")
            self.stat_casts.set("0")
            self.stat_nav.set("尚未移动")
            self.stat_rate.set("每小时 0 条")
            self.stat_tension.set("尚未抛竿")
        self._btn_start.configure(state="disabled" if running else "normal")
        self._btn_demo.configure(state="disabled" if running else "normal")
        self._btn_stop.configure(state="normal" if running else "disabled")

    def _relaunch_as_admin(self) -> None:
        """一键以管理员权限重新启动本程序（解决 Windows UIPI 拦截对提权游戏窗口的键鼠输入）。"""
        import sys

        try:
            if getattr(sys, "frozen", False):
                exe = sys.executable
                params = ""
            else:
                exe = sys.executable
                params = f'"{self.project_root / "main.py"}"'
            ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, str(self.project_root), 1)
            if int(ret) > 32:
                self._on_close()
        except Exception as exc:
            messagebox.showerror("提权启动失败", str(exc), parent=self.root)

    def _start_live(self) -> None:
        cfg = self._build_runtime_config()
        wm = WindowManager(cfg.window)
        win_info = wm.find_game_window(force_refresh=True)
        if win_info is None:
            if not messagebox.askyesno(
                "未检测到游戏窗口",
                "请先打开《星布谷地》，进入游戏后点击「重新检测」。\n是否仍要启动并在后台等待游戏打开？",
                parent=self.root,
            ):
                return
        else:
            # 关键安全检测：如果游戏以管理员权限运行而本工具未提权，Windows UIPI 会静默吞掉全部点击与按键！
            if win_info.elevated and not is_current_process_admin():
                if messagebox.askyesno(
                    "需要管理员权限（否则游戏内无反应）",
                    "游戏使用了管理员权限，当前工具无法控制游戏。\n\n"
                    "现在以管理员身份重启工具吗？请在 Windows 提示中选择「是」。",
                    parent=self.root,
                ):
                    self._relaunch_as_admin()
                return
            # 自动置顶激活游戏窗口，并最小化本软件避免遮挡 BitBlt 截图
            wm.activate(win_info.hwnd)
            self.root.iconify()

        self._sim_env = None
        self._runner = FishingSessionRunner(cfg, event_bus=self.event_bus, project_root=self.project_root, enable_hotkeys=True)
        self._set_running_buttons(True)
        if cfg.debug.show_stats_overlay:
            rect = win_info.client_rect if win_info is not None else None
            self._stats_overlay.show(rect)
            self._stats_overlay.update_stats(self._runner.context.stats.snapshot(), rect)
        self._runner.start(blocking=False)

    def _start_demo(self) -> None:
        cfg = self._build_runtime_config()
        self._sim_env = MockPetitPlanetEnv(width=1280, height=720, seed=2026, fast_mode=False)
        self._runner = create_simulator_runner(
            cfg,
            self._sim_env,
            event_bus=self.event_bus,
            project_root=self.project_root,
            enable_hotkeys=True,
        )
        self._set_running_buttons(True)
        if cfg.debug.show_stats_overlay:
            self._stats_overlay.show(None)
            self._stats_overlay.update_stats(self._runner.context.stats.snapshot(), None)
        self._append_log("离线练习已开始，不会操作游戏。")
        self._runner.start(blocking=False)

    def _stop_session(self) -> None:
        if self._runner is not None:
            self._runner.stop()
            self._runner = None
        self._stats_overlay.hide()
        self._set_running_buttons(False)

    def _grab_for_calibrator(self) -> np.ndarray | None:
        if self._last_raw_frame is not None:
            return self._last_raw_frame
        wm = WindowManager(self.config.window)
        cap = Win32WindowCapture(wm, mode=self.var_capture.get())
        frame = cap.grab()
        cap.close()
        return frame.image if frame is not None else None

    def _open_route_editor(self) -> None:
        def _after_route_saved(rel_path: str) -> None:
            routes = list_routes(self.project_root) or [rel_path]
            self._combo_route.set_options(route_names(routes))
            self.var_route.set(rel_path)
            self._append_log(f"已切换路线  {route_names([rel_path])[rel_path]}")

        RouteEditorWindow(
            self.root,
            self._build_runtime_config(),
            on_route_saved=_after_route_saved,
            project_root=self.project_root,
        )

    def _open_calibrator(self) -> None:
        def _after_save(profile_name: str) -> None:
            profiles = list_profiles(self.project_root) or [profile_name]
            self._combo_profile.set_options({p: PROFILES.get(p,p) for p in profiles})
            self.var_profile.set(profile_name)
            self._reload_profile()

        InteractiveCalibratorWindow(
            self.root,
            self._build_runtime_config(),
            grab_live_frame=self._grab_for_calibrator,
            on_saved=_after_save,
            project_root=self.project_root,
        )

    def _update_preview_widget(self, bgr: np.ndarray, overlays=()) -> None:
        c = self._preview_canvas
        w, h = c.winfo_width(), c.winfo_height()
        if min(w,h) <= 1:
            return
        ih, iw = bgr.shape[:2]
        scale = min(w / iw, h / ih)
        size = (max(1, round(iw*scale)), max(1, round(ih*scale)))
        rgb = cv2.cvtColor(cv2.resize(bgr,size,interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._preview_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._preview_overlays = overlays
        c.delete("all")
        ox, oy = (w-size[0])//2, (h-size[1])//2
        c.create_image(ox,oy,anchor="nw",image=self._preview_photo)
        if not self.config.debug.draw_overlay:
            return
        for item in overlays:
            b = item.rect
            x, y = ox + b.x*scale, oy + b.y*scale
            color = "#%02x%02x%02x" % tuple(item.color_bgr[::-1])
            c.create_rectangle(x,y,ox+b.x2*scale,oy+b.y2*scale,outline=color,width=2)
            if item.label:
                tag = c.create_text(x+3,max(0,y-20),anchor="nw",fill=color,text=overlay_text(item.label),
                                    font=("Microsoft YaHei UI",-13,"bold"))
                bg = c.create_rectangle(*c.bbox(tag), fill="#102533",outline="")
                c.tag_lower(bg,tag)

    def _drain_events(self) -> None:
        latest_preview: Event | None = None
        for _ in range(30):
            try:
                ev = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if ev.topic == "log":
                self._append_log(str(ev.payload.get("message", "")))
            elif ev.topic == "stats":
                p = ev.payload
                name = str(p.get("current_state", "IDLE")).split("/")[-1]
                self.stat_state.set(STATES.get(name, "运行中"))
                self.stat_catches.set(f"{p.get('catches', 0)} 条 · 金边 {p.get('gold_catches', 0)}")
                spots = p.get("spots_visited", 0)
                wp = p.get("waypoints_reached", 0)
                if self._runner and self._runner.config.mode == FishingMode.PATROL:
                    direction = self._runner.context.coastline_navigator.direction
                    self.stat_nav.set(("面海向右" if direction == "clockwise" else "面海向左") +
                                      f" · 脱困 {p.get('unstuck_recoveries', 0)}")
                elif self._runner and self._runner.config.mode == FishingMode.FIXED:
                    self.stat_nav.set("原地钓鱼")
                else:
                    self.stat_nav.set(f"已到 {spots} 个钓点 · {wp} 个路点")
                self.stat_rate.set(f"每小时 {p.get('catches_per_hour', 0.0):.1f} 条")
                self.stat_casts.set(str(p.get("casts", 0)))
                zone = str(p.get("last_zone", "safe")).lower()
                self.stat_tension.set(ZONES.get(zone,"等待咬钩") if zone != "safe" or name == "REELING" else "等待收线")
            elif ev.topic == "preview":
                latest_preview = ev
            elif ev.topic == "toggle_overlay":
                self._overlay.toggle()
            elif ev.topic == "session_ended":
                self._set_running_buttons(False)
                self._stats_overlay.hide()
                self.stat_state.set("已停止")
                if self.root.state() == "iconic":
                    self.root.deiconify()
            elif ev.topic == "error":
                self._append_log(f"出错了   {ev.payload.get('message')}")

        if latest_preview is not None:
            img = latest_preview.payload.get("image")
            raw = latest_preview.payload.get("raw_image")
            if isinstance(raw, np.ndarray):
                self._last_raw_frame = raw
            if isinstance(raw, np.ndarray) or isinstance(img, np.ndarray):
                self._update_preview_widget(raw if isinstance(raw, np.ndarray) else img,
                                            latest_preview.payload.get("overlays", []))
            if self._overlay.visible and self._runner is not None and self._sim_env is None:
                rect = self._runner.capture.get_client_rect()
                overlays = latest_preview.payload.get("overlays", [])
                self._overlay.update_scene(rect, overlays, status_text=f"{self.stat_state.get()} | {self.stat_tension.get()}")

        if self._stats_overlay.visible and self._runner is not None:
            now = time.perf_counter()
            if now - self._stats_overlay_tick >= 0.4:
                self._stats_overlay_tick = now
                rect = self._runner.capture.get_client_rect() if self._sim_env is None else None
                self._stats_overlay.update_stats(
                    self._runner.context.stats.snapshot(),
                    rect,
                    paused=self._runner.engine.is_paused,
                )

        self.root.after(30, self._drain_events)

    def _on_close(self) -> None:
        self._stop_session()
        self._stats_overlay.destroy()
        self._overlay.destroy()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
