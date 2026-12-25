"""星布谷地自动钓鱼主窗口与运行状态。"""
from __future__ import annotations

import ctypes
import logging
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
from petit_fish.gui.overlay import SessionNotice
from petit_fish.gui.route_editor import RouteEditorWindow
from petit_fish.gui.river_ui import RiverOverlay, confirm_start
from petit_fish.navigation.schema import list_routes
from petit_fish.platform.capture import Win32WindowCapture
from petit_fish.platform.dpi import enable_dpi_awareness
from petit_fish.platform.window import WindowManager, is_current_process_admin
from petit_fish.simulator.mock_game import MockPetitPlanetEnv


from .dashboard import LABEL_TO_MODE, MODE_LABELS, MODE_TO_LABEL, build_layout
from .island import INK, MINT, PAPER, SUN
from .labels import PROFILES, STATES, ZONES, route_names, overlay_text, activity_text


class AutoFishGUI:
    """海岛主题自动钓鱼主窗口。"""

    def __init__(self, initial_profile: str | None = None, project_root: Path | None = None) -> None:
        enable_dpi_awareness()
        self.project_root = project_root or get_project_root()
        self.config = load_config(profile_override=initial_profile, root=self.project_root)

        self.root = tk.Tk()
        self.root.title(f"星布谷地 · 自动钓鱼与做菜 {__version__}")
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
        self._notice = SessionNotice(self.root)
        self._running = self._paused = False
        self._closing = False
        self._cook_tab = self._showing_cook = False
        self._latest_preview = queue.Queue(maxsize=1)
        self._river_overlay = None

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
        self.var_sand_guide = tk.BooleanVar(value=self.config.navigation.sand_guide)
        self.var_samples = tk.BooleanVar(value=self.config.debug.collect_samples)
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
        # 只保留最新预览，避免 OCR 或窗口拖动时积压数百张全分辨率截图。
        if event.topic == "preview":
            try:
                self._latest_preview.get_nowait()
            except queue.Empty:
                pass
            try:
                self._latest_preview.put_nowait(event)
            except queue.Full:
                pass
            return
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
        self.var_sand_guide.set(self.config.navigation.sand_guide)
        self.var_samples.set(self.config.debug.collect_samples)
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
            FishingMode.HOOK_ONLY.value: "assets/pipelines/fishing_hook_only.json",
            FishingMode.PATROL.value: "assets/pipelines/fishing_patrol.json",
            FishingMode.FARM.value: "assets/pipelines/fishing_route.json",
            FishingMode.LINE.value: "assets/pipelines/fishing_route.json",
            FishingMode.ROUTE.value: "assets/pipelines/fishing_route.json",
            FishingMode.NAV_ONLY.value: "assets/pipelines/auto_navigate.json",
        }
        pipeline = pipeline_map.get(mode, "assets/pipelines/fishing_fixed.json")
        overrides: dict[str, Any] = {
            "mode": mode,
            "debug": {"collect_samples": bool(self.var_samples.get())},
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
                "sand_guide": bool(self.var_sand_guide.get()),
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
            text = "未找到游戏\n请先打开游戏"
        elif info.elevated and not is_admin:
            text = "需要管理员权限\n请以管理员身份启动"
        else:
            text = f"游戏已连接\n{info.client_rect.w} × {info.client_rect.h}"
        self.var_window_status.set(text)

    def _open_data_dir(self) -> None:
        try:
            os.startfile(str(self.project_root))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc), parent=self.root)

    def _open_farm_map(self) -> None:
        path = self.project_root / "中央渔场地图.png"
        if not path.is_file():
            path = self.project_root / "packaging" / path.name
        try:
            with Image.open(path) as source:
                source.thumbnail((round(self.root.winfo_screenwidth()*.84),
                                  round(self.root.winfo_screenheight()*.76)))
                photo = ImageTk.PhotoImage(source, master=self.root)
        except OSError as exc:
            messagebox.showerror("无法打开渔场地图", str(exc), parent=self.root)
            return
        win = tk.Toplevel(self.root)
        win.title("中央渔场 · 推荐起点")
        win.resizable(False, False)
        w, h = photo.width(), photo.height()
        canvas = tk.Canvas(win, width=w, height=h, highlightthickness=0)
        canvas.pack()
        canvas.photo = photo
        canvas.create_image(0, 0, image=photo, anchor="nw")
        # 只在地图窗口叠加标记，原图和游戏画面均保持原样。
        x, y = round(w*770/1278), round(h*851/1101)
        r = max(6, round(h*.012))
        ink, accent = "#102834", "#ffcf46"
        canvas.create_line(x, y, x, y+7*r, fill=ink, width=7, arrow="last", arrowshape=(16,18,9))
        canvas.create_line(x, y, x, y+7*r, fill=accent, width=3, arrow="last", arrowshape=(12,14,6))
        canvas.create_oval(x-r, y-r, x+r, y+r, fill=accent, outline=ink, width=3)
        canvas.create_rectangle(x-52, y-r-38, x+52, y-r-6, fill=ink, outline="")
        canvas.create_text(x, y-r-22, text="推荐起点", fill=accent, font=("Microsoft YaHei UI",-16,"bold"))
        tk.Label(win, bg=ink, fg="white", pady=10, wraplength=w-20,
                 text="站在下方直岸偏右的黄点，面朝下方水塘。关地图后持竿启动，先沿图向左走。").pack(fill="x")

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
            f"版本: {__version__}\n"
            f"软件目录: {self.project_root}\n"
            f"运行权限: {'管理员' if is_admin else '普通用户'}\n"
            f"当前预设: {PROFILES.get(self.var_profile.get(), self.var_profile.get())}\n"
            f"游戏窗口: {win_desc}\n\n"
            f"内置组件:\n" + "\n".join(deps) + tip
        )
        messagebox.showinfo("环境自检", msg, parent=self.root)

    def _primary_action(self) -> None:
        if self._closing:
            return
        if not self._running:
            self._start_live()
            return
        runner = self._runner
        if not runner or not runner.is_running:
            return
        if runner.engine.is_paused and self._sim_env is None:
            wm = WindowManager(runner.config.window)
            info = wm.find_game_window(force_refresh=True)
            if info is None or not wm.activate(info.hwnd):
                key = runner.config.hotkeys.toggle_run.upper()
                self._append_log(f"游戏还没切到前台，请回到游戏后按 {key} 继续。")
                return
            self.root.iconify()
        runner.toggle_pause()
        self._sync_pause()

    def _sync_pause(self) -> None:
        runner = self._runner
        if not self._running or runner is None or runner.engine.is_stopped:
            return
        paused = runner.engine.is_paused
        if paused == self._paused:
            return
        self._paused = paused
        key = runner.config.hotkeys.toggle_run.upper()
        self._btn_start.configure(text="继续运行" if paused else "暂停运行",
                                  icon="play" if paused else "pause",bg=SUN if paused else MINT,
                                  fg=INK if paused else PAPER)
        mode = "自动做菜" if runner.cook_config else MODE_TO_LABEL.get(runner.config.mode.value, "钓鱼")
        text = f"{mode} · 已暂停  {key} 继续" if paused else f"{mode} · 已继续  {key} 暂停"
        self.stat_state.set(f"已暂停 · {key} 继续" if paused else "已继续")
        self._append_log(text)
        if self._sim_env is None:
            try:
                self._notice.show(runner.capture.get_client_rect(), text, paused)
            except (OSError, tk.TclError, RuntimeError):
                self._notice.hide()

    def _display_mode(self, cooking: bool):
        if self._showing_cook == cooking:
            return
        self._showing_cook = cooking
        titles = (("当前状态", "完成轮数", "高级菜轮数", "目标菜品", "每轮份数", "目标轮数")
                  if cooking else ("当前状态", "本次钓获", "抛竿次数", "移动情况", "鱼线状态", "平均效率"))
        for header, title, value in zip(self._stat_headers, titles, (self.stat_state, self.stat_catches,
                self.stat_casts, self.stat_nav, self.stat_tension, self.stat_rate)):
            header.configure(text=title)
            value.set("—")
        self.stat_state.set("等待开始")

    def _set_running_buttons(self, running: bool) -> None:
        self._running = running
        self._paused = False
        self._notice.hide()
        config = self._runner.cook_config if running and self._runner else None
        self._display_mode(bool(config) if running else self._cook_tab)
        if config:
            self.stat_state.set("准备做菜")
            self.stat_catches.set("0")
            self.stat_casts.set("0")
            self.stat_nav.set(config.dish_name)
            self.stat_tension.set(str(config.batch_size))
            self.stat_rate.set(str(config.target_batches or "不限"))
        elif running:
            self.stat_state.set("正在启动")
            self.stat_catches.set("0 条 · 金边 0")
            self.stat_casts.set("0")
            self.stat_nav.set("尚未移动")
            self.stat_rate.set("每小时 0 条")
            self.stat_tension.set("尚未抛竿")
        self._btn_start.configure(text="暂停运行" if running else ("开始做菜" if self._cook_tab else self._start_label),
                                  icon="pause" if running else "play",bg=MINT if running else SUN,
                                  fg=PAPER if running else INK)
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
        if self._closing or self._running or (self._runner and self._runner.is_running):
            return
        try:
            cook_config = self.cook_panel.config() if self._cook_tab else None
            cfg = self._build_runtime_config()
        except (ValueError, tk.TclError) as exc:
            messagebox.showwarning("请检查设置", str(exc), parent=self.root)
            return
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
        self._sim_env = None
        try:
            self._runner = FishingSessionRunner(cfg, event_bus=self.event_bus, project_root=self.project_root,
                                                enable_hotkeys=True, cook_config=cook_config)
        except ValueError as exc:
            messagebox.showwarning("无法启动", str(exc), parent=self.root)
            return
        river = self._runner.context.river
        if self._runner.config.mode in (FishingMode.FARM, FishingMode.LINE):
            river = None  # 专用巡钓直接从持竿画面启动，无底图和悬浮窗。
        if river and river.settings.calibration is None and not confirm_start(self.root, river):
            self._runner.capture.close()
            self._runner = None
            return
        try:
            self._runner.prepare_hotkeys()
        except (RuntimeError, ValueError, OSError) as exc:
            self._runner = None
            self._append_log(str(exc))
            messagebox.showwarning("检测到多开或快捷键不可用", str(exc), parent=self.root)
            return
        if win_info is not None:
            # 自动置顶激活游戏窗口，并最小化本软件避免遮挡 BitBlt 截图
            wm.activate(win_info.hwnd)
            self.root.iconify()
        if river:
            self._river_overlay = RiverOverlay(self.root, river)
            self._append_log("河鱼沿岸巡钓 · 绿箭头为地图实测，蓝箭头为移动估算")
        self._set_running_buttons(True)
        self._runner.start(blocking=False)

    def _start_demo(self) -> None:
        if self._closing or self._running or (self._runner and self._runner.is_running):
            return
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
        self._append_log("离线练习已开始，不会操作游戏。")
        self._runner.start(blocking=False)

    def _stop_session(self) -> None:
        self._close_river_overlay()
        if self._runner is not None:
            self._runner.stop()
            if self._runner.is_running:
                self.stat_state.set("等待任务停止")
                return
            self._runner = None
        self._set_running_buttons(False)
        self.stat_state.set("已停止")
        if self.root.state() == "iconic":
            self.root.deiconify()

    def _grab_for_calibrator(self) -> np.ndarray | None:
        if self._last_raw_frame is not None:
            return self._last_raw_frame
        wm = WindowManager(self.config.window)
        cap = Win32WindowCapture(wm, mode=self.var_capture.get())
        frame = cap.grab()
        cap.close()
        return frame.image if frame is not None else None

    def _close_river_overlay(self):
        if self._river_overlay:
            self._river_overlay.destroy()
            self._river_overlay = None

    def _open_route_editor(self, river=False) -> None:
        def _after_route_saved(rel_path: str) -> None:
            routes = list_routes(self.project_root) or [rel_path]
            self._combo_route.set_options(route_names(routes))
            self.var_route.set(rel_path)
            if editor.river:
                self.var_mode_label.set(MODE_TO_LABEL[FishingMode.ROUTE.value])
            self._append_log(f"已切换路线  {route_names([rel_path])[rel_path]}")

        editor = RouteEditorWindow(
            self.root,
            self._build_runtime_config(),
            on_route_saved=_after_route_saved,
            project_root=self.project_root,
        )
        if river:
            editor.after_idle(editor.new_river)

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
        if self._closing:
            return
        try:
            latest_preview = self._latest_preview.get_nowait()
        except queue.Empty:
            latest_preview = None
        for _ in range(30):
            try:
                ev = self._ui_queue.get_nowait()
            except queue.Empty:
                break

            if ev.topic == "log":
                self._append_log(str(ev.payload.get("message", "")))
            elif ev.topic == "hotkey_warning":
                self._append_log(f"⚠ {ev.payload['key']} 被占用，无法手动抓图。暂停、停止仍可用。")
            elif ev.topic == "cook_progress":
                if self._showing_cook:
                    p = ev.payload
                    self.stat_state.set(p["state"])
                    self.stat_catches.set(str(p["completed_batches"]))
                    self.stat_casts.set(str(p["high_grade_batches"]))
                    self.stat_nav.set(p["dish"])
            elif ev.topic == "stats":
                if self._showing_cook:
                    continue
                p = ev.payload
                name = str(p.get("current_state", "IDLE")).split("/")[-1]
                if name != "PAUSED" and not self._paused:
                    self.stat_state.set(STATES.get(name, "运行中"))
                self.stat_catches.set(f"{p.get('catches', 0)} 条 · 金边 {p.get('gold_catches', 0)}")
                spots = p.get("spots_visited", 0)
                wp = p.get("waypoints_reached", 0)
                if self._runner and self._runner.config.mode == FishingMode.FARM:
                    self.stat_nav.set(f"过角 {wp} · 脱困 {p.get('unstuck_recoveries', 0)}")
                elif self._runner and self._runner.config.mode == FishingMode.LINE:
                    self.stat_nav.set(f"{p.get('current_waypoint') or '找白线'} · 折返 {wp}")
                elif self._runner and self._runner.context.river:
                    self.stat_nav.set(f"岸线 {p.get('current_waypoint') or '定位中'} · 发现鱼 {spots} 次")
                elif self._runner and self._runner.config.mode == FishingMode.PATROL:
                    direction = self._runner.context.coastline_navigator.direction
                    self.stat_nav.set(("面海向右" if direction == "clockwise" else "面海向左") +
                                      f" · 脱困 {p.get('unstuck_recoveries', 0)}")
                elif self._runner and self._runner.config.mode == FishingMode.FIXED:
                    self.stat_nav.set("原地钓鱼")
                elif self._runner and self._runner.config.mode == FishingMode.HOOK_ONLY:
                    self.stat_nav.set("仅辅助拉钩")
                else:
                    self.stat_nav.set(f"已到 {spots} 个钓点 · {wp} 个路点")
                self.stat_rate.set(f"每小时 {p.get('catches_per_hour', 0.0):.1f} 条")
                self.stat_casts.set(str(p.get("casts", 0)))
                zone = str(p.get("last_zone", "safe")).lower()
                self.stat_tension.set(ZONES.get(zone,"等待咬钩") if zone != "safe" or name == "REELING" else "等待收线")
            elif ev.topic == "session_ended":
                if ev.payload.get("runner") is not self._runner:
                    continue
                self._runner = None
                self._close_river_overlay()
                self._set_running_buttons(False)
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

        if self._river_overlay and self._runner:
            try:
                self._river_overlay.update(self._runner)
            except Exception as exc:
                self._close_river_overlay()
                self._append_log(f"悬浮小地图显示失败，{exc}")
        self._sync_pause()
        self.root.after(30, self._drain_events)

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._close_deadline = time.monotonic() + 6.
        if self._runner is not None:
            self._runner.emergency_stop()
        self._close_river_overlay()
        self.root.withdraw()
        self._finish_close()

    def _finish_close(self) -> None:
        # 首次加载 OCR、关闭截图设备以及最后一张样本存档均可能耗时。
        # 保持 Tk 事件循环可用，且不因外部窗口无响应而无限等待。
        if self._runner is not None and self._runner.is_running:
            if time.monotonic() < self._close_deadline:
                self.root.after(50, self._finish_close)
                return
            logging.getLogger("petit_fish.gui").warning("关闭等待超时，已停止输入，最后的存档可能未写完")
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
