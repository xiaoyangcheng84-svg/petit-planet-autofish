"""BGI 风格《星布谷地》自动钓鱼桌面控制台 GUI。

集成：
- 实时画面 + 识别框/张力遥测预览面板
- MAA Profile / 钓鱼模式 / 鱼影筛选策略热切换
- 红线张力阈值与抛竿模式实时配置
- 一键启动真实游戏挂机 或 离线仿真演练（无需打开游戏即可体验完整闭环）
- 交互式 ROI/HSV/模板校准器入口 & 游戏透明悬浮 Overlay 开关
- 实时结构化日志输出与渔获效率统计面板
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import queue
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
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
from petit_fish.core.types import FishTargetFilter, FishingMode
from petit_fish.fishing.runner import FishingSessionRunner, create_simulator_runner
from petit_fish.gui.calibrator import InteractiveCalibratorWindow
from petit_fish.gui.overlay import TransparentOverlayWindow
from petit_fish.gui.route_editor import RouteEditorWindow
from petit_fish.navigation.schema import list_routes
from petit_fish.platform.capture import Win32WindowCapture
from petit_fish.platform.dpi import enable_dpi_awareness
from petit_fish.platform.window import WindowManager, is_current_process_admin
from petit_fish.simulator.mock_game import MockPetitPlanetEnv


MODE_LABELS: list[tuple[str, str]] = [
    ("海岸自动寻路钓鱼（实机推荐）", FishingMode.PATROL.value),
    ("远航星多钓点路线寻路钓鱼", FishingMode.ROUTE.value),
    ("仅执行路线自动寻路跑图", FishingMode.NAV_ONLY.value),
    ("原地定点自动钓鱼（不移动）", FishingMode.FIXED.value),
]
LABEL_TO_MODE = {label: val for label, val in MODE_LABELS}
MODE_TO_LABEL = {val: label for label, val in MODE_LABELS}


class AutoFishGUI:
    """现代化暗色系自动钓鱼主控制台。"""

    def __init__(self, initial_profile: str | None = None, project_root: Path | None = None) -> None:
        enable_dpi_awareness()
        self.project_root = project_root or get_project_root()
        self.config = load_config(profile_override=initial_profile, root=self.project_root)

        self.root = tk.Tk()
        self.root.title(f"Petit Planet AutoFish v{__version__} — 星布谷地视觉自动钓鱼 (MAA + BGI 架构)")
        self.root.geometry(f"{min(1536,self.root.winfo_screenwidth()-50)}x{min(990,self.root.winfo_screenheight()-100)}")
        self.root.minsize(1060, 680)
        self.root.configure(bg="#111620")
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

        self.stat_state = tk.StringVar(value="IDLE")
        self.stat_catches = tk.StringVar(value="0 (金边 0)")
        self.stat_nav = tk.StringVar(value="未启航")
        self.stat_rate = tk.StringVar(value="0.0 /h")
        self.stat_casts = tk.StringVar(value="0")
        self.stat_tension = tk.StringVar(value="0% [SAFE]")
        self.var_window_status = tk.StringVar(value="尚未检测游戏窗口")

        self.event_bus.subscribe("*", self._enqueue_event)
        self._build_layout()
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

    def _build_layout(self) -> None:
        # 顶栏
        header = tk.Frame(self.root, bg="#182030", padx=14, pady=10)
        header.pack(fill="x")

        tk.Label(
            header,
            text="PETIT PLANET AUTOFISH",
            bg="#182030",
            fg="#62c5ff",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")
        tk.Label(
            header,
            text=f"  沿岸巡钓 v{__version__}",
            bg="#182030",
            fg="#95abc8",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(6, 16))

        tk.Label(header, textvariable=self.var_window_status, bg="#182030", fg="#5ae09d", font=("Microsoft YaHei UI", 9)).pack(side="left")

        toolbar = tk.Frame(self.root, bg="#182030", padx=12, pady=5)
        toolbar.pack(fill="x")
        tk.Button(toolbar, text="打开目录", command=self._open_data_dir, bg="#26344b", fg="white", relief="flat", padx=9).pack(side="right", padx=3)
        tk.Button(toolbar, text="环境自检", command=self._show_doctor_dialog, bg="#26344b", fg="white", relief="flat", padx=9).pack(side="right", padx=3)
        tk.Button(toolbar, text="检测窗口", command=self._refresh_window_status, bg="#26344b", fg="white", relief="flat", padx=9).pack(side="right", padx=3)
        tk.Button(toolbar, text="悬浮叠加框 (F7)", command=self._overlay.toggle, bg="#26344b", fg="white", relief="flat", padx=9).pack(side="right", padx=3)
        tk.Button(toolbar, text="路线管理/编辑", command=self._open_route_editor, bg="#1e6f8c", fg="white", relief="flat", padx=11).pack(side="right", padx=3)
        tk.Button(toolbar, text="交互校准器", command=self._open_calibrator, bg="#324c78", fg="white", relief="flat", padx=11).pack(side="right", padx=3)

        # 主体分栏
        main = tk.Frame(self.root, bg="#111620")
        main.pack(fill="both", expand=True, padx=10, pady=8)

        # 左侧参数与启动控制（内置滚轮滚动容器，150%/175% 高 DPI 下绝不遮挡寻路与参数项）
        sidebar_outer = tk.Frame(main, width=420, bg="#182030")
        sidebar_outer.pack(side="left", fill="y")
        sidebar_outer.pack_propagate(False)

        sb_canvas = tk.Canvas(sidebar_outer, bg="#182030", highlightthickness=0, bd=0)
        sb_scroll = ttk.Scrollbar(sidebar_outer, orient="vertical", command=sb_canvas.yview)
        sidebar = tk.Frame(sb_canvas, bg="#182030", padx=12, pady=10)
        sidebar.bind("<Configure>", lambda _e: sb_canvas.configure(scrollregion=sb_canvas.bbox("all")))
        sb_win = sb_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sb_canvas.bind("<Configure>", lambda e: sb_canvas.itemconfigure(sb_win, width=e.width))
        sb_canvas.configure(yscrollcommand=sb_scroll.set)
        sb_scroll.pack(side="right", fill="y")
        sb_canvas.pack(side="left", fill="both", expand=True)
        sb_canvas.bind_all(
            "<MouseWheel>",
            lambda e: sb_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
            if e.widget is sb_canvas or str(e.widget).startswith(str(sidebar))
            else None,
        )

        self._section_title(sidebar, "运行与自动寻路控制")
        btn_row = tk.Frame(sidebar, bg="#182030")
        btn_row.pack(fill="x", pady=(4, 6))
        self._btn_start = tk.Button(
            btn_row,
            text="启动寻路钓鱼",
            command=self._start_live,
            bg="#189c63",
            fg="white",
            relief="flat",
            font=("Microsoft YaHei UI", 10, "bold"),
            pady=7,
        )
        self._btn_start.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self._btn_stop = tk.Button(
            btn_row,
            text="急停 (F10)",
            command=self._stop_session,
            bg="#cc3b4c",
            fg="white",
            relief="flat",
            font=("Microsoft YaHei UI", 10, "bold"),
            pady=7,
            state="disabled",
        )
        self._btn_stop.pack(side="right", fill="x", expand=True, padx=(4, 0))

        nav_row = tk.Frame(sidebar, bg="#182030")
        nav_row.pack(fill="x", pady=(0, 8))
        self._btn_demo = tk.Button(
            nav_row,
            text="离线仿真演练",
            command=self._start_demo,
            bg="#2b64d6",
            fg="white",
            relief="flat",
            pady=6,
        )
        self._btn_demo.pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(
            nav_row,
            text="远航星寻路地图",
            command=self._open_route_editor,
            bg="#1e6f8c",
            fg="white",
            relief="flat",
            pady=6,
        ).pack(side="right", fill="x", expand=True, padx=(4, 0))

        self._section_title(sidebar, "自动寻路模式与场景预设")
        self._labeled_combo(sidebar, "沿岸方向", self.var_direction, ["面海向右", "面海向左"], width=18)
        self._labeled_combo(sidebar, "运行模式", self.var_mode_label, [lbl for lbl, _ in MODE_LABELS], width=22)
        profiles = list_profiles(self.project_root) or ["default_1080p"]
        self._combo_profile = self._labeled_combo(sidebar, "场景预设 Profile", self.var_profile, profiles, width=18)
        self._combo_profile.bind("<<ComboboxSelected>>", lambda _e: self._reload_profile())
        routes = list_routes(self.project_root) or [self.config.navigation.route_path]
        self._combo_route = self._labeled_combo(sidebar, "自动寻路路线", self.var_route, routes, width=22)
        self._labeled_combo(sidebar, "寻路定位模式", self.var_localizer, ["auto", "map_match", "odometry", "beacon"], width=18)
        self._labeled_combo(sidebar, "鱼影筛选策略", self.var_filter, [f.value for f in FishTargetFilter], width=18)
        self._labeled_combo(sidebar, "截屏后端", self.var_capture, ["auto", "print_window", "bitblt", "dxgi"], width=18)
        self._labeled_combo(sidebar, "输入后端", self.var_input, ["send_input", "post_message"], width=18)

        self._section_title(sidebar, "白黄线长按 · 仅红线短按")
        self._labeled_scale(sidebar, "抛竿拖动灵敏度", self.var_drag_gain, 0.10, 1.5)
        self._labeled_scale(sidebar, "仿真警戒阈值", self.var_warn_enter, 0.15, 0.55)
        self._labeled_scale(sidebar, "仿真泄力阈值", self.var_danger_enter, 0.35, 0.85)

        row_lim = tk.Frame(sidebar, bg="#182030")
        row_lim.pack(fill="x", pady=4)
        tk.Label(row_lim, text="最大钓获数 (0=无限):", bg="#182030", fg="#c6d5eb").pack(side="left")
        tk.Spinbox(row_lim, from_=0, to=9999, textvariable=self.var_max_catches, width=7, bg="#0f1520", fg="white").pack(side="right")

        for text, var in [
            ("仿真使用力度条（实机拖动瞄准）", self.var_use_power_bar),
            ("启用 RapidOCR 识别结算弹窗", self.var_enable_ocr),
            ("低体力自动按 Z 吃食物", self.var_auto_eat),
            ("自动领取月卡 / 季卡每日奖励", self.var_auto_claim),
        ]:
            tk.Checkbutton(
                sidebar,
                text=text,
                variable=var,
                bg="#182030",
                fg="#dce7f8",
                selectcolor="#26344b",
                activebackground="#182030",
            ).pack(anchor="w", pady=1)

        tk.Label(
            sidebar,
            text="请先关地图，在岸边持竿面海\nF9 暂停或恢复  |  F10 急停\nF8 截图  |  F7 悬浮调试框",
            bg="#121824",
            fg="#8ba4c7",
            justify="left",
            padx=8,
            pady=6,
        ).pack(fill="x", side="bottom", pady=(8, 0))

        # 右侧：统计卡片 + 实时识别画面 + 日志
        right = tk.Frame(main, bg="#111620")
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))

        stats_bar = tk.Frame(right, bg="#182030", padx=10, pady=8)
        stats_bar.pack(fill="x")
        for i, (title, var, color) in enumerate([
            ("当前状态", self.stat_state, "#62c5ff"),
            ("累计渔获", self.stat_catches, "#49e295"),
            ("巡逻方向 / 路点", self.stat_nav, "#7ae5ff"),
            ("预计效率", self.stat_rate, "#ffd15c"),
            ("抛竿次数", self.stat_casts, "#d5e3f7"),
            ("鱼线状态", self.stat_tension, "#ff9e5e"),
        ]):
            card = tk.Frame(stats_bar, bg="#111722", padx=10, pady=5)
            stats_bar.columnconfigure(i%3, weight=1, uniform="stat")
            card.grid(row=i//3, column=i%3, sticky="ew", padx=3, pady=2)
            tk.Label(card, text=title, bg="#111722", fg="#8399b8", font=("Microsoft YaHei UI", 8)).pack(anchor="w")
            tk.Label(card, textvariable=var, bg="#111722", fg=color, font=("Consolas", 11, "bold")).pack(anchor="w")

        # 实时视觉预览
        preview_frame = tk.Frame(right, bg="#0b0f16", bd=1, relief="solid")
        preview_frame.pack(fill="both", expand=True, pady=(8, 8))
        self._preview_label = tk.Label(
            preview_frame,
            text="在海边装备鱼竿，关闭地图，面向海面\n选择沿岸方向，点击「启动寻路钓鱼」\n\nF9 暂停或继续    ·    F10 停止",
            bg="#0b0f16",
            fg="#798ea8",
            font=("Microsoft YaHei UI", 11),
        )
        self._preview_label.pack(fill="both", expand=True)

        # 日志面板
        log_frame = tk.Frame(right, bg="#182030", height=180)
        log_frame.pack(fill="x")
        log_frame.pack_propagate(False)
        self._log_box = scrolledtext.ScrolledText(
            log_frame,
            bg="#0d121b",
            fg="#cedbf0",
            font=("Consolas", 9),
            relief="flat",
            state="disabled",
        )
        self._log_box.pack(fill="both", expand=True, padx=4, pady=4)

    @staticmethod
    def _section_title(parent: tk.Misc, title: str) -> None:
        tk.Label(
            parent,
            text=title,
            bg="#182030",
            fg="#7cc4ff",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w", pady=(8, 3))

    @staticmethod
    def _labeled_combo(
        parent: tk.Misc,
        label: str,
        var: tk.StringVar,
        values: list[str],
        width: int = 18,
    ) -> ttk.Combobox:
        row = tk.Frame(parent, bg="#182030")
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, bg="#182030", fg="#c6d5eb", width=13, anchor="w").pack(side="left")
        combo = ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=width)
        combo.pack(side="right", fill="x", expand=True)
        return combo

    @staticmethod
    def _labeled_scale(parent: tk.Misc, label: str, var: tk.DoubleVar, lo: float, hi: float) -> None:
        row = tk.Frame(parent, bg="#182030")
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, bg="#182030", fg="#c6d5eb", width=13, anchor="w").pack(side="left")
        tk.Scale(
            row,
            variable=var,
            from_=lo,
            to=hi,
            resolution=0.02,
            orient="horizontal",
            bg="#182030",
            fg="#dce7f8",
            troughcolor="#0e1420",
            highlightthickness=0,
            length=150,
        ).pack(side="right")

    def _append_log(self, line: str) -> None:
        self._log_box.configure(state="normal")
        self._log_box.insert("end", line + "\n")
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
        self.var_drag_gain.set(self.config.cast.drag_gain)
        self.var_warn_enter.set(self.config.tension.warn_enter)
        self.var_danger_enter.set(self.config.tension.danger_enter)
        self._append_log(f"[GUI] 已加载场景预设: {prof}")

    def _build_runtime_config(self) -> AppConfig:
        mode = LABEL_TO_MODE.get(self.var_mode_label.get(), FishingMode.PATROL.value)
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
            "max_catches": max(0, int(self.var_max_catches.get())),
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
        admin_tag = " [管理员]" if is_admin else " [普通权限]"
        if info is None:
            self.var_window_status.set(f"未检测到《星布谷地》窗口{admin_tag}")
        else:
            self.var_window_status.set(
                f"已锁定: {info.title} ({info.process_name}) {info.client_rect.w}x{info.client_rect.h}{admin_tag}"
            )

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
        for pkg in ("cv2", "numpy", "PIL", "win32gui", "onnxruntime", "rapidocr_onnxruntime"):
            try:
                __import__(pkg)
                deps.append(f"  - {pkg}: 就绪")
            except Exception:
                deps.append(f"  - {pkg}: 不可用")
        win_desc = (
            f"{info.title} ({info.process_name}) {info.client_rect.w}x{info.client_rect.h}"
            if info
            else "未检测到（启动游戏后点击「检测窗口」）"
        )
        tip = "" if is_admin else "\n提示：若游戏以管理员权限运行，请右键本软件选择「以管理员身份运行」，防止键鼠输入被系统拦截。"
        msg = (
            f"版本: v{__version__}\n"
            f"软件目录: {self.project_root}\n"
            f"运行权限: {'管理员' if is_admin else '普通用户'}\n"
            f"当前预设: {self.var_profile.get()}\n"
            f"游戏窗口: {win_desc}\n\n"
            f"内置组件:\n" + "\n".join(deps) + tip
        )
        messagebox.showinfo("环境自检", msg, parent=self.root)

    def _set_running_buttons(self, running: bool) -> None:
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
                "当前未找到《星布谷地》(PetitPlanet.exe) 窗口。\n是否仍要启动并在后台等待游戏打开？",
                parent=self.root,
            ):
                return
        else:
            # 关键安全检测：如果游戏以管理员权限运行而本工具未提权，Windows UIPI 会静默吞掉全部点击与按键！
            if win_info.elevated and not is_current_process_admin():
                if messagebox.askyesno(
                    "需要管理员权限（否则游戏内无反应）",
                    "检测到《星布谷地》(PetitPlanet.exe) 正在以【管理员权限】运行，而本软件当前为普通权限。\n\n"
                    "受 Windows 系统安全隔离 (UIPI) 限制，普通权限下发送的抛竿/按键操作会被系统静默拦截，导致游戏里完全没反应。\n\n"
                    "是否立即以【管理员身份】重新启动本软件？",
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
        self._append_log("[GUI] 启动离线物理仿真演练模式（完整渲染水面、金边鱼影、力度条、水花咬钩与红线泄力）")
        self._runner.start(blocking=False)

    def _stop_session(self) -> None:
        if self._runner is not None:
            self._runner.stop()
            self._runner = None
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
            self._combo_route.configure(values=routes)
            self.var_route.set(rel_path)
            self._append_log(f"[GUI] 已切换自动寻路路线: {rel_path}")

        RouteEditorWindow(
            self.root,
            self._build_runtime_config(),
            on_route_saved=_after_route_saved,
            project_root=self.project_root,
        )

    def _open_calibrator(self) -> None:
        def _after_save(profile_name: str) -> None:
            profiles = list_profiles(self.project_root) or [profile_name]
            self._combo_profile.configure(values=profiles)
            self.var_profile.set(profile_name)
            self._reload_profile()

        InteractiveCalibratorWindow(
            self.root,
            self._build_runtime_config(),
            grab_live_frame=self._grab_for_calibrator,
            on_saved=_after_save,
            project_root=self.project_root,
        )

    def _update_preview_widget(self, bgr: np.ndarray) -> None:
        lw = max(320, self._preview_label.winfo_width() - 8)
        lh = max(180, self._preview_label.winfo_height() - 8)
        ih, iw = bgr.shape[:2]
        scale = min(lw / iw, lh / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._preview_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._preview_label.configure(image=self._preview_photo, text="")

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
                labels = {"IDLE":"待机", "PAUSED":"已暂停 · F9 恢复", "STOPPED":"已停止",
                          "ScanFishShadow":"扫描鱼影", "WaitForBite":"等候咬钩", "PatrolMoveAndTurn":"沿岸巡逻",
                          "HandleSettlement":"核对渔获", "RecoverRecast":"收竿重置", "WAIT_HUD":"请关地图并持竿",
                          "REELING":"收线", "CASTING":"瞄准抛竿", "SEEK_SEA":"转镜找海", "FACE_SEA":"转向海面",
                          "BLOCKED_RETURN":"受阻折返", "PIER_RETURN":"遇桥折返", "RETURN_SEA":"暂停横移，正在靠岸", "COAST_SLIDE":"贴岸慢行",
                          "CHECK_SEA":"复核海面", "RECOVER_SEA":"自动脱困对海", "WAIT_SEA":"自动重寻海面",
                          "STEP_SEA":"靠近岸边", "STEP_LAND":"后退调整", "COAST_RUN":"沿岸巡逻"}
                self.stat_state.set(labels.get(name, name))
                self.stat_catches.set(f"{p.get('catches', 0)} (金边 {p.get('gold_catches', 0)})")
                pos = p.get("player_pos", (0, 0))
                spots = p.get("spots_visited", 0)
                wp = p.get("waypoints_reached", 0)
                if self._runner and self._runner.config.mode == FishingMode.PATROL:
                    direction = self._runner.context.coastline_navigator.direction
                    self.stat_nav.set(("面海向右" if direction == "clockwise" else "面海向左") +
                                      f" · 脱困 {p.get('unstuck_recoveries', 0)}")
                else:
                    self.stat_nav.set(f"({pos[0]:.0f},{pos[1]:.0f}) 钓点{spots} 路点{wp}")
                self.stat_rate.set(f"{p.get('catches_per_hour', 0.0):.1f} /h")
                self.stat_casts.set(str(p.get("casts", 0)))
                zone = str(p.get("last_zone", "safe"))
                text = {"white":"白线 · 持续长按", "yellow":"黄线 · 持续长按", "red":"红线 · 短按防断",
                        "unknown":"信号暂失 · 保持节奏"}.get(zone, f"{float(p.get('last_tension', 0.0))*100:.0f}% [{zone.upper()}]")
                self.stat_tension.set(text)
            elif ev.topic == "preview":
                latest_preview = ev
            elif ev.topic == "toggle_overlay":
                self._overlay.toggle()
            elif ev.topic == "session_ended":
                self._set_running_buttons(False)
                if self.root.state() == "iconic":
                    self.root.deiconify()
            elif ev.topic == "error":
                self._append_log(f"[ERROR] {ev.payload.get('message')}")

        if latest_preview is not None:
            img = latest_preview.payload.get("image")
            raw = latest_preview.payload.get("raw_image")
            if isinstance(raw, np.ndarray):
                self._last_raw_frame = raw
            if isinstance(img, np.ndarray):
                self._update_preview_widget(img)
            if self._overlay.visible and self._runner is not None and self._sim_env is None:
                rect = self._runner.capture.get_client_rect()
                overlays = latest_preview.payload.get("overlays", [])
                self._overlay.update_scene(rect, overlays, status_text=f"{self.stat_state.get()} | {self.stat_tension.get()}")

        self.root.after(30, self._drain_events)

    def _on_close(self) -> None:
        self._stop_session()
        self._overlay.destroy()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
