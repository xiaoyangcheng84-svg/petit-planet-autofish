"""BGI 风格可视化自动寻路路线编辑器 & 实时小地图录点器。

功能：
- 加载全岛大地图（默认直接展示拼接好的「远航星」全岛实景图）并可视化绘制路线连线、路点编号与钓点面海朝向箭头；
- 左键点击地图添加普通路点 (path)，右键点击地图添加钓点 (fish_spot，自动计算面朝大海的 face_yaw)；
- 支持删除点、清空、保存为 assets/routes/<name>.json；
- 支持连接实时游戏窗口开启「小地图自动录点」并一键标记当前钓点。
"""

from __future__ import annotations

import math
import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from petit_fish.core.config import AppConfig, get_project_root, resolve_project_path
from petit_fish.navigation.localizer import UnifiedLocalizer
from petit_fish.navigation.recorder import RouteRecorder
from petit_fish.navigation.schema import NavigationRoute, RouteInfo, RiverSettings, Waypoint, list_routes
from petit_fish.navigation.river import ShorePath
from petit_fish.gui.river_ui import RiverCalibrationWindow
from petit_fish.platform.capture import Win32WindowCapture, create_capture
from petit_fish.platform.window import WindowManager
from petit_fish.vision.roi import imread_unicode, imwrite_unicode
from petit_fish.vision.fishing_hud import Hud, classify_hud


class RouteEditorWindow(tk.Toplevel):
    """可视化自动寻路路线编辑器窗口。"""

    TRAVEL = {"circuit": "环绕鱼塘", "return": "原路往返", "once": "单程"}
    SIDE = {"inside": "环线内侧", "outside": "环线外侧", "left": "画线左侧", "right": "画线右侧"}

    def __init__(
        self,
        master: tk.Misc,
        config: AppConfig,
        on_route_saved: Callable[[str], None] | None = None,
        project_root: Path | None = None,
    ) -> None:
        super().__init__(master)
        self.title("星布谷地  ·  岸线与路线编辑器")
        self.geometry(f"{min(self.winfo_screenwidth()-40, 1450)}x{min(self.winfo_screenheight()-100, 900)}")
        self.state("zoomed")
        self.configure(bg="#141820")

        self.config_obj = config
        self._on_route_saved = on_route_saved
        self._project_root = project_root or get_project_root()

        icon_path = resolve_project_path("assets/app_icon.ico", self._project_root)
        if icon_path.exists():
            try:
                self.iconbitmap(str(icon_path))
            except Exception:
                pass

        self._map_bgr: np.ndarray | None = None
        self._map_rel_path: str = config.navigation.map_image_path
        self._photo: ImageTk.PhotoImage | None = None
        self._scale = 1.0
        self._ox = 0
        self._oy = 0

        self._points: list[Waypoint] = []
        self.river: RiverSettings | None = None
        self._stroke = []
        self._zoom = 1.
        self._view = None
        self._drag_index = self._panning = None
        self._selected = None
        self._run = tk.BooleanVar(value=True)
        self._estimate = tk.BooleanVar(value=False)
        self._walk_rate = tk.StringVar(value="80")
        self._zoom_label = tk.StringVar(value="100%")
        self._travel = tk.StringVar()
        self._side = tk.StringVar()
        self._open_key = tk.StringVar()
        self._close_key = tk.StringVar()
        self._cal_status = tk.StringVar()
        self._recorder: RouteRecorder | None = None
        self._rec_capture: Win32WindowCapture | None = None

        self.var_route_file = tk.StringVar(value=config.navigation.route_path)
        self.var_route_name = tk.StringVar(value="custom_island_route")
        self.var_loop = tk.BooleanVar(value=True)
        self.var_spot_catches = tk.IntVar(value=2)
        self.var_status = tk.StringVar(value="左键点击地图添加路点 | 右键点击地图添加钓点（自动推算面海朝向）")

        self._build_ui()
        self._load_selected_route()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg="#1b2230", padx=10, pady=8)
        top.pack(fill="x")

        tk.Label(top, text="已有路线", bg="#1b2230", fg="#c6d5eb").pack(side="left")
        routes = list_routes(self._project_root) or [self.config_obj.navigation.route_path]
        self._combo_routes = ttk.Combobox(top, textvariable=self.var_route_file, values=routes, state="readonly", width=24)
        self._combo_routes.pack(side="left", padx=6)
        self._combo_routes.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_route())

        tk.Button(top, text="新建河鱼岸线", command=self.new_river, bg="#167966", fg="white", relief="flat", padx=10).pack(side="left", padx=4)
        tk.Button(top, text="更换底图", command=self._choose_map_image, bg="#2a3548", fg="white", relief="flat", padx=10).pack(side="left", padx=4)
        tk.Button(top, text="撤销末点", command=self._pop_point, bg="#2a3548", fg="white", relief="flat", padx=10).pack(side="left", padx=4)
        tk.Button(top, text="清空路点", command=self._clear_points, bg="#4a2b34", fg="white", relief="flat", padx=10).pack(side="left", padx=4)

        tk.Button(top, text="保存路线", command=self._save_route, bg="#199e63", fg="white", relief="flat", padx=14).pack(side="right", padx=4)

        view = tk.Frame(self, bg="#141820")
        view.pack(fill="x", padx=10, pady=(4,0))
        for label, cmd in (("－", lambda: self._zoom_at(.8)), ("＋", lambda: self._zoom_at(1.25)),
                           ("整张地图", self._fit), ("放大路线", self._fit_line), ("隐藏 / 显示侧栏", self._sidebar)):
            tk.Button(view, text=label, command=cmd, bg="#26364a", fg="white",
                      relief="flat", padx=10).pack(side="left", padx=3)
        tk.Label(view, textvariable=self._zoom_label, bg="#141820", fg="#59e4c5").pack(side="left", padx=12)
        tk.Label(view, text="滚轮缩放    右键拖图    左键拖点    Shift + 点击插点    Delete 删除    改名另存",
                 bg="#141820", fg="#b8cce8").pack(side="left", padx=6)
        body = tk.Frame(self, bg="#141820")
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # 左侧交互地图画布
        self._left = left = tk.Frame(body, bg="#0d1118", bd=1, relief="solid")

        self._canvas = tk.Canvas(left, bg="#0d1118", highlightthickness=0, cursor="crosshair")
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", lambda _e: self._redraw())
        self._canvas.bind("<Button-1>", self._start_line)
        self._canvas.bind("<B1-Motion>", self._draw_line)
        self._canvas.bind("<ButtonRelease-1>", self._end_line)
        self._canvas.bind("<MouseWheel>", lambda e: self._zoom_at(1.25 if e.delta>0 else .8, e.x, e.y))
        self._canvas.bind("<Button-3>", self._pan_start)
        self._canvas.bind("<B3-Motion>", self._pan_move)
        self._canvas.bind("<ButtonRelease-3>", self._pan_end)
        self._canvas.bind("<Delete>", self._delete_selected)

        # 右侧属性与录点栏
        self._right = right = tk.Frame(body, width=370, bg="#1b2230", padx=12, pady=10)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)
        left.pack(side="left", fill="both", expand=True)

        tk.Label(right, text="路线属性", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        r1 = tk.Frame(right, bg="#1b2230")
        r1.pack(fill="x", pady=4)
        tk.Label(r1, text="路线名", bg="#1b2230", fg="#c8d4e8").pack(side="left")
        tk.Entry(r1, textvariable=self.var_route_name, bg="#0f141d", fg="white", insertbackground="white").pack(side="right", fill="x", expand=True, padx=(8, 0))

        sidebar = right
        self._normal_panel = right = tk.Frame(sidebar, bg="#1b2230")
        self._river_panel = tk.Frame(sidebar, bg="#1b2230")
        self._build_river_panel()
        r2 = tk.Frame(right, bg="#1b2230")
        r2.pack(fill="x", pady=3)
        tk.Label(r2, text="每个钓点钓几条", bg="#1b2230", fg="#c8d4e8").pack(side="left")
        tk.Spinbox(r2, from_=1, to=20, textvariable=self.var_spot_catches, width=6, bg="#0f141d", fg="white").pack(side="right")

        tk.Checkbutton(
            right,
            text="到达终点后从头再走",
            variable=self.var_loop,
            bg="#1b2230",
            fg="#e6eefc",
            selectcolor="#26334a",
            activebackground="#1b2230",
        ).pack(anchor="w", pady=2)

        ttk.Separator(right).pack(fill="x", pady=8)
        tk.Label(right, text="跟随小地图自动记录路线", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        rec_row = tk.Frame(right, bg="#1b2230")
        rec_row.pack(fill="x", pady=4)
        self._btn_rec = tk.Button(rec_row, text="开始实时录点", command=self._toggle_record, bg="#2c6bed", fg="white", relief="flat", pady=5)
        self._btn_rec.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._btn_mark = tk.Button(rec_row, text="标记当前为钓点", command=self._mark_live_spot, bg="#c9891c", fg="white", relief="flat", pady=5, state="disabled")
        self._btn_mark.pack(side="right", fill="x", expand=True, padx=(4, 0))

        right = sidebar
        self._divider = ttk.Separator(right)
        self._divider.pack(fill="x", pady=8)
        tk.Label(right, text="路径点列表", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        self._listbox = tk.Listbox(right, bg="#0f141d", fg="#dce7f8", font=("Consolas", 9), selectbackground="#2c6bed", relief="flat")
        self._listbox.pack(fill="both", expand=True, pady=(4, 0))
        self._listbox.bind("<<ListboxSelect>>", self._select_row)
        self._listbox.bind("<Delete>", self._delete_selected)

        bottom = tk.Label(self, textvariable=self.var_status, bg="#10151f", fg="#b8cce8", anchor="w", padx=12, pady=6)
        bottom.pack(fill="x")

    def _build_river_panel(self):
        panel = self._river_panel
        def row(title):
            line = tk.Frame(panel, bg="#1b2230")
            line.pack(fill="x", pady=3)
            tk.Label(line, text=title, bg="#1b2230", fg="#dce7f8").pack(side="left")
            return line

        tk.Label(panel, text="沿岸巡钓  ·  见鱼停步", bg="#1b2230", fg="#59e4c5",
                 font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w", pady=(6, 2))
        tk.Label(panel, text="沿岸点击或拖画，绿色 1 号点是起点。\n右键线段切换高岸，右键路点可标下阶。",
                 bg="#1b2230", fg="#c8d4e8", justify="left", wraplength=316).pack(anchor="w")
        for title, var, choices in (("行走方式", self._travel, self.TRAVEL), ("水面位置", self._side, self.SIDE)):
            choice = ttk.Combobox(row(title), values=list(choices.values()), textvariable=var, width=13, state="readonly")
            choice.pack(side="right")
            choice.bind("<<ComboboxSelected>>", self._update_travel)
        tk.Checkbutton(panel, text="长直岸自动跑，拐角慢走", variable=self._run, bg="#1b2230",
                       selectcolor="#26334a", fg="#e6eefc", activebackground="#1b2230").pack(anchor="w")
        pace = tk.Frame(panel, bg="#1b2230")
        pace.pack(fill="x", pady=3)
        tk.Checkbutton(pace, text="不开图 · 走速", variable=self._estimate, command=self._pace_changed,
                       bg="#1b2230", selectcolor="#26334a", fg="#e6eefc", activebackground="#1b2230").pack(side="left")
        self._rate_entry = tk.Entry(pace, textvariable=self._walk_rate, width=6)
        self._rate_entry.pack(side="left", padx=4)
        tk.Label(pace,text="原图像素/秒",bg="#1b2230",fg="#dce7f8").pack(side="left")
        keys = row("开图键")
        for title, var in (("", self._open_key), ("关图键", self._close_key)):
            if title:
                tk.Label(keys, text=title, bg="#1b2230", fg="#dce7f8").pack(side="left", padx=(12, 0))
            tk.Entry(keys, textvariable=var, width=5).pack(side="left", padx=5)
        tk.Label(panel, textvariable=self._cal_status, bg="#1b2230", fg="#ffce82",
                 anchor="w").pack(fill="x", pady=4)
        tk.Button(panel, text="选中路点 · 标记 / 取消下台阶", command=self._toggle_jump,
                  bg="#237465", fg="white", relief="flat", pady=4).pack(fill="x")
        options = tk.Menubutton(panel, text="更多设置  ▾", bg="#2a3548", fg="white", relief="flat")
        menu = tk.Menu(options, tearoff=False)
        menu.add_command(label="恢复 1 号起点自动定位", command=self._reset_cal)
        menu.add_command(label="高级 · 实机地图手动校准", command=self._capture_map)
        menu.add_command(label="高级 · 使用截图手动校准", command=self._calibrate_file)
        options.configure(menu=menu)
        options.pack(fill="x", pady=4)

    def _reset_cal(self):
        self.river.calibration = None
        self._estimate.set(False)
        self._pace_changed()

    def _pace_changed(self):
        manual = self._estimate.get()
        self._rate_entry.configure(state="normal" if manual else "disabled")
        if manual:
            self._cal_status.set("按起点估算，可能漂移。走过头请调高走速")
        elif self.river and self.river.calibration:
            self._cal_status.set("使用手动校准")
        else:
            self._cal_status.set("站在 1 号点，确认后自动定位")

    def _show_mode(self, settings):
        self.river = settings
        self._stroke = []
        self._normal_panel.pack_forget()
        self._river_panel.pack_forget()
        if settings:
            self._run.set(settings.auto_run)
            self._travel.set(self.TRAVEL[settings.travel])
            self._side.set(self.SIDE[settings.water_side])
            self._open_key.set(settings.map_key)
            self._close_key.set(settings.close_key)
            self._estimate.set(settings.walk_px_s is not None and settings.calibration is None)
            self._walk_rate.set(f"{settings.walk_px_s or 80:g}")
            self._pace_changed()
        panel = self._river_panel if settings else self._normal_panel
        panel.pack(fill="x", before=self._divider)

    def _update_travel(self, _e):
        if self._travel.get() != self.TRAVEL["circuit"] and self._side.get() in (self.SIDE["inside"],self.SIDE["outside"]):
            self._side.set(self.SIDE["left"])
            self.var_status.set("请按画线方向，确认水面位于左手边还是右手边。")
        self._redraw()

    def _settings(self):
        data = self.river.model_dump()
        data["walk_px_s"] = None
        if self._estimate.get():
            try:
                rate = float(self._walk_rate.get())
                if not 5 <= rate <= 2000:
                    raise ValueError
            except ValueError:
                raise ValueError("走速需填写 5 到 2000 之间的数字，单位为原图像素/秒。") from None
            data.update(walk_px_s=rate, calibration=None)
        data.update(auto_run=self._run.get(), travel=next(k for k, v in self.TRAVEL.items() if self._travel.get() == v),
                    water_side=next(k for k, v in self.SIDE.items() if self._side.get() == v),
                    map_key=self._open_key.get().strip().lower(), close_key=self._close_key.get().strip().lower())
        try:
            return RiverSettings.model_validate(data)
        except ValueError:
            raise ValueError("请检查开关键，支持单个字母、数字、Tab、F1–F6、F11、F12，关闭可用 Esc。") from None

    def _capture_map(self):
        wm = WindowManager(self.config_obj.window)
        info = wm.find_game_window(force_refresh=True)
        if info is None:
            messagebox.showwarning("未找到游戏", "请打开游戏大地图，或改用完整截图校准。", parent=self)
            return
        self.var_status.set("请切回游戏并打开大地图，3 秒后取景。")
        wm.activate(info.hwnd)
        def capture():
            cap = create_capture(self.config_obj.capture, wm, info.hwnd)
            try:
                frame = cap.grab()
            finally:
                cap.close()
            self.lift()
            self.focus_force()
            if frame is None or classify_hud(frame) != Hud.MAP:
                messagebox.showwarning("未识别大地图", "请先打开游戏大地图，确认界面无遮挡和运行权限。也可使用完整截图。", parent=self)
                return
            self._calibrate(frame.image)
        self.after(3000, capture)

    def _calibrate_file(self):
        path = filedialog.askopenfilename(parent=self, title="打开含玩家箭头的完整游戏大地图截图",
                                          filetypes=[("图片", "*.png;*.jpg;*.jpeg")])
        if path:
            self._calibrate(imread_unicode(path))

    def _calibrate(self, image):
        if image is None or self._map_bgr is None or self.river is None:
            messagebox.showwarning("图片无效", "请先导入渔场截图。", parent=self)
            return
        try:
            settings = self._settings()
        except ValueError as exc:
            messagebox.showwarning("按键设置", str(exc), parent=self)
            return
        settings.walk_px_s = None
        RiverCalibrationWindow(self, image, self._map_bgr, self._points, settings, self._show_mode)

    def _start_line(self, event):
        self._canvas.focus_set()
        if not self.river:
            self._on_left_click(event)
        else:
            self._selected = self._drag_index = self._hit(event)
            self._stroke = []
            if self._drag_index is not None:
                self._redraw()
                return
            pt = self._canvas_to_world(event.x, event.y)
            if pt and event.state & 1:
                leg = self._leg_at(pt)
                if leg:
                    a, b = leg
                    i = self._points.index(a)+1
                    self._points.insert(i, Waypoint(x=pt[0], y=pt[1], move_mode="walk",
                                                     arrive_radius=b.arrive_radius, high_bank=b.high_bank))
                    self._selected = i
                    self._refresh_list()
                    self._redraw()
                return
            self._stroke = [pt] if pt else []

    def _draw_line(self, event):
        if self._drag_index is not None:
            pt = self._canvas_to_world(event.x, event.y)
            if pt:
                wp = self._points[self._drag_index]
                wp.x, wp.y = pt
                self._redraw()
            return
        if self._stroke:
            pt = self._canvas_to_world(event.x, event.y)
            if pt and math.dist(pt, self._stroke[-1])*self._scale >= 3:
                x, y = self._stroke[-1]
                self._canvas.create_line(self._ox+x*self._scale, self._oy+y*self._scale, event.x, event.y,
                                         fill="#5cd6ff", width=3)
                self._stroke.append(pt)

    def _end_line(self, event):
        if self._drag_index is not None:
            self._drag_index = None
            self._refresh_list()
            return
        if not self._stroke or not self.river:
            return
        radius = max(2., round(min(self._map_bgr.shape[:2])*.005, 1))
        simplified = cv2.approxPolyDP(np.float32(self._stroke), max(radius, 4/self._scale), False)
        self._stroke = []
        for x, y in simplified.reshape(-1, 2):
            if self._points and math.hypot(x-self._points[-1].x, y-self._points[-1].y) <= 1.5*radius:
                continue
            idx = len(self._points)+1
            self._points.append(Waypoint(id=idx, name=f"岸线-{idx}", x=float(x), y=float(y),
                                         move_mode="walk", arrive_radius=radius))
        if (len(self._points) > 3 and self._travel.get() == self.TRAVEL["circuit"]
                and math.hypot(self._points[-1].x-self._points[0].x,
                               self._points[-1].y-self._points[0].y) <= 1.5*radius):
            self._points.pop()
        self._selected = len(self._points)-1 if self._points else None
        self._refresh_list()
        self._redraw()

    def _load_map(self, rel_or_abs: str) -> None:
        self._zoom, self._view, self._selected = 1., None, None
        p = resolve_project_path(rel_or_abs, self._project_root)
        self._map_bgr = None
        if self.river and not p.is_file():
            raise ValueError("缺少河鱼路线底图，请重新导入截图。")
        if not p.exists():
            fallback = resolve_project_path("assets/maps/yuanhangxing_island.png", self._project_root)
            if fallback.exists():
                p = fallback
                rel_or_abs = "assets/maps/yuanhangxing_island.png"
        if p.exists():
            img = imread_unicode(p)
            if img is not None:
                self._map_bgr = img
                self._map_rel_path = rel_or_abs

    def _load_selected_route(self) -> None:
        path = resolve_project_path(self.var_route_file.get(), self._project_root)
        if path.exists():
            try:
                route = NavigationRoute.from_file(path)
                self._show_mode(route.info.river)
                self.var_route_name.set(route.name)
                self.var_loop.set(route.info.loop)
                self._points = list(route.positions)
                self._load_map(route.info.map_image or self.config_obj.navigation.map_image_path)
                self.var_status.set(f"已加载路线 [{route.name}]，共 {len(self._points)} 个路径点。左键加路点，右键加钓点。")
                if self.river:
                    self.var_status.set("从绿色 1 号点出发。蓝线为平岸，橙线为高岸，紫色点按空格下台阶。")
                    self.after_idle(self._fit_line)
            except Exception as exc:
                messagebox.showerror("加载失败", str(exc), parent=self)
        else:
            self._show_mode(None)
            self._load_map(self.config_obj.navigation.map_image_path)
        self._refresh_list()
        self._redraw()

    def new_river(self):
        self._choose_map_image(new=True)

    def _choose_map_image(self, new=False) -> None:
        if self._recorder and self._recorder.is_recording:
            messagebox.showwarning("请先停止录点", "录点结束后再更换底图。", parent=self)
            return
        path = filedialog.askopenfilename(
            parent=self,
            title="导入渔场俯视地图截图" if new or self.river else "选择全岛参考大地图",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg"), ("所有文件", "*.*")],
        )
        if not path:
            return
        img = imread_unicode(path)
        if img is None:
            messagebox.showerror("读取失败", f"无法打开图片: {path}", parent=self)
            return
        if new or self.river:
            self._show_mode(RiverSettings())
            self.var_route_file.set("")
            self.var_route_name.set(Path(path).stem[:28]+"_河鱼")
            self._clear_points()
            self.var_status.set("沿岸上可行走区域画线。蓝色为平岸，右键点线段切换成橙色高岸。")
        self._map_bgr = img
        self._zoom, self._view = 1., None
        try:
            self._map_rel_path = str(Path(path).resolve().relative_to(self._project_root.resolve())).replace("\\", "/")
        except Exception:
            self._map_rel_path = path
        self._redraw()

    def _refresh_list(self) -> None:
        self._listbox.delete(0, "end")
        for idx, wp in enumerate(self._points, 1):
            if self.river:
                wp.id, wp.name = idx, f"岸线-{idx}"
            tag = ("高岸" if wp.high_bank else "岸线") if self.river else ("★钓点" if wp.type == "fish_spot" else wp.type)
            if self.river and wp.action == "jump":
                tag += "·下阶"
            yaw_s = f" yaw={wp.face_yaw:.0f}°" if wp.face_yaw is not None else ""
            self._listbox.insert("end", f"{idx:02d} [{tag}] ({wp.x:.0f},{wp.y:.0f}){yaw_s} {wp.name}")

    def _sidebar(self):
        if self._right.winfo_manager():
            self._right.pack_forget()
        else:
            self._right.pack(side="right", fill="y", padx=(10,0), before=self._left)

    def _fit(self):
        self._view, self._zoom = None, 1.
        self._redraw()

    def _fit_line(self):
        if self._map_bgr is None or len(self._points) < 2:
            return self._fit()
        pts = np.float64([(p.x, p.y) for p in self._points])
        self._view = tuple((pts.min(axis=0)+pts.max(axis=0))/2)
        ih, iw = self._map_bgr.shape[:2]
        w, h = self._canvas.winfo_width(), self._canvas.winfo_height()
        dx, dy = np.maximum(np.ptp(pts, axis=0), 1.)
        self._zoom = min(20., max(1., .83*min(w/dx,h/dy)/min(w/iw,h/ih)))
        self._redraw()

    def _zoom_at(self, amount, x=None, y=None):
        if self._map_bgr is None:
            return
        cw, ch = self._canvas.winfo_width(), self._canvas.winfo_height()
        if x is None:
            x, y = cw/2, ch/2
        zoom = max(1., min(20., self._zoom*amount))
        if zoom == 1.:
            return self._fit()
        scale = self._scale*zoom/self._zoom
        self._view = ((x-self._ox)/self._scale+(cw/2-x)/scale,
                      (y-self._oy)/self._scale+(ch/2-y)/scale)
        self._zoom = zoom
        self._redraw()

    def _pan_start(self, e):
        self._panning = (e.x, e.y, self._ox, self._oy)
        self._moved = False

    def _pan_move(self, e):
        if self._panning is None or self._map_bgr is None:
            return
        x, y, ox, oy = self._panning
        if abs(x-e.x)+abs(y-e.y) < 5 and not self._moved:
            return
        self._moved = True
        h, w = self._map_bgr.shape[:2]
        self._view = (min(w,max(0,(self._canvas.winfo_width()/2-ox+x-e.x)/self._scale)),
                      min(h,max(0,(self._canvas.winfo_height()/2-oy+y-e.y)/self._scale)))
        self._redraw()

    def _pan_end(self, e):
        self._panning = None
        if not self._moved:
            self._on_right_click(e)

    def _hit(self, e):
        distances = [(math.hypot(self._ox+p.x*self._scale-e.x, self._oy+p.y*self._scale-e.y), i)
                     for i,p in enumerate(self._points)]
        d, i = min(distances, default=(100,None))
        return i if d <= 14 else None

    def _select_row(self, _e):
        if self.river and self._listbox.curselection():
            self._selected = self._listbox.curselection()[0]
            p = self._points[self._selected]
            self._view = p.x, p.y
            self._redraw()

    def _point_menu(self, e, idx):
        self._selected = idx
        self._redraw()
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="取消下台阶" if self._points[idx].action=="jump" else "下台阶 · 按一次空格",
                         command=self._toggle_jump)
        if self._travel.get() == self.TRAVEL["circuit"]:
            menu.add_command(label="从这里出发", command=self._set_start)
        menu.add_command(label="删除这个点", command=self._delete_selected)
        menu.tk_popup(e.x_root, e.y_root)

    def _toggle_jump(self):
        if self._selected is None:
            self.var_status.set("请先点选需要下台阶的路点。")
            return
        p = self._points[self._selected]
        p.action = "" if p.action == "jump" else "jump"
        self._refresh_list()
        self._redraw()

    def _set_start(self):
        i = self._selected
        self._points = self._points[i:]+self._points[:i]
        self._selected = 0
        self.river.calibration = None
        self._pace_changed()
        self._refresh_list()
        self._redraw()

    def _delete_selected(self, _e=None):
        if self.river and self._selected is not None:
            self._points.pop(self._selected)
            self._selected = None
            self._refresh_list()
            self._redraw()

    def _redraw(self) -> None:
        self._canvas.delete("all")
        cw = max(100, self._canvas.winfo_width())
        ch = max(100, self._canvas.winfo_height())
        if self._map_bgr is None:
            self._canvas.create_text(cw // 2, ch // 2, text="请先加载大地图图片", fill="#8399b8", font=("Microsoft YaHei UI", 12))
            return

        ih, iw = self._map_bgr.shape[:2]
        scale = min(cw / iw, ch / ih)*self._zoom
        self._zoom_label.set(f"{self._zoom:.0%}")
        vx, vy = self._view or (iw/2, ih/2)
        ox = round(cw/2-vx*scale)
        oy = round(ch/2-vy*scale)
        self._scale, self._ox, self._oy = scale, ox, oy

        # 始终只渲染可见视口，放大时不分配整张超大位图。
        key = (id(self._map_bgr), scale, ox, oy, cw, ch)
        if getattr(self, "_render_key", None) != key:
            view = cv2.warpAffine(self._map_bgr, np.float32([[scale,0,ox],[0,scale,oy]]),
                                  (cw,ch), borderValue=(24,17,13))
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            self._render_key = key
        self._canvas.create_image(0, 0, image=self._photo, anchor="nw")

        # 绘制路径连线
        if len(self._points) >= 2:
            for i in range(len(self._points) - 1):
                p1, p2 = self._points[i], self._points[i + 1]
                self._canvas.create_line(
                    ox + p1.x * scale,
                    oy + p1.y * scale,
                    ox + p2.x * scale,
                    oy + p2.y * scale,
                    fill="#ff9a3c" if self.river and p2.high_bank else "#5cd6ff",
                    width=3,
                    arrow="last",
                )
            if (self._travel.get() == self.TRAVEL["circuit"] if self.river else self.var_loop.get()) and len(self._points) >= 3:
                p1, p2 = self._points[-1], self._points[0]
                self._canvas.create_line(
                    ox + p1.x * scale,
                    oy + p1.y * scale,
                    ox + p2.x * scale,
                    oy + p2.y * scale,
                    fill="#ff9a3c" if self.river and p2.high_bank else "#5cd6ff",
                    width=2,
                    dash=(5, 4),
                    arrow="last",
                )

        # 绘制各路点圆标与钓点面海朝向箭头
        for idx, wp in enumerate(self._points, 1):
            px = ox + wp.x * scale
            py = oy + wp.y * scale
            is_spot = wp.type == "fish_spot"
            r = 11 if is_spot else 8
            fill = "#ffc83d" if is_spot else "#3d9cff"
            if self.river:
                r = 15 if idx == 1 else 11
                fill = "#5feac2" if idx == 1 else "#72cfff"
                if wp.action == "jump":
                    fill = "#d8a0ff"
                if self._selected == idx-1:
                    self._canvas.create_oval(px-r-3, py-r-3, px+r+3, py+r+3, outline="#ffda57", width=3)
                if idx == 1 or wp.action == "jump":
                    label = ("起点" if idx == 1 else "") + (" 下阶" if wp.action == "jump" else "")
                    self._canvas.create_rectangle(px-42,py-r-30,px+42,py-r-3,fill="#10151f",outline=fill)
                    self._canvas.create_text(px,py-r-17,text=label,fill=fill)
            self._canvas.create_oval(px - r, py - r, px + r, py + r, fill=fill, outline="#10151f", width=2)
            self._canvas.create_text(px, py, text=str(idx), fill="#10151f", font=("Consolas", 8, "bold"))
            if wp.face_yaw is not None:
                rad = math.radians(wp.face_yaw)
                ax = px + math.cos(rad) * 26
                ay = py + math.sin(rad) * 26
                self._canvas.create_line(px, py, ax, ay, fill="#ff667a", width=3, arrow="last")

    def _canvas_to_world(self, cx: int, cy: int) -> tuple[float, float] | None:
        if self._map_bgr is None or self._scale <= 0:
            return None
        ih, iw = self._map_bgr.shape[:2]
        wx = (cx - self._ox) / self._scale
        wy = (cy - self._oy) / self._scale
        if wx < 0 or wy < 0 or wx >= iw or wy >= ih:
            return None
        return round(wx, 1), round(wy, 1)

    def _on_left_click(self, event: tk.Event) -> None:
        pt = self._canvas_to_world(event.x, event.y)
        if pt is None:
            return
        idx = len(self._points) + 1
        self._points.append(Waypoint(id=idx, name=f"路点-{idx}", x=pt[0], y=pt[1], type="path", arrive_radius=24.0))
        self._refresh_list()
        self._redraw()

    def _leg_at(self, pt):
        ends = self._points[1:]
        if len(self._points) >= 3 and self._travel.get() == self.TRAVEL["circuit"]:
            ends += self._points[:1]
        pos = Waypoint(x=pt[0], y=pt[1])
        legs = [(a,b) for a,b in zip(self._points, ends) if (a.x,a.y) != (b.x,b.y)]
        if legs:
            leg = min(legs, key=lambda pair: ShorePath.distance(pos, pair))
            if ShorePath.distance(pos, leg)*self._scale <= 15:
                return leg
        return None

    def _on_right_click(self, event: tk.Event) -> None:
        pt = self._canvas_to_world(event.x, event.y)
        if pt is None or self._map_bgr is None:
            return
        if self.river:
            point_index = self._hit(event)
            if point_index is not None:
                self._point_menu(event, point_index)
                return
            leg = self._leg_at(pt)
            if leg:
                leg[1].high_bank = not leg[1].high_bank
                self._refresh_list()
                self._redraw()
            return
        # 自动按离岛屿中心向外方向推算面朝大海的 face_yaw
        ih, iw = self._map_bgr.shape[:2]
        outward_yaw = round(math.degrees(math.atan2(pt[1] - ih / 2.0, pt[0] - iw / 2.0)), 1)
        idx = len(self._points) + 1
        self._points.append(
            Waypoint(
                id=idx,
                name=f"钓点-{idx}",
                x=pt[0],
                y=pt[1],
                type="fish_spot",
                action="fish",
                face_yaw=outward_yaw,
                max_catches=max(1, int(self.var_spot_catches.get())),
                arrive_radius=22.0,
            )
        )
        self._refresh_list()
        self._redraw()

    def _pop_point(self) -> None:
        self._selected = None
        if self._points:
            self._points.pop()
            self._refresh_list()
            self._redraw()

    def _clear_points(self) -> None:
        self._selected = None
        self._points.clear()
        self._refresh_list()
        self._redraw()

    def _toggle_record(self) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            pts = self._recorder.stop()
            if self._rec_capture is not None:
                self._rec_capture.close()
                self._rec_capture = None
            self._points = pts
            self._btn_rec.configure(text="开始实时录点", bg="#2c6bed")
            self._btn_mark.configure(state="disabled")
            self._refresh_list()
            self._redraw()
            self.var_status.set(f"录点已结束，共记录 {len(self._points)} 个路径点，请点击「保存路线」。")
            return

        wm = WindowManager(self.config_obj.window)
        if wm.find_game_window(force_refresh=True) is None:
            messagebox.showwarning("未找到游戏窗口", "实时录点需要检测到《星布谷地》游戏窗口；无游戏时可直接用鼠标在左侧地图打点。", parent=self)
            return

        self._rec_capture = Win32WindowCapture(wm, mode=self.config_obj.capture.backend)
        localizer = UnifiedLocalizer(self.config_obj.navigation, map_image=self._map_bgr, project_root=self._project_root)

        def _on_added(wp: Waypoint, _pose: object) -> None:
            self.after(0, lambda: self._sync_recorded_point(wp))

        self._recorder = RouteRecorder(self._rec_capture, localizer, sample_distance=48.0, on_point_added=_on_added)
        self._points.clear()
        self._recorder.start(clear_existing=True)
        self._btn_rec.configure(text="停止录点", bg="#cc3b4c")
        self._btn_mark.configure(state="normal")
        self.var_status.set("正在按小地图位置记录路线。 跑到水边时可点击「标记当前为钓点」。")

    def _sync_recorded_point(self, wp: Waypoint) -> None:
        self._points.append(wp)
        self._refresh_list()
        self._redraw()

    def _mark_live_spot(self) -> None:
        if self._recorder is None:
            return
        wp = self._recorder.mark_fish_spot(max_catches=max(1, int(self.var_spot_catches.get())))
        if wp is None:
            self.var_status.set("未能获取当前小地图定位，无法标记钓点。")

    def _save_route(self) -> None:
        if not self._points:
            messagebox.showwarning("提示", "路径点为空，请先在地图上点击添加路点或钓点。", parent=self)
            return
        name = self.var_route_name.get().strip() or "custom_island_route"
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        rel_path = f"assets/routes/{safe_name}.json"
        out_path = resolve_project_path(rel_path, self._project_root)
        river = None
        if self.river:
            if self._map_bgr is None:
                messagebox.showwarning("底图丢失", "请重新导入地图截图。", parent=self)
                return
            try:
                river = self._settings()
            except ValueError as exc:
                messagebox.showwarning("按键设置", str(exc), parent=self)
                return
            if out_path.exists() and not messagebox.askyesno("同名路线", f"确认更新已有路线「{name}」？", parent=self):
                return
            digest = hashlib.sha256(self._map_bgr.tobytes()).hexdigest()[:20]
            self._map_rel_path = f"assets/maps/river/{digest}.png"
        pts = [wp.model_copy(update={"id": i + 1}) for i, wp in enumerate(self._points)]
        route = NavigationRoute(
            name=safe_name,
            info=RouteInfo(
                description=f"可视化路线编辑器保存 ({len(pts)} 个路径点)",
                map_image=self._map_rel_path,
                loop=river.travel != "once" if river else bool(self.var_loop.get()),
                map_name="river" if river else "sim_coast_map",
                river=river,
            ),
            positions=pts,
        )
        try:
            if river:
                ShorePath(route)
                dest = self._project_root / self._map_rel_path
                if not dest.exists() and not imwrite_unicode(dest, self._map_bgr):
                    raise ValueError("无法写入河鱼底图。")
            route.to_file(out_path)
        except (ValueError, OSError, cv2.error) as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)
            return
        self._combo_routes.configure(values=list_routes(self._project_root))
        self.var_route_file.set(rel_path)
        tip = "已保存。站在绿色 1 号点，面向水面，确认后即可出发。" if river and not river.calibration else "路线已保存。"
        if river:
            self.river = river
            self._pace_changed()
        messagebox.showinfo("保存成功", f"{tip}\n{out_path}", parent=self)
        if self._on_route_saved is not None:
            self._on_route_saved(rel_path)

    def _on_close(self) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            self._recorder.stop()
        if self._rec_capture is not None:
            self._rec_capture.close()
        self.destroy()
