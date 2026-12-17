"""BGI 风格可视化自动寻路路线编辑器 & 实时小地图录点器。

功能：
- 加载全岛大地图（默认直接展示拼接好的「远航星」全岛实景图）并可视化绘制路线连线、路点编号与钓点面海朝向箭头；
- 左键点击地图添加普通路点 (path)，右键点击地图添加钓点 (fish_spot，自动计算面朝大海的 face_yaw)；
- 支持删除点、清空、保存为 assets/routes/<name>.json；
- 支持连接实时游戏窗口开启「小地图自动录点」并一键标记当前钓点。
"""

from __future__ import annotations

import math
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
from petit_fish.navigation.schema import NavigationRoute, RouteInfo, Waypoint, list_routes
from petit_fish.platform.capture import Win32WindowCapture
from petit_fish.platform.window import WindowManager
from petit_fish.vision.roi import imread_unicode


class RouteEditorWindow(tk.Toplevel):
    """可视化自动寻路路线编辑器窗口。"""

    def __init__(
        self,
        master: tk.Misc,
        config: AppConfig,
        on_route_saved: Callable[[str], None] | None = None,
        project_root: Path | None = None,
    ) -> None:
        super().__init__(master)
        self.title("星布谷地自动寻路 — 可视化路线编辑器 & 录点器")
        self.geometry("1240x790")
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

        tk.Label(top, text="已有路线:", bg="#1b2230", fg="#c6d5eb").pack(side="left")
        routes = list_routes(self._project_root) or [self.config_obj.navigation.route_path]
        self._combo_routes = ttk.Combobox(top, textvariable=self.var_route_file, values=routes, state="readonly", width=34)
        self._combo_routes.pack(side="left", padx=6)
        self._combo_routes.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_route())

        tk.Button(top, text="更换地图底图", command=self._choose_map_image, bg="#2a3548", fg="white", relief="flat", padx=10).pack(side="left", padx=4)
        tk.Button(top, text="撤销末点", command=self._pop_point, bg="#2a3548", fg="white", relief="flat", padx=10).pack(side="left", padx=4)
        tk.Button(top, text="清空路点", command=self._clear_points, bg="#4a2b34", fg="white", relief="flat", padx=10).pack(side="left", padx=4)

        tk.Button(top, text="保存路线 JSON", command=self._save_route, bg="#199e63", fg="white", relief="flat", padx=14).pack(side="right", padx=4)

        body = tk.Frame(self, bg="#141820")
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # 左侧交互地图画布
        left = tk.Frame(body, bg="#0d1118", bd=1, relief="solid")
        left.pack(side="left", fill="both", expand=True)

        self._canvas = tk.Canvas(left, bg="#0d1118", highlightthickness=0, cursor="crosshair")
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", lambda _e: self._redraw())
        self._canvas.bind("<Button-1>", self._on_left_click)
        self._canvas.bind("<Button-3>", self._on_right_click)

        # 右侧属性与录点栏
        right = tk.Frame(body, width=320, bg="#1b2230", padx=12, pady=10)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        tk.Label(right, text="路线属性", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        r1 = tk.Frame(right, bg="#1b2230")
        r1.pack(fill="x", pady=4)
        tk.Label(r1, text="路线名:", bg="#1b2230", fg="#c8d4e8").pack(side="left")
        tk.Entry(r1, textvariable=self.var_route_name, bg="#0f141d", fg="white", insertbackground="white").pack(side="right", fill="x", expand=True, padx=(8, 0))

        r2 = tk.Frame(right, bg="#1b2230")
        r2.pack(fill="x", pady=3)
        tk.Label(r2, text="每钓点钓几条换点:", bg="#1b2230", fg="#c8d4e8").pack(side="left")
        tk.Spinbox(r2, from_=1, to=20, textvariable=self.var_spot_catches, width=6, bg="#0f141d", fg="white").pack(side="right")

        tk.Checkbutton(
            right,
            text="路线循环巡航 (loop)",
            variable=self.var_loop,
            bg="#1b2230",
            fg="#e6eefc",
            selectcolor="#26334a",
            activebackground="#1b2230",
        ).pack(anchor="w", pady=2)

        ttk.Separator(right).pack(fill="x", pady=8)
        tk.Label(right, text="实机小地图自动录点 (BGI 风格)", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        rec_row = tk.Frame(right, bg="#1b2230")
        rec_row.pack(fill="x", pady=4)
        self._btn_rec = tk.Button(rec_row, text="开始实时录点", command=self._toggle_record, bg="#2c6bed", fg="white", relief="flat", pady=5)
        self._btn_rec.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._btn_mark = tk.Button(rec_row, text="标记当前为钓点", command=self._mark_live_spot, bg="#c9891c", fg="white", relief="flat", pady=5, state="disabled")
        self._btn_mark.pack(side="right", fill="x", expand=True, padx=(4, 0))

        ttk.Separator(right).pack(fill="x", pady=8)
        tk.Label(right, text="路径点列表 (蓝=路点 / 黄=钓点)", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        self._listbox = tk.Listbox(right, bg="#0f141d", fg="#dce7f8", font=("Consolas", 9), selectbackground="#2c6bed", relief="flat")
        self._listbox.pack(fill="both", expand=True, pady=(4, 0))

        bottom = tk.Label(self, textvariable=self.var_status, bg="#10151f", fg="#b8cce8", anchor="w", padx=12, pady=6)
        bottom.pack(fill="x")

    def _load_map(self, rel_or_abs: str) -> None:
        p = resolve_project_path(rel_or_abs, self._project_root)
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
                self.var_route_name.set(route.name)
                self.var_loop.set(route.info.loop)
                self._points = list(route.positions)
                self._load_map(route.info.map_image or self.config_obj.navigation.map_image_path)
                self.var_status.set(f"已加载路线 [{route.name}]，共 {len(self._points)} 个路径点。左键加路点，右键加钓点。")
            except Exception as exc:
                messagebox.showerror("加载失败", str(exc), parent=self)
        else:
            self._load_map(self.config_obj.navigation.map_image_path)
        self._refresh_list()
        self._redraw()

    def _choose_map_image(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="选择全岛参考大地图",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg"), ("所有文件", "*.*")],
        )
        if not path:
            return
        img = imread_unicode(path)
        if img is None:
            messagebox.showerror("读取失败", f"无法打开图片: {path}", parent=self)
            return
        self._map_bgr = img
        try:
            self._map_rel_path = str(Path(path).resolve().relative_to(self._project_root.resolve())).replace("\\", "/")
        except Exception:
            self._map_rel_path = path
        self._redraw()

    def _refresh_list(self) -> None:
        self._listbox.delete(0, "end")
        for idx, wp in enumerate(self._points, 1):
            tag = "★钓点" if wp.type == "fish_spot" else f" {wp.type}"
            yaw_s = f" yaw={wp.face_yaw:.0f}°" if wp.face_yaw is not None else ""
            self._listbox.insert("end", f"{idx:02d} [{tag}] ({wp.x:.0f},{wp.y:.0f}){yaw_s} {wp.name}")

    def _redraw(self) -> None:
        self._canvas.delete("all")
        cw = max(100, self._canvas.winfo_width())
        ch = max(100, self._canvas.winfo_height())
        if self._map_bgr is None:
            self._canvas.create_text(cw // 2, ch // 2, text="请先加载大地图图片", fill="#8399b8", font=("Microsoft YaHei UI", 12))
            return

        ih, iw = self._map_bgr.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox = (cw - nw) // 2
        oy = (ch - nh) // 2
        self._scale, self._ox, self._oy = scale, ox, oy

        rgb = cv2.cvtColor(cv2.resize(self._map_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas.create_image(ox, oy, image=self._photo, anchor="nw")

        # 绘制路径连线
        if len(self._points) >= 2:
            for i in range(len(self._points) - 1):
                p1, p2 = self._points[i], self._points[i + 1]
                self._canvas.create_line(
                    ox + p1.x * scale,
                    oy + p1.y * scale,
                    ox + p2.x * scale,
                    oy + p2.y * scale,
                    fill="#5cd6ff",
                    width=3,
                    arrow="last",
                )
            if self.var_loop.get() and len(self._points) >= 3:
                p1, p2 = self._points[-1], self._points[0]
                self._canvas.create_line(
                    ox + p1.x * scale,
                    oy + p1.y * scale,
                    ox + p2.x * scale,
                    oy + p2.y * scale,
                    fill="#5cd6ff",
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

    def _on_right_click(self, event: tk.Event) -> None:
        pt = self._canvas_to_world(event.x, event.y)
        if pt is None or self._map_bgr is None:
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
        if self._points:
            self._points.pop()
            self._refresh_list()
            self._redraw()

    def _clear_points(self) -> None:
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
            self.var_status.set(f"录点已结束，共记录 {len(self._points)} 个路径点，请点击「保存路线 JSON」。")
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
        self.var_status.set("正在后台实时监测小地图位姿自动录点... 跑到水边时可点击「标记当前为钓点」。")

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
        pts = [wp.model_copy(update={"id": i + 1}) for i, wp in enumerate(self._points)]
        route = NavigationRoute(
            name=safe_name,
            info=RouteInfo(
                description=f"可视化路线编辑器保存 ({len(pts)} 个路径点)",
                map_image=self._map_rel_path,
                loop=bool(self.var_loop.get()),
            ),
            positions=pts,
        )
        route.to_file(out_path)
        self._combo_routes.configure(values=list_routes(self._project_root))
        self.var_route_file.set(rel_path)
        messagebox.showinfo("保存成功", f"自动寻路路线已保存至:\n{out_path}", parent=self)
        if self._on_route_saved is not None:
            self._on_route_saved(rel_path)

    def _on_close(self) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            self._recorder.stop()
        if self._rec_capture is not None:
            self._rec_capture.close()
        self.destroy()
