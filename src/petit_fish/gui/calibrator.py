"""交互式 ROI 框选 + HSV 颜色吸管 + 模板裁剪校准器。

让玩家无需手算坐标或改源码：
1. 直接从《星布谷地》游戏窗口抓一帧，或打开本地截图 / 仿真画面；
2. 用鼠标拖框标定「水域鱼影 ROI / 抛竿力度条 ROI / 咬钩监测 ROI / 红线张力 ROI / 结算弹窗 ROI」；
3. 切换吸管工具点击红线/金边/绿区像素，自动计算容错 HSV 上下界；
4. 支持一键框选裁剪并导出模板图到 assets/templates/；
5. 一键写入 config/profiles/<profile>.yaml（MAA Overlay 覆盖文件）。
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from petit_fish.core.config import (
    AppConfig,
    get_project_root,
    resolve_project_path,
    save_profile_overlay,
)
from petit_fish.core.types import NormalizedROI, PixelRect
from petit_fish.vision.roi import imread_unicode, imwrite_unicode

ROI_FIELDS: list[tuple[str, str, str, str]] = [
    ("fish_shadow.roi", "水域鱼影检测 ROI", "#3dd982", "覆盖主要可见水面"),
    ("cast.power_bar_roi", "抛竿力度条 ROI", "#52b8ff", "覆盖蓄力力度条与绿区"),
    ("bite.roi", "咬钩监测默认 ROI", "#ffc43d", "浮漂可能落水的范围"),
    ("bite.indicator_roi", "咬钩感叹号提示 ROI", "#ff9b3d", "弹出咬钩提示的位置"),
    ("tension.roi", "红线张力监测 ROI", "#ff4f5e", "覆盖鱼线/张力告警条"),
    ("settle.popup_roi", "渔获结算弹窗 ROI", "#c28bff", "覆盖图鉴/获得卡片区域"),
    ("navigation.minimap_roi", "自动寻路小地图 ROI", "#47f0d2", "覆盖右上角小地图（若有）"),
    ("navigation.beacon_roi", "3D 导航信标 ROI", "#8fb8ff", "覆盖视野内导航信标光柱区域"),
]

HSV_TARGETS: list[tuple[str, str]] = [
    ("fish_shadow.gold_hsv", "金边稀有鱼光晕 HSV"),
    ("cast.green_zone_hsv", "力度条绿区 HSV"),
    ("tension.red_hsv_low", "红线主色 HSV"),
    ("bite.indicator_hsv", "咬钩提示色 HSV"),
    ("navigation.arrow_tip_hsv", "小地图箭头尖端 HSV"),
    ("navigation.beacon_hsv", "3D 导航信标光柱 HSV"),
]


class InteractiveCalibratorWindow(tk.Toplevel):
    """交互式可视化校准器窗口。"""

    def __init__(
        self,
        master: tk.Misc,
        config: AppConfig,
        grab_live_frame: Callable[[], np.ndarray | None] | None = None,
        on_saved: Callable[[str], None] | None = None,
        project_root: Path | None = None,
    ) -> None:
        super().__init__(master)
        self.title("星布谷地自动钓鱼 — 交互式 ROI / HSV / 模板校准器")
        self.geometry("1220x780")
        self.configure(bg="#141820")
        icon_path = resolve_project_path("assets/app_icon.ico", project_root or get_project_root())
        if icon_path.exists():
            try:
                self.iconbitmap(str(icon_path))
            except Exception:
                pass

        self.config_obj = config
        self._grab_live = grab_live_frame
        self._on_saved = on_saved
        self._project_root = project_root or get_project_root()

        self._image_bgr: np.ndarray | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._scale: float = 1.0
        self._offset_x: int = 0
        self._offset_y: int = 0

        self._tool_mode = tk.StringVar(value="roi")  # roi | eyedropper | template
        self._selected_roi_key = tk.StringVar(value=ROI_FIELDS[0][0])
        self._selected_hsv_key = tk.StringVar(value=HSV_TARGETS[0][0])
        self._profile_name = tk.StringVar(value=config.profile)
        self._status_var = tk.StringVar(value="请先点击「抓取游戏画面」或「打开本地截图」，然后拖框校准 ROI 或吸取颜色。")
        self._hsv_readout = tk.StringVar(value="未采样")

        self._pending_overlay: dict[str, Any] = {}
        self._drag_start: tuple[int, int] | None = None
        self._drag_rect_id: int | None = None
        self._current_rois: dict[str, list[float]] = {
            "fish_shadow.roi": list(config.fish_shadow.roi),
            "cast.power_bar_roi": list(config.cast.power_bar_roi),
            "bite.roi": list(config.bite.roi),
            "bite.indicator_roi": list(config.bite.indicator_roi),
            "tension.roi": list(config.tension.roi),
            "settle.popup_roi": list(config.settle.popup_roi),
            "navigation.minimap_roi": list(config.navigation.minimap_roi),
            "navigation.beacon_roi": list(config.navigation.beacon_roi),
        }

        self._build_ui()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg="#1b2230", padx=10, pady=8)
        top.pack(fill="x")

        tk.Button(top, text="抓取游戏画面", command=self._on_grab_live, bg="#2c6bed", fg="white", relief="flat", padx=12).pack(side="left", padx=4)
        tk.Button(top, text="打开本地截图", command=self._on_open_image, bg="#2a3548", fg="white", relief="flat", padx=12).pack(side="left", padx=4)

        tk.Label(top, text="  目标 Profile:", bg="#1b2230", fg="#c8d4e8").pack(side="left", padx=(14, 4))
        tk.Entry(top, textvariable=self._profile_name, width=18, bg="#0f141d", fg="white", insertbackground="white").pack(side="left")

        tk.Button(top, text="保存覆盖配置到 Profile", command=self._on_save_profile, bg="#199e63", fg="white", relief="flat", padx=14).pack(side="right", padx=4)

        body = tk.Frame(self, bg="#141820")
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # 左侧画布
        left = tk.Frame(body, bg="#0d1118", bd=1, relief="solid")
        left.pack(side="left", fill="both", expand=True)

        self._canvas = tk.Canvas(left, bg="#0d1118", highlightthickness=0, cursor="crosshair")
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", lambda _e: self._redraw())
        self._canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self._canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        # 右侧控制栏
        right = tk.Frame(body, width=320, bg="#1b2230", padx=12, pady=10)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        tk.Label(right, text="1. 工具模式", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        for val, label in [
            ("roi", "框选 ROI 区域（推荐）"),
            ("eyedropper", "HSV 颜色吸管（点击采样）"),
            ("template", "框选并导出 PNG 模板图"),
        ]:
            tk.Radiobutton(
                right,
                text=label,
                variable=self._tool_mode,
                value=val,
                bg="#1b2230",
                fg="#e6eefc",
                selectcolor="#26334a",
                activebackground="#1b2230",
            ).pack(anchor="w", pady=2)

        ttk.Separator(right).pack(fill="x", pady=8)
        tk.Label(right, text="2. 选择待标定 ROI", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        for key, title, color, tip in ROI_FIELDS:
            row = tk.Frame(right, bg="#1b2230")
            row.pack(fill="x", pady=2)
            tk.Label(row, text="■", fg=color, bg="#1b2230").pack(side="left")
            tk.Radiobutton(
                row,
                text=f"{title}",
                variable=self._selected_roi_key,
                value=key,
                bg="#1b2230",
                fg="#e6eefc",
                selectcolor="#26334a",
                activebackground="#1b2230",
            ).pack(side="left")

        ttk.Separator(right).pack(fill="x", pady=8)
        tk.Label(right, text="3. 颜色吸管写入目标", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        for key, title in HSV_TARGETS:
            tk.Radiobutton(
                right,
                text=title,
                variable=self._selected_hsv_key,
                value=key,
                bg="#1b2230",
                fg="#e6eefc",
                selectcolor="#26334a",
                activebackground="#1b2230",
            ).pack(anchor="w", pady=1)

        tk.Label(right, text="最近采样 HSV 范围:", bg="#1b2230", fg="#9ab0cc").pack(anchor="w", pady=(8, 2))
        tk.Label(right, textvariable=self._hsv_readout, bg="#0f141d", fg="#52e59b", padx=8, pady=6, anchor="w", justify="left").pack(fill="x")

        ttk.Separator(right).pack(fill="x", pady=8)
        tk.Label(right, text="当前待保存改动预览:", bg="#1b2230", fg="#7cc4ff", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        self._diff_text = tk.Text(right, height=9, bg="#0f141d", fg="#d6e2f5", font=("Consolas", 9), relief="flat")
        self._diff_text.pack(fill="both", expand=True, pady=(4, 0))

        bottom = tk.Label(self, textvariable=self._status_var, bg="#10151f", fg="#b8cce8", anchor="w", padx=12, pady=6)
        bottom.pack(fill="x")

    def set_image(self, bgr: np.ndarray) -> None:
        self._image_bgr = bgr.copy()
        self._status_var.set(f"已加载画面: {bgr.shape[1]}x{bgr.shape[0]}。可拖拽标定 ROI 或使用吸管采样颜色。")
        self._redraw()

    def _on_grab_live(self) -> None:
        if self._grab_live is None:
            messagebox.showwarning("提示", "当前未连接画面源，请点击「打开本地截图」。", parent=self)
            return
        img = self._grab_live()
        if img is None:
            messagebox.showwarning("抓图失败", "未找到可见的《星布谷地》游戏窗口，请确认游戏未最小化或先打开截图。", parent=self)
            return
        self.set_image(img)

    def _on_open_image(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="选择游戏截图",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg;*.bmp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        img = imread_unicode(path)
        if img is None:
            messagebox.showerror("读取失败", f"无法解码图片: {path}", parent=self)
            return
        self.set_image(img)

    def _redraw(self) -> None:
        self._canvas.delete("all")
        if self._image_bgr is None:
            cw = max(100, self._canvas.winfo_width())
            ch = max(100, self._canvas.winfo_height())
            self._canvas.create_text(cw // 2, ch // 2, text="请先抓取游戏画面或打开截图", fill="#7d8fa8", font=("Microsoft YaHei UI", 13))
            return

        cw = max(100, self._canvas.winfo_width())
        ch = max(100, self._canvas.winfo_height())
        ih, iw = self._image_bgr.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox = (cw - nw) // 2
        oy = (ch - nh) // 2
        self._scale = scale
        self._offset_x = ox
        self._offset_y = oy

        rgb = cv2.cvtColor(cv2.resize(self._image_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas.create_image(ox, oy, image=self._photo, anchor="nw")

        # 叠加绘制当前全部 ROI 框
        for key, title, color, _ in ROI_FIELDS:
            vals = self._current_rois.get(key)
            if not vals or len(vals) != 4:
                continue
            pr = NormalizedROI(*vals).to_pixels(iw, ih)
            x1 = ox + pr.x * scale
            y1 = oy + pr.y * scale
            x2 = ox + pr.x2 * scale
            y2 = oy + pr.y2 * scale
            width = 3 if key == self._selected_roi_key.get() else 1
            self._canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=width)
            self._canvas.create_text(x1 + 4, max(10, y1 - 8), text=title, fill=color, anchor="w", font=("Microsoft YaHei UI", 9, "bold"))

    def _canvas_to_img(self, cx: int, cy: int) -> tuple[int, int] | None:
        if self._image_bgr is None or self._scale <= 0:
            return None
        ih, iw = self._image_bgr.shape[:2]
        ix = int(round((cx - self._offset_x) / self._scale))
        iy = int(round((cy - self._offset_y) / self._scale))
        if ix < 0 or iy < 0 or ix >= iw or iy >= ih:
            return None
        return ix, iy

    def _set_nested_overlay(self, dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".")
        cur = self._pending_overlay
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
        self._refresh_diff_preview()

    def _refresh_diff_preview(self) -> None:
        import yaml

        self._diff_text.delete("1.0", "end")
        if self._pending_overlay:
            self._diff_text.insert("1.0", yaml.safe_dump(self._pending_overlay, allow_unicode=True, sort_keys=False))

    def _on_mouse_down(self, event: tk.Event) -> None:
        if self._image_bgr is None:
            return
        mode = self._tool_mode.get()
        if mode == "eyedropper":
            pt = self._canvas_to_img(event.x, event.y)
            if pt is None:
                return
            ix, iy = pt
            # 采样点击点周边 5x5 邻域中位数，避免单个像素噪声
            ih, iw = self._image_bgr.shape[:2]
            patch = self._image_bgr[max(0, iy - 2) : min(ih, iy + 3), max(0, ix - 2) : min(iw, ix + 3)]
            hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            med = np.median(hsv_patch.reshape(-1, 3), axis=0).astype(int)
            h_v, s_v, v_v = int(med[0]), int(med[1]), int(med[2])
            lower = [max(0, h_v - 10), max(30, s_v - 55), max(40, v_v - 60)]
            upper = [min(179, h_v + 10), min(255, s_v + 55), min(255, v_v + 60)]
            target = self._selected_hsv_key.get()
            self._set_nested_overlay(target, {"lower": lower, "upper": upper})
            self._hsv_readout.set(f"中心 HSV=({h_v},{s_v},{v_v})\nlower={lower}\nupper={upper}")
            self._status_var.set(f"已吸取颜色并写入待保存项 {target}")
            return

        self._drag_start = (event.x, event.y)
        self._drag_rect_id = self._canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#ffffff", width=2, dash=(4, 3))

    def _on_mouse_drag(self, event: tk.Event) -> None:
        if self._drag_start is not None and self._drag_rect_id is not None:
            x0, y0 = self._drag_start
            self._canvas.coords(self._drag_rect_id, x0, y0, event.x, event.y)

    def _on_mouse_up(self, event: tk.Event) -> None:
        if self._drag_start is None or self._image_bgr is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        if self._drag_rect_id is not None:
            self._canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

        p0 = self._canvas_to_img(min(x0, x1), min(y0, y1))
        p1 = self._canvas_to_img(max(x0, x1), max(y0, y1))
        if p0 is None or p1 is None:
            return
        rw, rh = p1[0] - p0[0], p1[1] - p0[1]
        if rw < 8 or rh < 8:
            return

        ih, iw = self._image_bgr.shape[:2]
        rect = PixelRect(p0[0], p0[1], rw, rh).clamp(iw, ih)

        if self._tool_mode.get() == "roi":
            norm = NormalizedROI.from_pixels(rect, iw, ih).as_list()
            key = self._selected_roi_key.get()
            self._current_rois[key] = norm
            self._set_nested_overlay(key, norm)
            self._status_var.set(f"已更新 {key} = {norm}")
            self._redraw()
        elif self._tool_mode.get() == "template":
            crop = self._image_bgr[rect.y : rect.y2, rect.x : rect.x2]
            tpl_dir = resolve_project_path("assets/templates", self._project_root)
            tpl_dir.mkdir(parents=True, exist_ok=True)
            save_path = filedialog.asksaveasfilename(
                parent=self,
                initialdir=str(tpl_dir),
                defaultextension=".png",
                filetypes=[("PNG 模板", "*.png")],
                title="保存模板图片",
            )
            if save_path:
                imwrite_unicode(save_path, crop)
                self._status_var.set(f"已导出模板图片至: {save_path}")

    def _on_save_profile(self) -> None:
        if not self._pending_overlay:
            messagebox.showinfo("提示", "当前没有新的校准修改需要保存。", parent=self)
            return
        name = self._profile_name.get().strip() or "custom_profile"
        path = save_profile_overlay(name, self._pending_overlay, root=self._project_root)
        messagebox.showinfo("保存成功", f"校准覆盖配置已写入:\n{path}", parent=self)
        if self._on_saved is not None:
            self._on_saved(name)
