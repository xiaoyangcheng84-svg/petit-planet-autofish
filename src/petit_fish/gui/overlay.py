"""透明置顶悬浮调试层（参考 BetterGI 视觉叠加层，直接在游戏窗口上绘制识别框与状态）。"""

from __future__ import annotations

import ctypes
import threading
import tkinter as tk
from typing import Any, Callable

import win32con
import win32gui

from petit_fish.core.types import OverlayBox, PixelRect
from .labels import overlay_text


def _apply_clickthrough_overlay_style(win: tk.Misc) -> None:
    """设置鼠标穿透、不抢焦点、隐藏任务栏图标（与上游 TransparentOverlayWindow 一致）。"""
    try:
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
        ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        win32gui.SetWindowLong(
            hwnd,
            win32con.GWL_EXSTYLE,
            ex_style
            | win32con.WS_EX_LAYERED
            | win32con.WS_EX_TRANSPARENT
            | win32con.WS_EX_NOACTIVATE
            | win32con.WS_EX_TOOLWINDOW,
        )
    except Exception:
        pass


def format_stats_hud(stats: dict[str, Any]) -> tuple[str, str, str]:
    """格式化统计浮窗的三项展示文本：(钓获文本, 抛竿文本, 效率文本)。"""
    catches = int(stats.get("catches", 0) or 0)
    gold = int(stats.get("gold_catches", 0) or 0)
    casts = int(stats.get("casts", 0) or 0)
    rate = float(stats.get("catches_per_hour", 0.0) or 0.0)

    catches_text = f"{catches} 条 (金 {gold})" if gold > 0 else f"{catches} 条"
    casts_text = f"{casts} 次"
    if casts > 0:
        hit_pct = min(100.0, catches / float(casts) * 100.0)
        eff_text = f"{rate:.1f} 条/时 · {hit_pct:.0f}%"
    else:
        eff_text = f"{rate:.1f} 条/时"
    return catches_text, casts_text, eff_text


class TransparentOverlayWindow:
    """鼠标穿透、透明背景的置顶绘制窗体，实时同步游戏客户区位置。"""

    _CHROMA_KEY = "#010203"

    def __init__(self, master: tk.Misc) -> None:
        self._master = master
        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._visible = False

    @property
    def visible(self) -> bool:
        return self._visible

    def show(self) -> None:
        if self._win is not None and self._win.winfo_exists():
            self._win.deiconify()
            self._visible = True
            return

        win = tk.Toplevel(self._master)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-transparentcolor", self._CHROMA_KEY)
        win.configure(bg=self._CHROMA_KEY)
        win.geometry("640x360+100+100")

        canvas = tk.Canvas(win, bg=self._CHROMA_KEY, highlightthickness=0, bd=0)
        canvas.pack(fill="both", expand=True)
        win.update_idletasks()

        # 开启 WS_EX_LAYERED | WS_EX_TRANSPARENT 让鼠标点击完全穿透到游戏窗口
        try:
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
            ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            win32gui.SetWindowLong(
                hwnd,
                win32con.GWL_EXSTYLE,
                ex_style | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE,
            )
        except Exception:
            pass

        self._win = win
        self._canvas = canvas
        self._visible = True

    def hide(self) -> None:
        self._visible = False
        if self._win is not None and self._win.winfo_exists():
            self._win.withdraw()

    def toggle(self) -> None:
        if self._visible:
            self.hide()
        else:
            self.show()

    def update_scene(self, client_rect: PixelRect | None, overlays: list[OverlayBox], status_text: str = "") -> None:
        if not self._visible or self._win is None or self._canvas is None:
            return
        if not self._win.winfo_exists():
            self._visible = False
            return
        if client_rect is None or client_rect.w <= 0 or client_rect.h <= 0:
            return

        self._win.geometry(f"{client_rect.w}x{client_rect.h}+{client_rect.x}+{client_rect.y}")
        c = self._canvas
        c.delete("all")

        for item in overlays:
            b, g, r = item.color_bgr
            hex_col = f"#{r:02x}{g:02x}{b:02x}"
            rect = item.rect
            c.create_rectangle(rect.x, rect.y, rect.x2, rect.y2, outline=hex_col, width=max(1, item.thickness))
            if item.label:
                c.create_text(
                    rect.x + 4,
                    max(10, rect.y - 10),
                    text=overlay_text(item.label),
                    fill=hex_col,
                    anchor="w",
                    font=("Microsoft YaHei UI", 10, "bold"),
                )

        if status_text:
            c.create_rectangle(10, 10, 420, 38, fill="#141820", outline="#48c4ff")
            c.create_text(20, 24, text=status_text, fill="#eef6ff", anchor="w", font=("Microsoft YaHei UI", 10, "bold"))

    def destroy(self) -> None:
        self._visible = False
        if self._win is not None and self._win.winfo_exists():
            self._win.destroy()
        self._win = None
        self._canvas = None


class StatsFloatingOverlay:
    """轻量置顶半透明钓鱼统计浮窗：实时展示本次钓获条数、抛竿次数与钓获效率。

    采用鼠标穿透 + 不抢前台焦点，默认停靠在游戏窗口顶部居中空白区（鱼影 ROI 之外），
    不遮挡鱼影与 UI 识别。
    """

    _BG = "#0f1722"
    _BORDER = "#2f6b8e"
    _FG_LABEL = "#8fb3cc"
    _FG_VALUE = "#f0f8ff"
    _FG_ACCENT = "#5ce1a0"
    _FG_PAUSED = "#f5b942"
    _SEP = "#254157"

    def __init__(self, master: tk.Misc | None = None) -> None:
        self._master = master
        self._owns_root = master is None
        self._win: tk.Tk | tk.Toplevel | None = None
        self._dot_label: tk.Label | None = None
        self._val_catches: tk.Label | None = None
        self._val_casts: tk.Label | None = None
        self._val_eff: tk.Label | None = None
        self._visible = False
        self._last_geom: str = ""

    @property
    def visible(self) -> bool:
        return self._visible

    def show(self, client_rect: PixelRect | None = None) -> None:
        if self._win is not None and self._win.winfo_exists():
            self._win.deiconify()
            self._visible = True
            self._place(client_rect)
            return

        win: tk.Tk | tk.Toplevel = tk.Tk() if self._owns_root else tk.Toplevel(self._master)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        try:
            win.attributes("-alpha", 0.88)
        except Exception:
            pass
        win.configure(bg=self._BORDER)

        inner = tk.Frame(win, bg=self._BG, padx=14, pady=6)
        inner.pack(fill="both", expand=True, padx=1, pady=1)

        font_lbl = ("Microsoft YaHei UI", 9)
        font_val = ("Microsoft YaHei UI", 10, "bold")

        dot = tk.Label(inner, text="●", fg=self._FG_ACCENT, bg=self._BG, font=("Microsoft YaHei UI", 10, "bold"))
        dot.pack(side="left", padx=(0, 8))

        def _metric(title: str, initial: str) -> tk.Label:
            tk.Label(inner, text=title, fg=self._FG_LABEL, bg=self._BG, font=font_lbl).pack(side="left")
            val = tk.Label(inner, text=initial, fg=self._FG_VALUE, bg=self._BG, font=font_val)
            val.pack(side="left", padx=(4, 0))
            return val

        def _sep() -> None:
            tk.Label(inner, text="│", fg=self._SEP, bg=self._BG, font=font_lbl).pack(side="left", padx=10)

        self._dot_label = dot
        self._val_catches = _metric("钓获", "0 条")
        _sep()
        self._val_casts = _metric("抛竿", "0 次")
        _sep()
        self._val_eff = _metric("效率", "0.0 条/时")

        win.update_idletasks()
        _apply_clickthrough_overlay_style(win)

        self._win = win
        self._visible = True
        self._last_geom = ""
        self._place(client_rect)

    def _place(self, client_rect: PixelRect | None) -> None:
        if self._win is None or not self._win.winfo_exists():
            return
        self._win.update_idletasks()
        w = max(340, self._win.winfo_reqwidth())
        h = max(32, self._win.winfo_reqheight())
        if client_rect is not None and client_rect.w > 0 and client_rect.h > 0:
            x = client_rect.x + max(8, (client_rect.w - w) // 2)
            y = client_rect.y + 10
        else:
            sw = self._win.winfo_screenwidth()
            x = max(8, (sw - w) // 2)
            y = 14
        geom = f"{w}x{h}+{x}+{y}"
        if geom != self._last_geom:
            self._win.geometry(geom)
            self._last_geom = geom

    def update_stats(
        self,
        stats: dict[str, Any],
        client_rect: PixelRect | None = None,
        *,
        paused: bool = False,
    ) -> None:
        if not self._visible or self._win is None or not self._win.winfo_exists():
            return
        catches_txt, casts_txt, eff_txt = format_stats_hud(stats)
        if self._dot_label is not None:
            self._dot_label.configure(fg=self._FG_PAUSED if paused else self._FG_ACCENT)
        if self._val_catches is not None:
            self._val_catches.configure(text=catches_txt)
        if self._val_casts is not None:
            self._val_casts.configure(text=casts_txt)
        if self._val_eff is not None:
            self._val_eff.configure(text=eff_txt)
        self._place(client_rect)

    def hide(self) -> None:
        self._visible = False
        if self._win is not None and self._win.winfo_exists():
            self._win.withdraw()

    def destroy(self) -> None:
        self._visible = False
        if self._win is not None and self._win.winfo_exists():
            try:
                self._win.destroy()
            except Exception:
                pass
        self._win = None
        self._dot_label = None
        self._val_catches = None
        self._val_casts = None
        self._val_eff = None


class CliStatsOverlay:
    """CLI 模式独立的后台线程统计浮窗（与 GUI 线程隔离）。"""

    def __init__(
        self,
        stats_fn: Callable[[], dict[str, Any]],
        rect_fn: Callable[[], PixelRect | None],
        paused_fn: Callable[[], bool] | None = None,
        refresh_ms: int = 400,
    ) -> None:
        self._stats_fn = stats_fn
        self._rect_fn = rect_fn
        self._paused_fn = paused_fn or (lambda: False)
        self._refresh_ms = max(150, int(refresh_ms))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="StatsFloatingOverlayThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self) -> None:
        overlay = StatsFloatingOverlay(master=None)
        try:
            overlay.show(self._safe_rect())
            win = overlay._win
            if win is None:
                return

            def _tick() -> None:
                if self._stop_event.is_set():
                    overlay.destroy()
                    return
                try:
                    stats = self._stats_fn()
                    rect = self._safe_rect()
                    paused = bool(self._paused_fn())
                    overlay.update_stats(stats, rect, paused=paused)
                except Exception:
                    pass
                if win.winfo_exists():
                    win.after(self._refresh_ms, _tick)

            win.after(self._refresh_ms, _tick)
            win.mainloop()
        except Exception:
            pass
        finally:
            overlay.destroy()

    def _safe_rect(self) -> PixelRect | None:
        try:
            return self._rect_fn()
        except Exception:
            return None
