"""透明置顶悬浮调试层（参考 BetterGI 视觉叠加层，直接在游戏窗口上绘制识别框与状态）。"""

from __future__ import annotations

import ctypes
import tkinter as tk

import win32con
import win32gui

from petit_fish.core.types import OverlayBox, PixelRect
from .labels import overlay_text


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
