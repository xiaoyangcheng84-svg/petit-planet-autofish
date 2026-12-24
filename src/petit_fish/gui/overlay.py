"""暂停与继续时显示短暂的状态提示。"""

from __future__ import annotations

import tkinter as tk

import win32con
import win32gui


class SessionNotice:
    """仅显示在客户区顶部，不接收焦点或鼠标。"""

    def __init__(self, root):
        self.root = root
        self.win = self.timer = None

    def hide(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.win is not None:
            self.win.destroy()
            self.win = None

    def show(self, rect, text, paused):
        from .island import INK, SUN, PAPER, rounded
        self.hide()
        if not rect or rect.w < 300 or rect.h < 190:
            return
        scale = min(1.6, max(.85, rect.h / 960))
        w, h = round(282*scale), round(44*scale)
        win = self.win = tk.Toplevel(self.root)
        win.withdraw()
        win.overrideredirect(True)
        key = "#010203"
        win.configure(bg=key)
        win.attributes("-transparentcolor", key)
        c = tk.Canvas(win,width=w,height=h,bg=key,highlightthickness=0,bd=0)
        c.pack()
        rounded(c,0,0,w,h,h/2,INK)
        color = SUN if paused else "#a5e7c4"
        c.create_oval(h*.16,h*.16,h*.84,h*.84,fill=color,outline="")
        if paused:
            for x in (.38,.54):
                c.create_rectangle(h*x,h*.34,h*(x+.09),h*.66,fill=INK,outline="")
        else:
            c.create_polygon(.4*h,.31*h,.68*h,.5*h,.4*h,.69*h,fill=INK)
        c.create_text((w+h)*.5,h*.5,text=text,fill=PAPER,font=("Microsoft YaHei UI",-round(15*scale),"bold"))
        win.geometry(f"{w}x{h}+0+0")
        win.update_idletasks()
        try:
            hwnd = win32gui.GetParent(win.winfo_id()) or win.winfo_id()
            flags = win32con.WS_EX_LAYERED | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_TOOLWINDOW
            win32gui.SetWindowLong(hwnd,win32con.GWL_EXSTYLE,win32gui.GetWindowLong(hwnd,win32con.GWL_EXSTYLE) | flags)
            # SetWindowPos 支持副屏的负坐标，显示时不激活，也不影响游戏内输入。
            win32gui.SetWindowPos(hwnd,win32con.HWND_TOPMOST,rect.x+(rect.w-w)//2,rect.y+round(rect.h*.023),
                                  w,h,win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW)
        except Exception:
            self.hide()
            return
        self.timer = self.root.after(2800 if paused else 1450, self.hide)
