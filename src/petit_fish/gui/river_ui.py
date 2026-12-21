"""河鱼路线的实机对齐窗口和穿透式位置小地图。"""
from __future__ import annotations

import ctypes
import math
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk
import win32con
import win32gui

from petit_fish.navigation.river_map import RiverMap, sample_arrow

BG, FG, MINT = "#122636", "#e2edf6", "#59e4c5"


def mini_rect(base, settings, width, height):
    h, w = base.shape[:2]
    scale = min(height*settings.overlay_size/h, width*settings.overlay_size/w)
    mw, mh = max(1, round(w*scale)), max(1, round(h*scale))
    return round((width-mw)*settings.overlay_x), round((height-mh)*settings.overlay_y), mw, mh


def miniature(base, points, settings, width, height, pose=None, target=None):
    img = cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)
    img = cv2.convertScaleAbs(img, alpha=.70)
    sx, sy = width/base.shape[1], height/base.shape[0]
    def xy(p):
        return round(p.x*sx), round(p.y*sy)
    if points:
        ends = points[1:] + (points[:1] if settings.travel == "circuit" else [])
        for a, b in zip(points, ends):
            cv2.line(img, xy(a), xy(b), (60, 154, 255) if b.high_bank else (255, 211, 58), 2, cv2.LINE_AA)
        for p in points:
            color = (250, 130, 220) if p.action == "jump" else (250, 243, 232)
            cv2.circle(img, xy(p), 3, color, -1, cv2.LINE_AA)
        cv2.circle(img, xy(points[0]), 5, (168,245,66), -1, cv2.LINE_AA)
    if target:
        cv2.circle(img, xy(target), 7, (45, 209, 255), 2, cv2.LINE_AA)
    if pose:
        x, y = xy(pose)
        angle = math.radians(pose.yaw_deg)
        tip = x+round(17*math.cos(angle)), y+round(17*math.sin(angle))
        marker = (255,215,68) if pose.source == "river_estimate" else (170,255,44)
        for color, size in (((20, 25, 30), 6), (marker, 3)):
            cv2.arrowedLine(img, (x,y), tip, color, size, cv2.LINE_AA, tipLength=.45)
        cv2.circle(img, (x, y), 4, (255,255,255), -1)
    cv2.rectangle(img, (0,0), (width-1,height-1), (197,228,89), 2)
    return img


def _photo(image):
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))


class RiverCalibrationWindow(tk.Toplevel):
    """用冻结的游戏客户区做底层，校准操作不会把点击传到游戏。"""

    def __init__(self, master, frame, base, points, settings, on_apply):
        super().__init__(master)
        self.title("河鱼路线  ·  对齐实机地图")
        self.configure(bg=BG)
        h, w = frame.shape[:2]
        self.frame, self.base, self.points = frame, base, points
        self.settings = settings.model_copy(deep=True)
        self.apply = on_apply
        self.ratio = min(1., self.winfo_screenwidth()*.92/w, (self.winfo_screenheight()*.90-128)/h)
        self.w, self.h = round(w*self.ratio), round(h*self.ratio)
        self.back = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.reset_transform()
        self.pose = self.center = self.drag = None
        self.phase = 0
        row = tk.Frame(self, bg=BG)
        row.pack(fill="x", padx=10, pady=(8, 2))
        for label, cmd in (("① 对齐底图", self.align), ("② 标记角色箭头", self.mark),
                           ("重置位置", self.reset)):
            tk.Button(row, text=label, command=cmd, bg="#27415b", fg=FG, relief="flat",
                      padx=12).pack(side="left", padx=4)
        self.done = tk.Button(row, text="应用校准", command=self.finish, bg=MINT, fg=BG,
                              relief="flat", padx=14, state="disabled")
        self.done.pack(side="right")
        self.alpha = tk.DoubleVar(value=.47)
        tk.Scale(row, from_=0, to=1, resolution=.05, variable=self.alpha, orient="horizontal",
                 bg=BG, fg=FG, highlightthickness=0, showvalue=False, length=140,
                 command=lambda _: self.draw()).pack(side="right", padx=10)
        tk.Label(row, text="底图透明度", bg=BG, fg=FG).pack(side="right")
        self.message = tk.StringVar()
        tk.Label(self, textvariable=self.message, bg=BG, fg=MINT, anchor="w",
                 wraplength=max(600, self.w-20)).pack(fill="x", padx=14, pady=6)
        self.canvas = tk.Canvas(self, width=self.w, height=self.h, highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.bind("<Escape>", lambda e: self.destroy())
        self.align()
        self.grab_set()
        self.lift()

    def reset_transform(self):
        cal = self.settings.calibration
        bh, bw = self.base.shape[:2]
        if cal:
            ratio = self.h/cal.frame_height
            self.origin = np.array(cal.origin)*ratio
            self.scale = cal.scale*ratio
        else:
            self.scale = min(self.w/bw, self.h/bh)
            self.origin = np.array([(self.w-bw*self.scale)/2, (self.h-bh*self.scale)/2])

    def reset(self):
        self.settings.calibration = None
        self.reset_transform()
        self.align()

    def align(self):
        self.phase = 0
        self.done.configure(state="disabled")
        self.message.set("拖动底图，滚轮以鼠标为中心缩放，按住 Ctrl 微调。让远近两处岸线重合，再点「标记角色箭头」。")
        self.draw()

    def mark(self):
        self.phase, self.center = 1, None
        self.done.configure(state="disabled")
        self.message.set("在实机地图上点角色箭头的彩色中心，再点箭尖。")
        self.draw()

    def click(self, e):
        if self.phase == 0:
            self.drag = np.array([e.x, e.y])-self.origin
        elif self.phase == 2:
            x, y, w, h = mini_rect(self.base, self.settings, self.w, self.h)
            if x <= e.x <= x+w and y <= e.y <= y+h:
                self.drag = (e.x-x, e.y-y)
        else:
            point = (round(e.x/self.ratio), round(e.y/self.ratio))
            if self.center is None:
                self.center = point
                self.message.set("现在点同一箭头的尖端。点错可重新点击「标记角色箭头」。")
            else:
                try:
                    cal = sample_arrow(self.frame, self.center, point, self.origin/self.ratio, self.scale/self.ratio)
                    self.pose = RiverMap(self.base, cal).locate(self.frame, calibrating=True)
                except ValueError as exc:
                    self.center = None
                    messagebox.showwarning("请重新标记", str(exc), parent=self)
                    self.mark()
                    return
                self.settings.calibration = cal
                self.phase = 2
                self.message.set("③ 拖小地图摆放挂机位置，滚轮调整大小。绿箭头为最近一次定位，确认位置正确后应用并保存路线。")
                self.done.configure(state="normal")
            self.draw()

    def motion(self, e):
        if self.drag is None:
            return
        if self.phase == 0:
            self.origin = np.array([e.x, e.y])-self.drag
        elif self.phase == 2:
            _, _, w, h = mini_rect(self.base, self.settings, self.w, self.h)
            self.settings.overlay_x = float(np.clip((e.x-self.drag[0])/(self.w-w), 0, 1))
            self.settings.overlay_y = float(np.clip((e.y-self.drag[1])/(self.h-h), 0, 1))
        self.draw()

    def wheel(self, e):
        factor = (1.005 if e.state & 4 else 1.05)**(1 if e.delta > 0 else -1)
        if self.phase == 0:
            p = np.array([e.x, e.y])
            if .01 < self.scale*factor < 40:
                self.origin = p+(self.origin-p)*factor
                self.scale *= factor
        elif self.phase == 2:
            self.settings.overlay_size = float(np.clip(self.settings.overlay_size*factor, .12, .45))
        self.draw()

    def draw(self):
        image = self.back.copy()
        if self.phase == 0:
            x, y = self.origin
            m = np.float32([[self.scale,0,x],[0,self.scale,y]])
            layer = cv2.warpAffine(self.base, m, (self.w,self.h), dst=image.copy(),
                                   borderMode=cv2.BORDER_TRANSPARENT)
            a = self.alpha.get()
            image = cv2.addWeighted(layer, 1-a, image, a, 0)
            for p in self.points:
                cv2.circle(image, (round(x+p.x*self.scale),round(y+p.y*self.scale)), 4, (50,230,245), -1)
        elif self.phase == 1 and self.center:
            p = tuple(round(k*self.ratio) for k in self.center)
            cv2.circle(image, p, 5, (100,255,80), 1)
        elif self.phase == 2:
            x, y, w, h = mini_rect(self.base, self.settings, self.w, self.h)
            image[y:y+h,x:x+w] = miniature(self.base, self.points, self.settings, w, h, self.pose)
        self.photo = _photo(image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)

    def finish(self):
        self.apply(self.settings)
        self.destroy()


def confirm_start(master, driver):
    """起点只确认一次，后续按已测位置恢复，不会在钓完鱼时重置原点。"""
    dialog = tk.Toplevel(master)
    dialog.title("从 1 号点出发")
    dialog.configure(bg=BG)
    dialog.transient(master)
    img = driver.base
    pts = driver.route.positions
    coords = np.float32([(p.x, p.y) for p in pts])
    x, y, dw, dh = cv2.boundingRect(coords)
    scale = min(580/(dw+65), 410/(dh+65))
    x0, y0 = 310-(x+dw/2)*scale, 225-(y+dh/2)*scale
    view = cv2.warpAffine(img, np.float32([[scale,0,x0],[0,scale,y0]]), (620,450),
                          borderMode=cv2.BORDER_REPLICATE)
    xy = np.rint(coords*scale+[x0,y0]).astype(np.int32)
    cv2.polylines(view, [xy], driver.path.closed, (255,176,18), 3, cv2.LINE_AA)
    cv2.arrowedLine(view, tuple(xy[0]), tuple(xy[1]), (63,242,173), 4, cv2.LINE_AA, tipLength=.18)
    sx, sy = map(int, xy[0])
    # 黄色短箭头给出面水方向，与绿色前进方向区分。
    dx, dy = xy[1] - xy[0]
    length = max(1., math.hypot(dx,dy))
    side = driver.path.side
    end = (round(sx-side*dy*42/length), round(sy+side*dx*42/length))
    cv2.arrowedLine(view, (sx,sy), end, (35,192,255), 4, cv2.LINE_AA, tipLength=.3)
    photo = _photo(view)
    c = tk.Canvas(dialog, width=620, height=450, highlightthickness=0)
    c.pack()
    c.create_image(0,0,anchor="nw",image=photo)
    c.create_oval(sx-17,sy-17,sx+17,sy+17,fill=MINT,outline=BG,width=3)
    c.create_text(sx,sy,text="1",fill=BG,font=("Consolas",13,"bold"))
    tk.Label(dialog, text="站在 1 号点持竿，面向黄箭头所指的水面。", bg=BG, fg=FG,
             font=("Microsoft YaHei UI",11,"bold")).pack(pady=(12,2))
    side = "左" if driver.path.side < 0 else "右"
    way = "右" if driver.path.side < 0 else "左"
    tip = "按起点估算，不开图纠偏。" if driver.by_time else "自动开图校正。"
    tk.Label(dialog, text=f"沿箭头走时水在{side}侧，面对水面后向{way}横移。{tip}", bg=BG, fg=MINT).pack(pady=3)
    row = tk.Frame(dialog, bg=BG)
    row.pack(pady=12)
    ok = tk.BooleanVar(master=master,value=False)
    def accept():
        ok.set(True)
        dialog.destroy()
    tk.Button(row,text="返回",command=dialog.destroy,bg="#27415b",fg=FG,relief="flat",padx=16).pack(side="left",padx=5)
    tk.Button(row,text="已站好，开始",command=accept,bg=MINT,fg=BG,relief="flat",padx=22).pack(side="left",padx=5)
    dialog.bind("<Escape>",lambda e: dialog.destroy())
    dialog.grab_set()
    dialog.wait_window()
    return ok.get()

class RiverOverlay:
    """随客户区移动，鼠标穿透、禁止激活，开大地图及切出游戏时隐藏。"""

    def __init__(self, root, driver):
        self.driver = driver
        self.win = tk.Toplevel(root)
        self.win.withdraw()
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", .89)
        self.label = tk.Label(self.win, bd=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True)
        self.win.update_idletasks()
        self.hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id()) or self.win.winfo_id()
        style = win32gui.GetWindowLong(self.hwnd, win32con.GWL_EXSTYLE)
        win32gui.SetWindowLong(self.hwnd, win32con.GWL_EXSTYLE, style | win32con.WS_EX_LAYERED |
                               win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE)
        ctypes.windll.user32.SetWindowDisplayAffinity(self.hwnd, 0x11)
        self.key = None

    def update(self, runner):
        driver = self.driver
        wm = runner.window_manager
        info = wm.find_game_window()
        if driver.reading_map or not info or not wm.is_foreground(info.hwnd):
            if self.key is not None:
                self.win.withdraw()
                self.key = None
            return
        rect = runner.capture.get_client_rect()
        if not rect or min(rect.w, rect.h) < 100:
            return
        x, y, w, h = mini_rect(driver.base, driver.settings, rect.w, rect.h)
        pose = runner.context.navigator.last_pose
        key = (rect, pose, driver.target)
        if self.key == key:
            return
        self.key = key
        self.photo = _photo(miniature(driver.base, driver.route.positions, driver.settings,
                                      w, h, pose, driver.target))
        self.label.configure(image=self.photo)
        self.win.geometry(f"{w}x{h}")
        self.win.deiconify()
        win32gui.SetWindowPos(self.hwnd, win32con.HWND_TOPMOST, rect.x+x, rect.y+y, w, h,
                              win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW)

    def destroy(self):
        self.win.destroy()
