"""中文钓鱼控制台。控件只显示中文，读写沿用现有配置键。"""
import math
import random
import tkinter as tk
from tkinter import ttk, scrolledtext

from petit_fish import __version__
from petit_fish.core.config import list_profiles
from petit_fish.core.types import FishingMode
from petit_fish.navigation.schema import list_routes
from .labels import CAPTURE, INPUT, LOCATION, PROFILES, FISH, route_names

BG, PANEL, FIELD = "#0b1823", "#122636", "#1c384a"
FG, MUTED, MINT, GOLD = "#f2f8f9", "#abc2ce", "#59e4c5", "#ffce82"
MODE_LABELS = [
    ("沿海找鱼（推荐）", FishingMode.PATROL.value),
    ("原地钓鱼", FishingMode.FIXED.value),
    ("按路线钓鱼", FishingMode.ROUTE.value),
    ("只跑路线，不钓鱼", FishingMode.NAV_ONLY.value),
]
LABEL_TO_MODE = dict(MODE_LABELS)
MODE_TO_LABEL = {v: k for k, v in MODE_LABELS}
HINT = {
    FishingMode.PATROL.value: "沿海岸行走，发现鱼就停下抛竿。遇桥会折返。",
    FishingMode.FIXED.value: "角色留在原地，只钓附近能抛到的鱼。",
    FishingMode.ROUTE.value: "按选定路线走，到钓点后自动找鱼。",
    FishingMode.NAV_ONLY.value: "沿选定路线移动，不会抛竿。适合先试走。",
}


class Choice(ttk.Combobox):
    """下拉框双向映射，切换配置后显示值也随之更新。"""
    def __init__(self, parent, var, options, font, **kwargs):
        self.var = var
        super().__init__(parent, style="Sea.TCombobox", state="readonly", font=font, width=10,
                         takefocus=True, **kwargs)
        self.set_options(options)
        var.trace_add("write", self._sync)
        self.bind("<<ComboboxSelected>>", self._select)

    def set_options(self, options):
        self.keys = list(options)
        self.names = list(options.values())
        self.configure(values=self.names)
        self._sync()

    def _select(self, _event):
        i = self.current()
        if i >= 0:
            self.var.set(self.keys[i])

    def _sync(self, *_):
        value = self.var.get()
        if value in self.keys:
            self.current(self.keys.index(value))
        else:
            self.set(value)


def draw_coast(canvas, w, h, font):
    """待机画面，按可用空间绘制海岸、月光和浮漂。"""
    canvas.delete("all")
    if w < 80 or h < 60:
        return
    horizon = int(h*.61)
    rng = random.Random(42)
    for i in range(60):
        t = i/60
        r, g, b = ((15+15*t, 42+84*t, 59+86*t) if t < .61 else
                   (13+10*(1-t), 46+92*(1-t), 63+83*(1-t)))
        canvas.create_rectangle(0, h*t, w, h*(t+1/60)+1,
                                fill=f"#{int(r):02x}{int(g):02x}{int(b):02x}", outline="")
    for _ in range(37):
        x, y = rng.uniform(.54,.98)*w, rng.uniform(.04,.48)*h
        canvas.create_line(x,y,x+1,y+1,fill="#93cfde",width=rng.choice([1,1,2]))
    mx, my = w*.78, h*.30
    for size, color in ((.145,"#246079"),(.125,"#39778b"),(.099,"#ffe4aa")):
        r = h*size
        canvas.create_oval(mx-r,my-r,mx+r,my+r,fill=color,outline="")
    for phase, base, color in ((0, .49,"#215466"), (2, .55,"#153f50")):
        pts = [(0,horizon)]
        for i in range(40):
            y = base+.044*math.sin(.54*i+phase)+.012*math.cos(i*1.4)
            pts.append((w*i/39,h*y))
        canvas.create_polygon(*pts,(w,horizon),fill=color,outline="")
    canvas.create_line(0,horizon,w,horizon,fill="#5aa6aa")
    for _ in range(90):
        x, y = rng.random()*w, rng.uniform(.62,.98)*h
        color = "#ffd799" if abs(x-mx) < .065*w else "#317483"
        canvas.create_line(x,y,x+rng.uniform(4, .05*w),y,fill=color)
    x, y = .83*w, .78*h
    for radius in (.058,.09):
        canvas.create_oval(x-w*radius,y-h*radius*.32,x+w*radius,y+h*radius*.32,outline="#6cb9bc")
    canvas.create_line(.995*w,0,.85*w,.28*h,x,y-12,smooth=True,width=1,fill="#93cccf")
    canvas.create_line(x,y-27,x,y,fill=FG,width=2)
    canvas.create_oval(x-7,y-15,x+7,y+1,fill="#ff895d",outline="")
    canvas.create_line(x-7,y-5,x+7,y-5,fill=FG,width=4)
    for i in range(49):
        canvas.create_rectangle(w*i/80,0,w*(i+1)/80+1,h,fill="#102b3c",outline="",
                                stipple="" if i < 38 else ("gray75" if i<42 else "gray50" if i<46 else "gray25"))
    if h < 170:
        canvas.create_text(20,h/2,anchor="w",text="到岸边拿好鱼竿，关掉地图后点击开始",fill=FG,font=font(14))
        return
    canvas.create_text(.055*w, .20*h, anchor="w",text="出发前，准备好这三步",fill=FG,font=font(20,True))
    for i, step in enumerate(("走到岸边，拿出鱼竿", "关掉地图，让海面和岸边同时入镜", "选好模式，点击左下角的开始按钮")):
        yy = h*(.40+.18*i)
        canvas.create_text(.055*w,yy,text=f"0{i+1}",font=font(14,True),fill=MINT,anchor="w")
        canvas.create_text(.055*w+abs(font(34)[1]),yy,text=step,font=font(14),fill="#d4e7ed",anchor="w")


def build_layout(app):
    root = app.root
    scale = max(.92, min(1.5, root.winfo_fpixels("1i")/96, root.winfo_screenwidth()/1160,
                        root.winfo_screenheight()/805))
    def px(v):
        return round(v*scale)
    def font(n=14, bold=False):
        return ("Microsoft YaHei UI", -px(n), "bold" if bold else "normal")
    root.configure(bg=BG)
    root.geometry(f"{min(px(1220),root.winfo_screenwidth()-50)}x{min(px(805),root.winfo_screenheight()-92)}")
    root.minsize(min(px(963),root.winfo_screenwidth()-35), min(px(630),root.winfo_screenheight()-85))
    root.option_add("*TCombobox*Listbox.font", font())
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Sea.TCombobox", padding=px(6), arrowsize=px(14), foreground=FG,
                    fieldbackground=FIELD, background=FIELD, arrowcolor=MINT,
                    lightcolor=FIELD, darkcolor=FIELD, bordercolor=FIELD)
    style.map("Sea.TCombobox", fieldbackground=[("readonly",FIELD)], foreground=[("readonly", FG)],
              selectbackground=[("readonly",FIELD)], selectforeground=[("readonly",FG)],
              bordercolor=[("focus", MINT)])
    def row(parent, color=PANEL, **kw):
        f = tk.Frame(parent,bg=color)
        f.pack(fill="x",**kw)
        return f
    def label(parent, text, n=14, color=FG, bold=False, **kw):
        return tk.Label(parent, text=text, font=font(n,bold), bg=parent["bg"], fg=color,
                        bd=0, anchor="w", **kw)
    def button(parent, text, action, bg=FIELD, fg=FG, n=14):
        return tk.Button(parent,text=text,command=action,font=font(n,True),bg=bg,fg=fg,
                         activebackground="#2a5366",activeforeground=FG,disabledforeground="#7d96a4",
                         relief="flat",bd=0,cursor="hand2",padx=px(11),pady=px(7))
    head = row(root, BG, padx=px(21), pady=px(14))
    mark = tk.Canvas(head,width=px(44),height=px(39),bg=BG,highlightthickness=0)
    mark.pack(side="left",padx=(0,px(9)))
    mark.create_polygon(*[px(i) for i in (3,10,14,17,3,25)],fill=MINT)
    mark.create_oval(px(10),px(8),px(39),px(27),fill=MINT,outline="")
    mark.create_oval(px(30),px(13),px(34),px(17),fill=BG,outline="")
    mark.create_line(*[px(i) for i in (4,32,13,29,24,35,37,31)],smooth=True,width=2,fill="#5eb7e4")
    label(head,"星布谷地",21,FG,True).pack(side="left")
    label(head,"自动钓鱼",18,MINT,True).pack(side="left",padx=px(10))
    label(head,"v"+__version__,12,MUTED).pack(side="left")
    button(head,"重新检测",app._refresh_window_status).pack(side="right")
    app.window_badge = label(head,"",13,MUTED,textvariable=app.var_window_status)
    app.window_badge.pack(side="right",padx=px(13))

    main = tk.Frame(root,bg=BG)
    main.pack(fill="both",expand=True,padx=px(19),pady=(0,px(17)))
    side = tk.Frame(main,width=px(352),bg=PANEL)
    side.pack(side="left",fill="y")
    side.pack_propagate(False)
    foot = row(side,side="bottom",padx=px(16),pady=px(15))
    hot = row(foot,side="bottom",pady=(px(10),0))
    label(hot,"F9  暂停 / 继续      F10  立即停止",13,MUTED).pack()
    app._btn_stop = button(foot,"停止",app._stop_session,"#553340","#ffb5ad",16)
    app._btn_stop.pack(side="right",ipadx=px(8),ipady=px(4))
    app._btn_stop.configure(state="disabled")
    app._btn_start = button(foot,"开始钓鱼",app._start_live,MINT,"#0b3434",16)
    app._btn_start.pack(side="left",fill="x",expand=True,ipady=px(4),padx=(0,px(9)))
    tabs = row(side)
    pages, buttons = [], []
    holder = tk.Frame(side,bg=PANEL)
    holder.pack(fill="both",expand=True)
    def show(index):
        for i,btn in enumerate(buttons):
            btn.configure(bg=PANEL if i==index else "#0f202e",fg=MINT if i==index else MUTED)
        pages[index].tkraise()
    for i, title in enumerate(("常用设置", "高级设置", "工具箱")):
        btn = button(tabs,title,lambda i=i:show(i))
        btn.pack(side="left",expand=True,fill="x",ipady=px(5))
        buttons.append(btn)
        shell = tk.Frame(holder,bg=PANEL)
        shell.place(relwidth=1,relheight=1)
        pages.append(shell)
    show(0)
    def page(shell):
        canvas = tk.Canvas(shell,bg=PANEL,highlightthickness=0)
        sb = ttk.Scrollbar(shell,command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        body = tk.Frame(canvas,bg=PANEL,padx=px(16),pady=px(10))
        item = canvas.create_window(0,0,anchor="nw",window=body)
        def resize(_):
            canvas.itemconfigure(item,width=canvas.winfo_width())
            canvas.configure(scrollregion=canvas.bbox("all"))
            if body.winfo_reqheight() > shell.winfo_height()+1:
                if not sb.winfo_manager():
                    sb.pack(side="right",fill="y",before=canvas)
            else:
                sb.pack_forget()
                canvas.yview_moveto(0)
        canvas.pack(side="left",fill="both",expand=True)
        canvas.bind("<Configure>",resize)
        body.bind("<Configure>",resize)
        def wheel(e):
            if str(e.widget).startswith(str(shell)) and sb.winfo_manager():
                canvas.yview_scroll(-int(e.delta/120),"units")
        root.bind_all("<MouseWheel>",wheel,add="+")
        return body
    common, advanced, tools = map(page,pages)
    def heading(parent,text):
        label(parent,text,14,MINT,True).pack(anchor="w",pady=(px(10),px(6)))
    def hint(parent,text,**kw):
        note = label(parent,text,13,MUTED,justify="left",wraplength=px(290),**kw)
        note.pack(fill="x",pady=(px(2),px(5)))
        return note
    def choice(parent,title,var,values):
        line = row(parent,pady=px(5))
        label(line,title,width=8).pack(side="left")
        entry = Choice(line,var,values,font())
        entry.pack(side="left",expand=True,fill="x")
        entry.bind("<MouseWheel>",lambda _:"break")
        return entry
    def toggle(parent,text,var):
        tk.Checkbutton(parent,text=text,variable=var,bg=PANEL,fg=FG,selectcolor=FIELD,
                       activebackground=PANEL,activeforeground=MINT,font=font(),anchor="w",
                       cursor="hand2",highlightthickness=0,bd=0).pack(fill="x",pady=px(4))
    def scale_row(title,var,lo,hi):
        line = row(advanced,pady=px(3))
        label(line,title).pack(side="left")
        tk.Scale(line,from_=lo,to=hi,resolution=.01,orient="horizontal",variable=var,
                 bg=PANEL,fg=FG,troughcolor=FIELD,activebackground=MINT,highlightthickness=0,
                 font=font(12),bd=0).pack(side="right",fill="x",expand=True,padx=(px(14),0))

    heading(common,"怎么钓")
    choice(common,"钓鱼模式",app.var_mode_label,{s:s for s,_ in MODE_LABELS})
    mode_hint = hint(common,"")
    mode_row = row(common)
    choose_side = choice(mode_row,"出发方向",app.var_direction,{s:s for s in ("面海向右","面海向左")})
    app._combo_route = choice(mode_row,"选择路线",app.var_route,route_names(list_routes(app.project_root)))
    region = tk.Frame(common,bg=PANEL)
    choice(region,"选择鱼种",app.var_filter,FISH)
    cap = row(region,pady=px(5))
    label(cap,"钓几条停",width=8).pack(side="left")
    tk.Spinbox(cap,from_=0,to=9999,textvariable=app.var_max_catches,width=6,font=font(),
               bg=FIELD,buttonbackground=FIELD,fg=FG,insertbackground=FG,relief="flat").pack(side="left",ipady=px(5))
    label(cap,"0 表示不限",13,MUTED).pack(side="left",padx=px(10))
    tk.Frame(region,bg=FIELD,height=1).pack(fill="x",pady=(px(13),0))
    heading(region,"自动帮我")
    toggle(region,"力气不足时按 Z 吃食物",app.var_auto_eat)
    hint(region,"开启前，先把食物放进游戏的 Z 快捷栏。")
    toggle(region,"领取月卡和季卡的每日奖励",app.var_auto_claim)
    def update_mode(*_):
        current = LABEL_TO_MODE.get(app.var_mode_label.get(),FishingMode.PATROL.value)
        mode_hint.configure(text=HINT[current])
        choose_side.master.pack_forget()
        app._combo_route.master.pack_forget()
        if current == FishingMode.PATROL.value:
            choose_side.master.pack(fill="x",pady=px(5))
        elif current != FishingMode.FIXED.value:
            app._combo_route.master.pack(fill="x",pady=px(5))
        if current == FishingMode.NAV_ONLY.value:
            region.pack_forget()
            app._btn_start.configure(text="开始跑路线")
        else:
            region.pack(fill="x")
            app._btn_start.configure(text="开始钓鱼")
    app.var_mode_label.trace_add("write",update_mode)
    update_mode()
    heading(advanced,"识别与操作")
    hint(advanced,"正常使用无需调整。更改后下次启动钓鱼时生效。")
    profiles = list_profiles(app.project_root) or ["default_1080p"]
    app._combo_profile = choice(advanced,"场景预设",app.var_profile,{v:PROFILES.get(v,v) for v in profiles})
    app._combo_profile.bind("<<ComboboxSelected>>",lambda _:app._reload_profile(),add="+")
    choice(advanced,"画面获取",app.var_capture,CAPTURE)
    choice(advanced,"按键方式",app.var_input,INPUT)
    choice(advanced,"路线定位",app.var_localizer,LOCATION)
    scale_row("抛竿灵敏度",app.var_drag_gain,.1,1.5)
    hint(advanced,"总是抛过头就调低，投不够远就调高。")
    toggle(advanced,"识别渔获弹窗中的文字",app.var_enable_ocr)
    heading(advanced,"仅用于离线练习")
    toggle(advanced,"练习时显示抛竿力度条",app.var_use_power_bar)
    scale_row("开始警戒",app.var_warn_enter,.15,.55)
    scale_row("松线防断",app.var_danger_enter,.35,.85)
    heading(tools,"练习与路线")
    app._btn_demo = button(tools,"离线练习",app._start_demo)
    app._btn_demo.pack(fill="x",pady=px(4))
    hint(tools,"不用打开游戏，在模拟画面中试钓。")
    button(tools,"编辑钓鱼路线",app._open_route_editor).pack(fill="x",pady=px(4))
    heading(tools,"遇到问题")
    for caption,action in (("检查游戏和运行权限",app._show_doctor_dialog),
                           ("显示或隐藏识别框   F7",app._overlay.toggle),
                           ("校准识别区域和颜色",app._open_calibrator),
                           ("打开软件目录",app._open_data_dir)):
        button(tools,caption,action).pack(fill="x",pady=px(4))
    hint(tools,"运行中按 F8 保存游戏截图，文件在 logs 目录。")

    right = tk.Frame(main,bg=BG)
    right.pack(side="right",fill="both",expand=True,padx=(px(14),0))
    summary = row(right,pady=(0,px(12)))
    for i,(name,value,color) in enumerate((
        ("当前状态",app.stat_state,MINT),("本次钓获",app.stat_catches,GOLD),("抛竿次数",app.stat_casts,FG),
        ("移动情况",app.stat_nav,FG),("鱼线状态",app.stat_tension,FG),("平均效率",app.stat_rate,FG))):
        card = tk.Frame(summary,bg=PANEL,padx=px(14),pady=px(8))
        summary.columnconfigure(i%3,weight=1,uniform="stat")
        card.grid(row=i//3,column=i%3,sticky="ew")
        label(card,name,12,MUTED).pack(anchor="w")
        label(card,"",15,color,True,textvariable=value,width=1).pack(fill="x",pady=(px(2),0))
    footer = row(right,side="bottom",pady=(px(12),0))
    bar = row(footer,padx=px(15),pady=px(7))
    label(bar,"运行记录",14,FG,True).pack(side="left")
    app._log_box = scrolledtext.ScrolledText(footer,bg=PANEL,fg=MUTED,font=font(12),wrap="word",
                                             relief="flat",state="disabled",height=5,bd=0)
    app._log_box.pack(fill="x",padx=px(15),pady=(0,px(10)))
    def toggle_log():
        if app._log_box.winfo_manager():
            app._log_box.pack_forget()
            fold.configure(text="展开")
        else:
            app._log_box.pack(fill="x",padx=px(15),pady=(0,px(10)))
            fold.configure(text="收起")
    fold = button(bar,"收起",toggle_log,PANEL,MINT,12)
    fold.pack(side="right")
    app._append_log("准备好后点击开始，程序会切回游戏。请保持游戏在前台。")
    app._append_log("白线、黄线会持续收线，红线会短按防断。")
    canvas = app._preview_canvas = tk.Canvas(right,bg="#102b3c",highlightthickness=0,bd=0,width=1,height=1)
    canvas.pack(fill="both",expand=True)
    def layout_preview(e):
        if app._preview_photo is None:
            draw_coast(canvas, e.width, e.height, font)
        elif app._last_raw_frame is not None:
            app._update_preview_widget(app._last_raw_frame,app._preview_overlays)
    canvas.bind("<Configure>",layout_preview)
