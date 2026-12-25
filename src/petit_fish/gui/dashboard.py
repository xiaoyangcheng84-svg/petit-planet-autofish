"""中文钓鱼控制台。控件只显示中文，读写沿用现有配置键。"""
import tkinter as tk
from tkinter import font as tkfont, ttk

from petit_fish import __version__
from petit_fish.core.config import list_profiles
from petit_fish.core.types import FishingMode
from petit_fish.navigation.schema import NavigationRoute, list_routes
from .labels import CAPTURE, INPUT, LOCATION, PROFILES, FISH, route_names

from .island import (
    BG, PANEL, FIELD, FG, MUTED, MINT, INK, SUN, GOLD, PAPER, HONEY,
    Pill, card, badge, rounded, draw_coast, paint_header, sparkle, switch_images,
)

MODE_LABELS = [
    ("中央渔场巡钓", FishingMode.FARM.value),
    ("走线模式", FishingMode.LINE.value),
    ("沿海找鱼", FishingMode.PATROL.value),
    ("原地钓鱼", FishingMode.FIXED.value),
    ("仅辅助拉鱼钩", FishingMode.HOOK_ONLY.value),
    ("按路线钓鱼", FishingMode.ROUTE.value),
    ("只跑路线，不钓鱼", FishingMode.NAV_ONLY.value),
]
LABEL_TO_MODE = dict(MODE_LABELS)
MODE_TO_LABEL = {v: k for k, v in MODE_LABELS}
HINT = {
    FishingMode.LINE.value: "站在任意一条白线旁，持竿沿线向前看。自动观察两侧水面，钓完回线，尽头折返。",
    FishingMode.FARM.value: "推荐从中央平台下方直岸偏右起步，面向下方水塘。海边请选「沿海找鱼」。",
    FishingMode.PATROL.value: "沿海岸行走，发现鱼就停下抛竿。遇桥会折返。",
    FishingMode.FIXED.value: "角色留在原地，只钓附近能抛到的鱼。",
    FishingMode.HOOK_ONLY.value: "手动走位、转镜和抛竿。程序只负责监测咬钩、提竿收线和结算计数，不移动、不转镜、不自动抛竿。",
    FishingMode.ROUTE.value: "河鱼岸线边走边找鱼。其他路线按钓点停靠。",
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
    style.configure("Sea.Vertical.TScrollbar", gripcount=0, arrowsize=px(10), background="#d5c9a8",
                    troughcolor=PANEL, darkcolor=PANEL, lightcolor=PANEL, bordercolor=PANEL,
                    arrowcolor=MUTED, relief="flat")
    style.configure("Sea.Horizontal.TScale", background=MINT, troughcolor=FIELD,
                    lightcolor=MINT, darkcolor=MINT, bordercolor=FIELD, sliderlength=px(17))
    style.map("Sea.Horizontal.TScale", background=[("active", SUN)])
    style.configure("Sea.TCombobox", padding=(px(2),px(5)), arrowsize=px(14), foreground=FG,
                    fieldbackground=FIELD, background=FIELD, arrowcolor=MINT,
                    lightcolor=FIELD, darkcolor=FIELD, bordercolor=FIELD)
    style.map("Sea.TCombobox", fieldbackground=[("readonly",FIELD)], foreground=[("readonly", FG)],
              selectbackground=[("readonly",FIELD)], selectforeground=[("readonly",FG)],
              bordercolor=[("focus", MINT)], background=[("readonly",FIELD)])
    def row(parent, color=PANEL, **kw):
        f = tk.Frame(parent,bg=color)
        f.pack(fill="x",**kw)
        return f
    def label(parent, text, n=14, color=FG, bold=False, **kw):
        return tk.Label(parent, text=text, font=font(n,bold), bg=parent["bg"], fg=color,
                        bd=0, anchor="w", **kw)
    def button(parent, text, action, bg=FIELD, fg=FG, n=14, **kw):
        return Pill(parent,text,action,bg,fg,font(n,True),px,**kw)

    head = tk.Canvas(root,bg=HONEY,height=px(77),bd=0,highlightthickness=0)
    head.pack(fill="x",pady=(0,px(4)))
    mark = badge(head,px(49),"logo")
    mark.place(x=px(18),y=px(9))
    refresh = button(head,"重新检测",app._refresh_window_status,INK,PAPER,13,icon="refresh")
    refresh.place(relx=1,x=-px(18),y=px(33),anchor="e",height=px(36))
    tabs = tk.Frame(head,bg=INK)
    tab_width = px(390)

    def fit_header(_=None):
        w, h = head.winfo_width(), head.winfo_height()
        if w < 2:
            return
        paint_header(head,w,h,px)
        head.create_text(px(77),px(33),text="星布谷地",font=font(22,True),anchor="w",fill=INK)
        head.create_text(px(174),px(34),text="通用版",font=font(18,True),anchor="w",fill=FG)
        # 窄窗右侧完整保留权限和操作提示，版本号可从窗口标题查看。
        if w >= px(1070):
            head.create_text(px(258),px(36),text=__version__,font=font(12),anchor="w",fill=FG)
        mid = w//2
        rounded(head,mid-tab_width//2-px(13),px(10),tab_width+px(26),px(47),px(24),INK)
        tabs.place(x=mid,y=px(33),anchor="center",width=tab_width,height=px(37))
        status, _, detail = app.var_window_status.get().partition("\n")
        right = w-px(30)-refresh.winfo_reqwidth()
        color = MINT if status=="游戏已连接" else "#934817"
        box = head.create_text(right,px(23 if detail else 33),anchor="e",fill=INK,
                               font=font(13,True),text=status)
        x = head.bbox(box)[0]-px(9)
        y = px(23 if detail else 33)
        head.create_oval(x-px(4),y-px(4),x+px(4),y+px(4),fill=color,outline=PAPER,width=px(1))
        head.create_text(right,px(44),anchor="e",text=detail,fill=FG,font=font(12))

    head.bind("<Configure>",fit_header)
    app.var_window_status.trace_add("write",lambda *_:fit_header())
    main = tk.Frame(root,bg=BG)
    main.pack(fill="both",expand=True,padx=px(18),pady=(0,px(15)))
    side = card(main,px,side="left",fill="y",pad=10)
    side.configure(width=px(336))
    side.pack_propagate(False)
    foot = row(side,side="bottom",padx=px(8),pady=px(9))
    hot = row(foot,side="bottom",pady=(px(9),0))
    keys = tk.Frame(hot,bg=PANEL)
    keys.pack()
    for key, tip in ((app.config.hotkeys.toggle_run,"暂停 / 继续"),(app.config.hotkeys.emergency_stop,"立即停止")):
        label(keys,key.upper(),12,FG,True).pack(side="left",padx=(px(10),px(5)))
        label(keys,tip,12,MUTED).pack(side="left",padx=(0,px(8)))
    app._btn_stop = button(foot,"停止",app._stop_session,INK,PAPER,15,icon="stop")
    app._btn_stop.pack(side="right",ipady=px(6))
    app._btn_stop.configure(state="disabled")
    app._btn_start = button(foot,"开始钓鱼",app._primary_action,SUN,INK,17,icon="play",raised=True)
    app._btn_start.pack(side="left",fill="x",expand=True,ipady=px(6),padx=(0,px(9)))
    pages, buttons = [], []
    holder = tk.Frame(side,bg=PANEL)
    holder.pack(fill="both",expand=True)
    def show(index):
        app._cook_tab = (index == 3)
        if not app._running and hasattr(app, "_start_label"):
            app._btn_start.configure(text="开始做菜" if app._cook_tab else app._start_label)
            app._display_mode(app._cook_tab)
        for i,btn in enumerate(buttons):
            btn.configure(bg=SUN if i==index else INK,fg=INK if i==index else PAPER)
        pages[index].tkraise()
    app._show_page = show
    for i, title in enumerate(("常用设置", "高级设置", "工具箱", "自动做菜")):
        btn = button(tabs,title,lambda i=i:show(i))
        btn.place(relx=i/4,rely=0,relwidth=1/4,relheight=1)
        buttons.append(btn)
        shell = tk.Frame(holder,bg=PANEL)
        shell.place(relwidth=1,relheight=1)
        pages.append(shell)
    show(0)
    def page(shell):
        canvas = tk.Canvas(shell,bg=PANEL,highlightthickness=0)
        sb = ttk.Scrollbar(shell,command=canvas.yview,style="Sea.Vertical.TScrollbar")
        canvas.configure(yscrollcommand=sb.set)
        body = tk.Frame(canvas,bg=PANEL,padx=px(12),pady=px(5))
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
    from petit_fish.cooking.ui import CookPanel
    common, advanced, tools, cook = map(page,pages)
    app.cook_panel = CookPanel(cook, app, px, font)
    def heading(parent,text,kind):
        line = row(parent,pady=(px(8),px(5)))
        badge(line,px(28),kind).pack(side="left",padx=(0,px(7)))
        label(line,text,17,FG,True).pack(side="left")
        rule = tk.Canvas(line,width=1,height=px(18),bg=PANEL,bd=0,highlightthickness=0)
        rule.pack(side="left",fill="x",expand=True,padx=(px(10),0))
        def draw(e):
            rule.delete("all")
            rule.create_line(0,e.height/2,e.width-px(17),e.height/2,
                             fill="#dfc995",width=px(1.5),dash=(px(3),px(4)))
            sparkle(rule,e.width-px(7),e.height/2,px(7),"#e9ad45")
        rule.bind("<Configure>",draw)
    def hint(parent,text,**kw):
        note = label(parent,text,13,MUTED,justify="left",wraplength=px(290),**kw)
        note.pack(fill="x",pady=(px(2),px(5)))
        return note
    def field(parent):
        bg = tk.Canvas(parent,bg=PANEL,width=1,height=px(34),bd=0,highlightthickness=0)
        bg.pack(side="left",expand=True,fill="x")
        def paint(e):
            bg.delete("all")
            rounded(bg,0,0,e.width,e.height,px(14),FIELD)
        bg.bind("<Configure>",paint)
        return bg
    def choice(parent,title,var,values):
        line = row(parent,pady=px(5))
        label(line,title,width=8).pack(side="left")
        entry = Choice(field(line),var,values,font())
        entry.place(x=px(10),relwidth=1,width=-px(20),rely=.5,anchor="w")
        entry.bind("<MouseWheel>",lambda _:"break")
        return entry
    switches = switch_images(px)
    def toggle(parent,text,var):
        line = row(parent,pady=px(5))
        knob = tk.Checkbutton(line,variable=var,bg=PANEL,selectcolor=PANEL,indicatoron=False,
                              activebackground=PANEL,relief="flat",image=switches[0],
                              selectimage=switches[1],cursor="hand2",highlightthickness=0,bd=0)
        knob.images = switches
        knob.pack(side="right")
        title = label(line,text,14,FG,cursor="hand2")
        title.pack(side="left",expand=True,fill="x")
        title.bind("<Button-1>",lambda _:knob.invoke())
    def scale_row(title,var,lo,hi):
        line = row(advanced,pady=px(6))
        label(line,title).pack(side="left")
        value = label(line,"",13,MINT,True,width=5)
        value.pack(side="right")
        def sync(*_):
            value.configure(text=f"{var.get():.2f}")
        var.trace_add("write",sync)
        sync()
        slider = ttk.Scale(line,from_=lo,to=hi,orient="horizontal",variable=var,
                           style="Sea.Horizontal.TScale",length=px(90))
        slider.pack(side="left",fill="x",expand=True,padx=px(10))
        slider.bind("<ButtonRelease-1>",lambda _:var.set(round(var.get(),2)))

    heading(common,"钓鱼计划","float")
    choice(common,"钓鱼模式",app.var_mode_label,{s:s for s,_ in MODE_LABELS})
    mode_hint = hint(common,"")
    mode_row = row(common)
    choose_side = choice(mode_row,"出发方向",app.var_direction,{s:s for s in ("面海向右","面海向左")})
    sand_row = tk.Frame(mode_row,bg=PANEL)
    toggle(sand_row,"沿干湿沙滩分界线纠偏",app.var_sand_guide)
    app._combo_route = choice(mode_row,"选择路线",app.var_route,route_names(list_routes(app.project_root)))
    edit_row = tk.Frame(mode_row,bg=PANEL)
    button(edit_row,"编辑路线",app._open_route_editor).pack(side="left",expand=True,fill="x",padx=(0,px(3)))
    button(edit_row,"导入新地图",lambda: app._open_route_editor(river=True)).pack(side="left",expand=True,fill="x")
    farm_map = button(mode_row,"查看地图和推荐起点",app._open_farm_map,FIELD,FG,13,icon="map")
    region = tk.Frame(common,bg=PANEL)
    filter_row = choice(region,"选择鱼种",app.var_filter,FISH).master.master
    cap = row(region,pady=px(5))
    label(cap,"钓几条停",width=8).pack(side="left")
    def step(amount):
        try:
            count = app.var_max_catches.get()
        except (ValueError,tk.TclError):
            count = 0
        app.var_max_catches.set(max(0,min(9999,count+amount)))
    for direction in (-1,1):
        btn = button(cap,"−" if direction<0 else "+",lambda d=direction:step(d),FIELD,FG,17)
        btn.configure(width=px(32),height=px(32))
        btn.pack(side="left")
        if direction < 0:
            counter = tk.Entry(cap,textvariable=app.var_max_catches,width=5,font=font(15,True),
                               bg=PANEL,fg=MINT,insertbackground=FG,justify="center",relief="flat")
            counter.pack(side="left",ipady=px(3))
    label(cap,"0 表示不限",13,MUTED).pack(side="left",padx=px(10))
    heading(region,"自动助手","leaf")
    toggle(region,"力气不足时按 Z 吃食物",app.var_auto_eat)
    hint(region,"请先把食物放进游戏的 Z 快捷栏。")
    toggle(region,"领取月卡和季卡的每日奖励",app.var_auto_claim)
    def update_mode(*_):
        current = LABEL_TO_MODE.get(app.var_mode_label.get(),FishingMode.PATROL.value)
        river = False
        if current in (FishingMode.ROUTE.value, FishingMode.NAV_ONLY.value):
            try:
                river = NavigationRoute.from_file(app.project_root/app.var_route.get()).info.river is not None
            except (OSError, ValueError):
                pass
        mode_hint.configure(text=HINT[current])
        if river:
            mode_hint.configure(text="河鱼岸线 · 请站到 1 号起点，拿好鱼竿并面向水面。", fg=MINT)
        else:
            mode_hint.configure(fg=MUTED)
        choose_side.master.master.pack_forget()
        sand_row.pack_forget()
        app._combo_route.master.master.pack_forget()
        edit_row.pack_forget()
        farm_map.pack_forget()
        if current == FishingMode.PATROL.value:
            choose_side.master.master.pack(fill="x",pady=px(5))
            sand_row.pack(fill="x")
        elif current == FishingMode.FARM.value:
            farm_map.pack(fill="x",pady=px(3))
        elif current in (FishingMode.ROUTE.value, FishingMode.NAV_ONLY.value):
            app._combo_route.master.master.pack(fill="x",pady=px(5))
            edit_row.pack(fill="x",pady=px(3))
        if current == FishingMode.NAV_ONLY.value:
            region.pack_forget()
            app._start_label = "开始跑路线"
        else:
            region.pack(fill="x")
            if current == FishingMode.HOOK_ONLY.value:
                filter_row.pack_forget()
            else:
                filter_row.pack(before=cap,fill="x",pady=px(5))
            app._start_label = ("开始渔场巡钓" if current == FishingMode.FARM.value else
                                "开始走线钓鱼" if current == FishingMode.LINE.value else
                                "开始辅助拉钩" if current == FishingMode.HOOK_ONLY.value else
                                "开始河鱼巡钓" if river else
                                "开始沿海找鱼" if current == FishingMode.PATROL.value else "开始钓鱼")
        if not app._running:
            app._btn_start.configure(text="开始做菜" if app._cook_tab else app._start_label)
    app.var_mode_label.trace_add("write",update_mode)
    app.var_route.trace_add("write",update_mode)
    update_mode()
    heading(advanced,"识别与操作","tune")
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
    toggle(advanced, "本地采集鱼影样本", app.var_samples)
    hint(advanced, "仅保存游戏画面至 logs/samples，可能含 UID 和聊天内容。默认关闭。")
    heading(advanced,"离线练习专用","demo")
    toggle(advanced,"练习时显示抛竿力度条",app.var_use_power_bar)
    scale_row("开始警戒",app.var_warn_enter,.15,.55)
    scale_row("松线防断",app.var_danger_enter,.35,.85)
    heading(tools,"随身工具","folder")
    grid = tk.Frame(tools,bg=PANEL)
    grid.pack(fill="x",pady=px(8))
    for i,(name,icon,action) in enumerate((
        ("离线练习","demo",app._start_demo), ("编辑路线","map",app._open_route_editor),
        ("环境自检","check",app._show_doctor_dialog), ("渔场地图","map",app._open_farm_map),
        ("校准画面","tune",app._open_calibrator), ("软件目录","folder",app._open_data_dir),
    )):
        tile = badge(grid,px(58),icon)
        btn = tk.Button(grid,text=name,image=tile.icon,compound="top",command=action,
                        bg=PANEL,fg=FG,font=font(13,True),activebackground=FIELD,
                        activeforeground=MINT,relief="flat",bd=0,highlightthickness=0,
                        padx=0,pady=px(5),cursor="hand2")
        btn.icon = tile.icon
        tile.destroy()
        btn.grid(row=i//3,column=i%3,sticky="ew",pady=px(6))
        grid.columnconfigure(i%3,weight=1,uniform="tool")
        btn.bind("<Enter>",lambda e:e.widget.configure(bg=FIELD))
        btn.bind("<Leave>",lambda e:e.widget.configure(bg=PANEL))
        if i==0:
            app._btn_demo = btn
    heading(tools,"使用提示","book")
    hint(tools,"离线练习使用模拟画面，可以先试试抛竿。")
    hint(tools,"操作无响应时，点「环境自检」检查权限。")
    hint(tools,"运行中按 F8 保存截图，文件在 logs 目录。")

    right = tk.Frame(main,bg=BG)
    right.pack(side="right",fill="both",expand=True,padx=(px(14),0))
    summary = card(right,px,fill="x",pady=(0,px(10)),pad=8)
    sizes = [(n,tkfont.Font(font=font(n,True))) for n in range(16,10,-1)]
    def fit_value(display,value):
        last = None
        def fit(*_):
            nonlocal last
            key = (display.winfo_width(),value.get())
            if last == key or key[0] < 2:
                return
            last = key
            n = next((n for n,f in sizes if f.measure(key[1]) <= key[0]-4),11)
            display.configure(font=font(n,True))
        value.trace_add("write",fit)
        display.bind("<Configure>",fit)
    app._stat_headers = []
    for i,(name,value,color) in enumerate((
        ("当前状态",app.stat_state,MINT),("本次钓获",app.stat_catches,GOLD),("抛竿次数",app.stat_casts,FG),
        ("移动情况",app.stat_nav,FG),("鱼线状态",app.stat_tension,FG),("平均效率",app.stat_rate,FG))):
        cell = tk.Frame(summary,bg=PANEL,padx=px(8),pady=px(6))
        summary.columnconfigure(i%3,weight=1,uniform="stat")
        cell.grid(row=i//3,column=i%3,sticky="ew")
        badge(cell,px(39),("start","fish","float","compass","hook","meter")[i]).pack(
            side="left",padx=(0,px(8)))
        body = tk.Frame(cell,bg=PANEL)
        body.pack(side="left",fill="x",expand=True)
        header = label(body,name,13,MUTED)
        header.pack(anchor="w")
        app._stat_headers.append(header)
        display = label(body,"",16,color,True,textvariable=value,width=1)
        display.pack(fill="x",pady=(px(1),0))
        fit_value(display,value)
    footer = card(right,px,fill="x",side="bottom",pady=(px(10),0),pad=8)
    bar = row(footer,padx=px(9),pady=(0,px(4)))
    badge(bar,px(27),"book").pack(side="left",padx=(0,px(6)))
    label(bar,"运行记录",15,FG,True).pack(side="left")
    logs = tk.Frame(footer,bg=PANEL)
    logs.pack(fill="x",padx=px(13),pady=(0,px(5)))
    app._log_box = tk.Text(logs,bg=PANEL,fg=MUTED,font=font(13),wrap="word",highlightthickness=0,
                           relief="flat",state="disabled",height=4,bd=0,spacing3=px(2))
    scroll = ttk.Scrollbar(logs,command=app._log_box.yview,style="Sea.Vertical.TScrollbar")
    app._log_box.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y")
    app._log_box.pack(side="left",fill="both",expand=True)
    def toggle_log():
        if logs.winfo_manager():
            logs.pack_forget()
            fold.configure(text="展开")
        else:
            logs.pack(fill="x",padx=px(13),pady=(0,px(5)))
            fold.configure(text="收起")
    fold = button(bar,"收起",toggle_log,FIELD,FG,12)
    fold.pack(side="right")
    app._append_log("准备好后点击开始，程序会切回游戏。请保持游戏在前台。")
    app._append_log("白线、黄线会持续收线，红线会短按防断。")
    preview = card(right,px,fill="both",expand=True,pad=8)
    canvas = app._preview_canvas = tk.Canvas(preview,bg="#d7eee0",highlightthickness=0,bd=0,width=1,height=1)
    canvas.pack(fill="both",expand=True)
    def layout_preview(e):
        if app._preview_photo is None:
            draw_coast(canvas, e.width, e.height, font)
        elif app._last_raw_frame is not None:
            app._update_preview_widget(app._last_raw_frame,app._preview_overlays)
    canvas.bind("<Configure>",layout_preview)
