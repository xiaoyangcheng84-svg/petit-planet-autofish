"""海岛主题控件与待机插画。图形按窗口缩放绘制，无需游戏资源。"""
import math
import tkinter as tk
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageTk

BG, PANEL, FIELD = "#eeeacf", "#fffbeb", "#f1ecd6"
FG, MUTED, MINT, GOLD = "#513e30", "#77674e", "#207968", "#a25a19"
INK, SUN, PAPER = "#3e342f", "#ffcf58", "#fffae2"
HONEY = "#f5c75d"


def rounded(canvas, x, y, w, h, radius, color):
    r = max(0, min(radius, w/2, h/2))
    return canvas.create_polygon(x+r,y, x+w-r,y, x+w,y,x+w,y+r, x+w,y+h-r,x+w,y+h,
                                 x+w-r,y+h,x+r,y+h,x,y+h,x,y+h-r,x,y+r,x,y,
                                 smooth=True, splinesteps=24, fill=color, outline="")


def sparkle(c, x, y, r, color):
    c.create_polygon(x,y-r,x+.3*r,y-.3*r,x+r,y,x+.3*r,y+.3*r,
                     x,y+r,x-.3*r,y+.3*r,x-r,y,x-.3*r,y-.3*r, fill=color)


def paint_header(c, w, h, px):
    c.delete("all")
    # 浅色轨道纹和波浪下沿。
    for i in range(px(50), w+px(60), px(260)):
        c.create_oval(i-px(44), -px(32), i+px(42), px(50), width=px(7), outline="#f9d071")
        c.create_oval(i-px(68), -px(6), i+px(62), px(24), width=px(4), outline="#f9d071")
        sparkle(c, i+px(91), px(12), px(7), "#ffdc84")
        sparkle(c, i+px(143), px(54), px(6), "#ffe398")
    for y, col in ((10, "#f9df98"), (7, BG)):
        edge = [(i, h-px(y)+px(3)*math.sin(i/px(82))) for i in range(0,w+20,16)]
        c.create_polygon(*edge, (w,h), (0,h), fill=col, smooth=True)


def card(parent, px, color=PANEL, radius=22, pad=9, **pack):
    outer = tk.Frame(parent, bg=parent["bg"])
    outer.pack(**pack)
    bg = tk.Canvas(outer, highlightthickness=0, bd=0, bg=parent["bg"])
    bg.place(relwidth=1, relheight=1)

    def paint(e):
        bg.delete("all")
        for y, fill in ((3, "#d9cfad"), (0, "#fffef3")):
            rounded(bg,0,px(y),e.width,e.height-px(3),px(radius),fill)
        rounded(bg,px(2),px(2),e.width-px(4),e.height-px(7),px(radius-2),color)

    bg.bind("<Configure>", paint)
    inner = tk.Frame(outer, bg=color)
    inner.pack(fill="both", expand=True, padx=px(pad), pady=(px(pad), px(pad+3)))
    return inner


def symbol(kind, size, ink=FG):
    """按钮符号与彩色徽章共用一套 48 格画布。"""
    n = size*3
    im = Image.new("RGBA", (n,n))
    d = ImageDraw.Draw(im)

    def p(*coords):
        return tuple(round(t*n/48) for t in coords)

    def pen(v=2.6):
        return max(1, round(v*n/48))

    def line(coords, fill=ink, width=3):
        d.line(p(*coords), fill, pen(width), joint="curve")

    def star(x,y,r,col,edge=None):
        coords = [(x+math.sin(i*math.pi/5)*r*(.55 if i%2 else 1),
                   y-math.cos(i*math.pi/5)*r*(.55 if i%2 else 1)) for i in range(10)]
        d.polygon(p(*(v for pair in coords for v in pair)), col, edge, pen(1.8))

    colors = {"start":"#92d8be","fish":"#ffd174","float":"#ffb48b","compass":"#b3d995",
              "hook":"#99d5e1","meter":"#cfbce3","demo":"#a6d8b8","map":"#ffcf7d",
              "check":"#aed6dc","screen":"#c3bce4","tune":"#ffb899","folder":"#f1cb70",
              "book":"#f5bf73","leaf":"#a8d6a4","logo":"#71c8b4"}
    if kind in colors:
        d.rounded_rectangle(p(1,1,47,47),pen(17),colors[kind])
        d.arc(p(4,4,36,36),177,257,"#fff9d99b",pen(2))
        d.arc(p(12,12,44,44),0,78,"#71532a32",pen(2))
        star(38,10,4,PAPER)
        star(8,35,2.6,PAPER)
    if kind in ("fish","logo"):
        d.polygon(p(17,19,7,16,8,33,18,28), "#f78746",ink,pen())
        d.polygon(p(21,16,24,9,33,15,32,19),"#f78951",ink,pen(2))
        d.ellipse(p(13,14,41,34), PAPER,ink,pen())
        d.arc(p(13,13,27,34),-53,56,"#eda049",pen(3))
        d.ellipse(p(31,20,35,24),ink)
        d.ellipse(p(32,26,37,28),"#ffa381")
        if kind == "logo":
            star(12,12,8,SUN,ink)
            d.arc(p(12,29,39,39),7,165,PAPER,pen(2))
    elif kind in ("start","demo"):
        d.ellipse(p(10,10,38,38),PAPER,ink,pen())
        d.polygon(p(21,16,32,24,21,32),MINT)
    elif kind == "float":
        line((27,6,21,37))
        d.ellipse(p(15,13,34,32),"#ef7853",ink,pen())
        d.pieslice(p(17,16,31,29),10,190,PAPER)
        d.arc(p(8,27,40,40),0,180,ink,pen())
    elif kind in ("compass","map"):
        d.ellipse(p(9,9,39,39),PAPER,ink,pen())
        d.polygon(p(33,14,27,27,15,34,21,21),"#76b9aa",ink,pen(2))
        d.polygon(p(33,14,27,27,21,21),"#ef8c53",ink,pen(1.6))
    elif kind == "hook":
        d.ellipse(p(13,8,22,17),PAPER,ink,pen())
        d.arc(p(16,13,35,38),-15,180,ink,pen(3))
        line((17,16,17,26))
        d.polygon(p(27,18,37,16,34,26),ink)
    elif kind == "meter":
        d.pieslice(p(8,10,40,42),180,360,PAPER,ink,pen())
        line((24,27,31,16), "#ea7951",3.5)
        d.ellipse(p(20,23,28,31),ink)
        line((13,34,35,34))
    elif kind in ("gear","settings"):
        if kind == "gear":
            for a in range(0,180,45):
                dx,dy = 20*math.sin(math.radians(a)),20*math.cos(math.radians(a))
                line((24-dx,24-dy,24+dx,24+dy),ink,8)
            d.ellipse(p(8,8,40,40),ink)
            d.ellipse(p(17,17,31,31), (0,0,0,0))
        else:
            star(24,25,22,ink)
    elif kind == "bag":
        d.rounded_rectangle(p(15,6,33,22),pen(5),outline=ink,width=pen(5))
        d.rounded_rectangle(p(4,15,44,41),pen(6),ink)
        line((4,27,44,27),(0,0,0,0),3)
        d.rectangle(p(20,24,28,31),ink)
    elif kind == "refresh":
        d.arc(p(7,7,41,41),-43,256,ink,pen(6))
        d.polygon(p(23,20,42,19,40,1),ink)
    elif kind in ("check","book"):
        d.rounded_rectangle(p(12,10,36,39),pen(5),PAPER,ink,pen())
        d.rounded_rectangle(p(18,7,30,15),pen(3),SUN,ink,pen(2))
        if kind == "book":
            for y in (21,26,31):
                line((18,y,30,y),ink,2)
        else:
            line((17,25,22,30,31,20),MINT,3.5)
    elif kind == "screen":
        d.rounded_rectangle(p(7,11,41,34),pen(5),PAPER,ink,pen())
        line((24,33,24,39,16,39,32,39))
        star(24,23,9,SUN,ink)
    elif kind == "tune":
        for x, y in ((13,20),(24,30),(35,17)):
            line((x,10,x,38))
            d.ellipse(p(x-5,y-5,x+5,y+5),PAPER,ink,pen(2))
    elif kind == "folder":
        d.polygon(p(8,13,21,13,25,17,39,17,39,35,8,35),"#ffac49",ink,pen())
        d.rounded_rectangle(p(8,19,41,36),pen(4),PAPER,ink,pen())
        star(25,28,7,"#ffab37")
    elif kind == "leaf":
        d.ellipse(p(9,13,24,29),"#fff9bf",ink,pen())
        d.ellipse(p(22,9,39,26),PAPER,ink,pen())
        line((15,20,23,29,23,39,24,27,33,17))
    elif kind == "play":
        d.polygon(p(10,5,43,24,10,43),ink)
    elif kind == "stop":
        d.rounded_rectangle(p(7,7,41,41),pen(7),ink)
    elif kind == "pause":
        for x in (10,28):
            d.rounded_rectangle(p(x,6,x+10,42),pen(4),ink)
    return im.resize((size,size),Image.Resampling.LANCZOS)


def badge(parent, size, kind):
    photo = ImageTk.PhotoImage(symbol(kind,size))
    label = tk.Label(parent, image=photo, bg=parent["bg"], bd=0, padx=0, pady=0)
    label.icon = photo
    return label


class Pill(tk.Canvas):
    """支持键盘、选中和禁用状态的圆角按钮。"""
    def __init__(self, parent, text, action, bg, fg, font, px, icon=None, raised=False):
        self.caption, self.action = text, action
        self.face, self.ink, self.font = bg, fg, font
        self.icon, self.raised = icon, raised
        self.over = self.disabled = False
        self.px = px
        self.measure = tkfont.Font(font=font).measure
        super().__init__(parent, width=self.measure(text)+px(48 if icon else 28),
                         height=abs(font[1])+px(20), bg=parent["bg"], highlightthickness=0,
                         bd=0, cursor="hand2", takefocus=1)
        self.bind("<Configure>", self.paint)
        self.bind("<Enter>", lambda _: self.hover(True))
        self.bind("<Leave>", lambda _: self.hover(False))
        self.bind("<FocusIn>", self.paint)
        self.bind("<FocusOut>", self.paint)
        self.bind("<ButtonRelease-1>", self.invoke)
        self.bind("<Return>", self.invoke)
        self.bind("<space>", self.invoke)

    def hover(self, over):
        self.over = over
        self.paint()

    def invoke(self, event=None):
        if not self.disabled and (event is None or event.keysym in ("space", "Return")
                                  or 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()):
            self.action()

    def configure(self, cnf=None, **kwargs):
        if "state" in kwargs:
            self.disabled = kwargs.pop("state") == "disabled"
            kwargs.update(cursor="arrow" if self.disabled else "hand2", takefocus=not self.disabled)
        self.caption = kwargs.pop("text", self.caption)
        self.icon = kwargs.pop("icon", self.icon)
        self.face = kwargs.pop("bg", self.face)
        self.ink = kwargs.pop("fg", self.ink)
        self.action = kwargs.pop("command", self.action)
        if kwargs or cnf:
            super().configure(cnf, **kwargs)
        self.paint()

    def paint(self, _=None):
        w, h = self.winfo_width(), self.winfo_height()
        if min(w,h) < 5:
            return
        self.delete("all")
        bg, fg = self.face, self.ink
        if self.disabled:
            bg, fg = "#e7e1cc", "#887d68"
        elif self.over or self.focus_get() is self:
            bg, fg = ("#ffbc52", INK) if bg == SUN else ("#ffe8a2", INK)
        if self.raised and not self.disabled:
            rounded(self,0,0,w,h,h/2,"#d79337" if self.face == SUN else "#388c79")
            h -= self.px(4)
        rounded(self,0,0,w,h,h/2,bg)
        if self.raised and not self.disabled:
            for x, y, r in ((.11,.55,5),(.87,.34,6),(.91,.6,3)):
                sparkle(self,x*w,y*h,self.px(r),PAPER)
        gap = 0
        if self.icon:
            size = abs(self.font[1]) + self.px(2)
            gap = size + self.px(5)
            self.glyph = ImageTk.PhotoImage(symbol(self.icon,size,fg))
            self.create_image((w-self.measure(self.caption)-gap+size)/2,h/2,image=self.glyph)
        self.create_text((w+gap)/2,h/2,text=self.caption,fill=fg,font=self.font)


def switch_images(px):
    images = []
    for active in (False,True):
        im = Image.new("RGBA",(132,72))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0,0,131,71),36,"#54b69b" if active else "#c7bfa8")
        x = 69 if active else 9
        d.ellipse((x,9,x+54,63),PAPER)
        if active:
            d.line((17,35,29,46,51,23),PAPER,8,joint="curve")
        else:
            d.line((83,36,110,36),PAPER,7)
        images.append(ImageTk.PhotoImage(im.resize((px(40),px(22)),Image.Resampling.LANCZOS)))
    return images


def draw_coast(canvas, w, h, font):
    """右边的水獭坐在栈桥上垂钓，左侧为开钓说明。"""
    canvas.delete("all")
    if w < 80 or h < 60:
        return
    # 以固定比例绘制插画，在不同宽高比中保留鱼竿和水面。
    s = 2
    im = Image.new("RGB",(2*w,2*h),"#d1eee1")
    d = ImageDraw.Draw(im)
    def pts(*xy):
        return [round(v*s) for v in xy]
    def oval(x,y,rx,ry,c):
        d.ellipse(pts(x-rx,y-ry,x+rx,y+ry),fill=c)
    for i in range(2*h):
        t = min(1, i/(1.31*h))
        d.line((0,i,2*w,i), fill=tuple(round(a+(b-a)*t) for a,b in zip((161,221,215),(255,244,193))))
    oval(w*.83,h*.28,h*.139,h*.139,"#ffe38a")
    oval(w*.83,h*.28,h*.112,h*.112,"#fff8bf")
    for x,y,q in ((.56,.27,.9),(.92,.37,1.25),(.38,.12,.67),(.12,.32,1)):
        for a,b,r in ((-1,0,.6),(0,-.3,1),(.9,0,.75),(1.6,.15,.45)):
            oval(x*w+a*h*q*.046,y*h+b*h*q*.046,r*h*q*.055,r*h*q*.036,"#fffce0")
    for base,phase,col in ((.58,0,"#91cbb4"),(.625,4,"#64b39f")):
        hill = [pts(i*w/90,h*(base+.04*math.sin(i/5+phase)+.015*math.sin(i/2))) for i in range(91)]
        d.polygon(hill+[pts(w,h),pts(0,h)],fill=col)
    d.rectangle(pts(0,.65*h,w,h),"#59bfb8")
    d.rectangle(pts(0,.65*h,w,.665*h),"#eef6cd")
    for i in range(58):
        x,y = w*((i*.618)%1), h*(.68+.31*((i*.137)%1))
        d.rounded_rectangle(pts(x,y,x+w*(.008+.038*((i*.38)%1)),y+2),2,fill="#c5e7c5" if i%3 else "#8cd7c6")
    # 木栈桥、鱼线和红白浮漂。
    q = min(w/820,h/364)
    s = q*2
    x0,y0 = w*.81/q,h*.76/q
    k,brown,fur,bib = "#604735","#965f41","#c18450","#fff0c9"
    def p(*args):
        return pts(*(a+(x0 if j%2==0 else y0) for j,a in enumerate(args)))
    def ellipse(x,y,a,b,c,outline=k,width=3):
        d.ellipse(p(x-a,y-b,x+a,y+b),c,outline,max(1,round(width*s)))
    def line(xy,col,th=3):
        d.line(p(*xy),col,max(1,round(th*s)),joint="curve")
    def poly(xy,col):
        d.polygon(p(*xy),col,k,max(1,round(2.4*s)))
    def star(cx,cy,r,col):
        xy=[(cx+math.sin(i*math.pi/5)*r*(.53 if i%2 else 1),
             cy-math.cos(i*math.pi/5)*r*(.53 if i%2 else 1)) for i in range(10)]
        poly([v for pair in xy for v in pair],col)
    for x in (-62,106):
        d.rounded_rectangle(p(x,0,x+20,62),round(4*s),brown,k,round(3*s))
    for i in range(7):
        x = -92+i*48
        d.rounded_rectangle(p(x,-13,x+50,12),round(5*s),"#dd9f61",k,round(3*s))
        line((x+7,-6,x+40,-6),"#ffda88",3)
    ellipse(57,-39,48,21,brown)
    ellipse(4,-54,57,54,fur)
    ellipse(-7,-45,36,37,bib,None)
    for x in (-31,29):
        ellipse(x,-12,18,12,brown)
    ellipse(0,-78,51,16,"#489e92")
    poly((20,-75,44,-69,56,-38,35,-45,25,-39),"#4aa595")
    for x in (-48,44):
        ellipse(x,-148,20,20,fur)
        ellipse(x,-148,11,11,brown,None)
    ellipse(-4,-119,67,50,fur)
    ellipse(-9,-105,51,31,bib,None)
    for x in (-39,19):
        ellipse(x,-120,5,7,"#443634",None)
        ellipse(x-1,-123,1.7,1.7,"white",None)
        ellipse(x,-104,8,4,"#f6a182",None)
    ellipse(-11,-111,7,4,k,None)
    line((-11,-109,-11,-103,-17,-100,-21,-103),k,2)
    line((-11,-103,-6,-100,-2,-103),k,2)
    # 帽檐和星星。
    ellipse(-1,-164,41,24,"#4d9d91")
    ellipse(-3,-154,57,10,"#70c1a5")
    star(-5,-171,15,SUN)
    line((-15,-45,-93,-126,-135,-149,-167,-151),k,6)
    line((-19,-45,-94,-123,-136,-146,-167,-149),"#f6bb60",2)
    line((-167,-150,-173,-56,-172,27),PAPER,1.7)
    ellipse(-52,-57,16,13,fur)
    ellipse(-17,-48,16,13,fur)
    ellipse(-172,34,29,6,None,"#d0eee1",2)
    line((-172,5,-172,31),k,2)
    ellipse(-172,25,8,10,"#ff7856",k,2)
    line((-178,27,-166,27),PAPER,4)
    star(84,-108,10,SUN)
    star(-95,-178,7,PAPER)
    # 说明卡略带透明度，始终留足中文行宽。
    s = 2
    inset = min(w*.045,h*.10)
    compact = h < 170 or w < 480
    card_w = min(w*.545,max(w*.46,abs(font(14)[1])*19))
    d = ImageDraw.Draw(im,"RGBA")
    d.rounded_rectangle(pts(inset,inset,card_w,h-inset),radius=int(min(46,.18*h)),fill=(255,251,232,238))
    canvas.illustration = ImageTk.PhotoImage(im.resize((w,h),Image.Resampling.LANCZOS))
    canvas.create_image(0,0,image=canvas.illustration,anchor="nw")
    left = inset + min(w*.033,h*.1)
    if compact:
        canvas.create_text(left,h*.5,anchor="w",font=font(13,True),fill=FG,width=card_w-left*1.3,
                           text="拿好鱼竿，面向水面，点击左下角开始")
        return
    canvas.create_text(left,.25*h,anchor="w",text="出发去钓鱼",font=font(22,True),fill=FG)
    for i, text in enumerate(("到岸边拿出鱼竿", "关掉地图，面向水面", "点击左下角的开始按钮")):
        y = h*(.445+.157*i)
        r = min(abs(font(11)[1]),h*.063)
        canvas.create_oval(left,y-r,left+2*r,y+r,fill=SUN,outline="")
        canvas.create_text(left+r,y,text=str(i+1),font=font(12,True),fill=FG)
        canvas.create_text(left+r*2.75,y,anchor="w",text=text,font=font(14,True),fill=FG)
