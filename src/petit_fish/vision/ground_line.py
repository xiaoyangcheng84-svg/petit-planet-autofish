"""渔场路面白条。以画面高度为单位拟合近处位置和行进方向。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from petit_fish.core.types import OverlayBox, PixelRect


@dataclass(frozen=True)
class GroundLine:
    # lateral 是人物脚下所在行与中心的横向距离，向右为正。
    lateral: float
    slope: float
    top: float
    bottom: float
    width: float
    support: float

    @property
    def heading(self):
        # 两条平行线在屏幕上方收拢，离轴时扣除透视带来的斜率。
        return -math.degrees(math.atan(.76*(self.slope - self.lateral*.42)))

    def overlays(self, frame):
        h, w = frame.height, frame.width
        r = max(3, round(h*.005))
        marks = []
        for y in np.linspace(self.top, self.bottom, 15):
            x = w*.5 + h*(self.lateral+(y-.64)*self.slope)
            rect = PixelRect(round(x)-r, round(h*y)-r, 2*r, 2*r)
            marks.append(OverlayBox(rect.clamp(w, h), "", (40, 210, 255), 2))
        return marks


@dataclass(frozen=True)
class LineBend:
    side: int
    row: float
    tip: float
    stem: float


def _stripe_color(hue, sat, gray, ridge, limit):
    # 蓝调阴影下白线饱和度会超过普通白色上限，须明显亮于两旁的铺装。
    shaded = (hue >= 94) & (hue <= 120) & (sat <= 167) & (ridge >= gray//3)
    return (sat <= limit) | shaded


def _dark_paving(hue, sat, val, ys, xs, thickness):
    """区分阴影里的深蓝铺装和水帘。窄亮条两侧应有暗砖，再往外能看到陆地。"""
    margin = round(thickness*1.15)
    outer = round(thickness*3.6)
    paved = np.ones(len(ys), bool)
    land = np.zeros(len(ys), bool)
    for side in (-1, 1):
        edge = (ys, np.clip(xs+side*margin, 0, hue.shape[1]-1))
        far = (ys, np.clip(xs+side*outer, 0, hue.shape[1]-1))
        paved &= ((hue[edge] >= 92) & (hue[edge] <= 126) & (sat[edge] < 198)
                  & (val[edge] < .62*val[ys, xs]))
        land |= (hue[far] < 82) | (hue[far] > 130) | (sat[far] < 75)
    return paved.mean() >= .60 and (paved & land).mean() >= .30


def _extend_top(gray, sat, top, base, slope, thickness):
    """疑似尽头再沿拟合方向查一段明暗对比，避免阴影分割直线后触发掉头。"""
    if top < .24:
        return top
    h, w = gray.shape
    ys = np.arange(round((top-.13)*h), round(top*h))
    xs = np.rint(w/2+base+(ys-.64*h)*slope).astype(int)
    d = round(thickness)
    if xs.min() < d or xs.max() >= w-d:
        return top
    sides = np.maximum(gray[ys, xs-d], gray[ys, xs+d])
    aligned = (gray[ys, xs] > sides.astype(np.int16)+26) & (sat[ys, xs] < 180)
    if aligned.mean() >= .72 and aligned[-12:].sum() >= 7:
        return float(ys[aligned][0]/h)
    return top


def ground_bend(image, last=None, previous=None):
    """跟踪与脚下竖线相连的横向出口，允许两段之间有一小段错位弧线。"""
    # 透视下远处横线远比脚下竖线细。与直线检测保持同一分辨率。
    h = 480
    w = round(image.shape[1]*h/image.shape[0])
    tile = cv2.resize(image, (w, h))
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    hue, sat, val = cv2.split(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV))
    # 圆形核同时保留横段、竖段及两者之间的弯头。
    bg = cv2.morphologyEx(gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    ridge = cv2.subtract(gray, bg)
    stripe = ((ridge >= np.clip(gray//7, 10, 26))
              & _stripe_color(hue, sat, gray, ridge, 128) & (val >= 65)).astype(np.uint8)
    peak = cv2.dilate(gray, np.ones((31, 31), np.uint8))
    stripe[cv2.subtract(peak, gray) > np.clip(gray//6, 9, 39)] = 0
    stripe[:43] = stripe[332:] = 0
    # 保留经过缩放后仅两像素厚的出口，先连接小断点，再看整段长度。
    stripe = cv2.morphologyEx(stripe, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    stripe = cv2.morphologyEx(stripe, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    arms = cv2.morphologyEx(stripe, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    _, arm_ids, stats, _ = cv2.connectedComponentsWithStats(arms)
    runs = [(k, x, y, width, height)
            for k, (x, y, width, height, area) in enumerate(stats[1:].tolist(), 1)
            if width >= 68 and 2 <= height <= 21+.24*width
            and 1.9 <= area/width <= 25 and y+height/2 < 313]
    if not runs:
        return None
    if not previous:
        _, labels = cv2.connectedComponents(stripe)
        vertical = cv2.morphologyEx(stripe, cv2.MORPH_OPEN, np.ones((19, 1), np.uint8))
    for k, x, y, width, height in sorted(runs, key=lambda r: -r[3]):
        side = -1 if x+width/2 < w/2 else 1
        tip = ((x+width if side < 0 else x)-w/2)/h
        if not -.16 < side*tip < .34:
            continue
        # 斜着看弯道时，远端会随镜头移动。只用靠近转角的一段估计到弯距离。
        arm = arm_ids[y:y+height, x:x+width] == k
        near = arm[:, -48:] if side < 0 else arm[:, :48]
        row = (y+float(np.median(np.nonzero(near)[0]))+.5)/h
        if previous:
            # 靠近时角色会遮住连接点，只续跟同侧、位置连续的横段。
            if (side == previous.side and -.055 <= row-previous.row < .17
                    and abs(tip-previous.tip) < .18):
                return LineBend(side, row, tip, previous.stem)
            continue
        band = labels[y:y+height, x:x+width][arm]
        label = np.bincount(band).argmax()
        ys, xs = np.nonzero((labels == label) & (vertical > 0))
        if not len(ys) or ys.max() < max(row*h+34, .275*h):
            continue
        base = ys >= ys.max()-18
        foot = xs[base]
        stem = (float(np.median(foot))-w/2)/h
        anchor = last.lateral + (float(np.median(ys[base]))/h-.64)*last.slope if last else 0.
        if (abs(stem-anchor) <= (.12 if last else .20)
                and -.07 <= side*(tip-stem) <= .31 and len(foot) >= 42):
            return LineBend(side, row, tip, last.lateral if last else stem)
    return None


def ground_lines(image: np.ndarray) -> list[GroundLine]:
    """左右两侧都必须比中心暗。逐行检查宽度和连续度，排除底砖、花丛和 HUD。"""
    h = 480
    w = round(image.shape[1]*h/image.shape[0])
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    ridge = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, 33), np.uint8))
    peak = cv2.dilate(gray, np.ones((1, 53), np.uint8))
    # 夜间白线本身会变暗，黄昏会被整体染暖，仍须为当地最亮的窄条。
    contrast = np.clip(gray//12, 8, 17)
    bright = ((ridge >= contrast) & (val >= 64) & _stripe_color(hue, sat, gray, ridge, 133)
              & (cv2.subtract(peak, gray) <= np.clip(gray//16, 5, 12))).astype(np.uint8)
    bright[:48] = bright[403:] = 0
    bright[:, :round(.045*w)] = bright[:, round(.955*w):] = 0
    # 任务文字、预览顶栏以及角色的衣物不参与拟合。
    bright[:140, :round(.22*w)] = 0
    bright[202:343, w//2-31:w//2+31] = 0
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((9, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    found = []
    for k, (x, y, width, height, area) in enumerate(stats[1:].tolist(), 1):
        if height < 44 or y > 192 or area < 180 or width > height*.94+30:
            continue
        band = labels[y:y+height, x:x+width] == k
        rows = np.arange(y, y+height)
        left = x+band.argmax(axis=1)
        right = x+width-1-band[:, ::-1].argmax(axis=1)
        widths = right-left+1
        centers = (left+right)//2
        mid = gray[rows, centers].astype(np.int16)
        sides = np.maximum(gray[rows, np.maximum(0, left-3)], gray[rows, np.minimum(w-1, right+3)])
        valid = (widths >= 3) & (widths <= 27) & (mid-sides >= np.clip(mid//15, 7, 13))
        if valid.sum() < max(40, height*.62):
            continue
        thickness = float(np.median(widths[valid]))
        valid &= abs(widths-thickness) < max(3., thickness*.55)
        if valid.sum() < 38:
            continue
        slope, base = np.polyfit(rows[valid]-.64*h, centers[valid]-w/2, 1)
        fit = valid & (np.abs(centers-w/2-base-slope*(rows-.64*h)) < max(2.4, thickness*.24))
        if fit.sum() < max(38, height*.69) or abs(slope) > .88:
            continue
        # 雪地渔场两道深蓝水帘之间的亮蓝白沫也会形成长直线。
        ys, xs = rows[fit], centers[fit]
        lip = (hue[ys, xs] >= 87) & (hue[ys, xs] <= 115) & (sat[ys, xs] > 80)
        wet_edges = (sat[ys, left[fit]-3] > 157) & (sat[ys, right[fit]+3] > 157)
        if (lip & wet_edges).mean() > .35 and not _dark_paving(hue, sat, val, ys, xs, thickness):
            continue
        slope, base = np.polyfit(rows[fit]-.64*h, centers[fit]-w/2, 1)
        top, bottom = rows[fit][[0, -1]]/h
        if bottom < .29 or (bottom < .375 and abs(base) > .09*h):
            continue
        top = _extend_top(gray, sat, top, base, slope, thickness)
        found.append(GroundLine(float(base/h), float(slope), float(top), float(bottom),
                                thickness/h, float(fit.sum()/h)))
    return found


def choose_line(lines, last: GroundLine | None = None) -> GroundLine | None:
    """开局选最近的单线，之后只接受与上次位置、方向和宽度相符的线。"""
    if last is None:
        return min((p for p in lines if abs(p.lateral) <= .40 and p.support >= .15),
                   key=lambda p: abs(p.lateral)+.001*abs(p.heading), default=None)
    nearby = (p for p in lines if abs(p.lateral-last.lateral) <= .17
              and abs(p.heading-last.heading) <= 24 and .48 <= p.width/last.width <= 2.1)
    return min(nearby, key=lambda p: abs(p.lateral-last.lateral)
               +.003*abs(p.heading-last.heading)+.1*abs(p.width/last.width-1), default=None)
