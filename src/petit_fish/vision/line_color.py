"""侧视拉线。原图窄线检测、分段颜色投票和单次拉线内的轨迹跟踪。"""
from dataclasses import dataclass

import cv2
import numpy as np

from petit_fish.core.types import Frame, OverlayBox, PixelRect, TensionSample, TensionZone


@dataclass
class LineReading:
    color: str
    sample: TensionSample
    overlays: list[OverlayBox]


def _unknown() -> LineReading:
    return LineReading("unknown", TensionSample(.5, .5, .5, 0., TensionZone.WARNING, 0), [])


@dataclass
class _Track:
    center: float   # 画面中心处的高度 / 屏高
    rise: float     # 整个检测区域内的高度变化 / 屏高
    time: float


# 沿水平方向等距采集 480 列。竖直方向保留原始像素，避免红线与蓝绿色海水混色。
_COLS = 480
_X = np.arange(_COLS)


def _find_axis(peaks: np.ndarray, height: int, radius: int, previous: _Track | None):
    """为每条候选直线计算跨段覆盖、线条对比和上一帧的几何连续性。"""
    # 保留两侧均有反差的细线，粗色块和海天交界不能同时通过上下两侧的检验。
    ridges = cv2.inRange(peaks, 37, 255)
    if cv2.countNonZero(ridges) < 125:
        return None
    lines = cv2.HoughLinesP(ridges, 1, np.pi/360, 33, minLineLength=80, maxLineGap=14)
    if lines is None:
        return None
    offsets = np.arange(-radius, radius+1)[:, None]
    best, best_score = None, 0.
    seen = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4)[:32]:
        if x2-x1 < 78:
            continue
        slope = (int(y2)-int(y1)) / int(x2-x1)
        rise = slope*_COLS/height
        if abs(rise) > .87:
            continue
        center = (y1 + slope*(_COLS/2-x1))/height
        if any(abs(center-a) + .25*abs(rise-b) < .005 for a,b in seen):
            continue
        seen.append((center, rise))
        projected = np.rint(y1 + slope*(_X-x1)).astype(np.int32)
        rows = np.clip(projected + offsets, 0, peaks.shape[0]-1)
        y = rows[peaks[rows, _X].argmax(axis=0), _X]
        strength = peaks[y, _X]
        good = (strength >= 37) & (np.abs(y-projected) <= radius)
        # 12 段中至少 4 段有线，并且穿过中区。允许人物、光点或水花挡住一截。
        segments = good.reshape(12, -1).sum(axis=1) >= 21
        count = int(good.sum())
        continuity = 0.
        if previous is not None:
            distance = abs(center-previous.center) + .25*abs(rise-previous.rise)
            continuity = max(0., 1.-distance/.12)
        # 鱼靠近人物时线段缩短并偏向一侧，只在已有轨迹附近放宽覆盖要求。
        if continuity > .4:
            if count < 94 or segments.sum() < 3 or not segments[2:10].any():
                continue
        elif count < 130 or segments.sum() < 4 or not segments[4:8].any():
            continue
        score = count + 13*segments.sum() + .55*np.median(strength[good]) + 235*continuity
        if score > best_score:
            best_score = score
            best = (_X[good], y[good], center, rise)
    return best


def _vote_line(pixels: np.ndarray, background: np.ndarray, x: np.ndarray) -> str:
    """按空间分段取中位色。一次强反光或竿尖的局部红色不能决定整根线。"""
    blocks = x // 40
    votes = []
    for block in np.unique(blocks):
        selected = blocks == block
        if selected.sum() < 16:
            continue
        b, g, r = np.median(pixels[selected], axis=0)
        db, dg, dr = np.median(pixels[selected]-background[selected], axis=0)
        if r < 100 or dr < 26:
            continue
        white = b >= 190 and g >= 210 and r <= g+12 and g-b < 12
        yellow = g >= 170 and g-b >= 12 and r <= g+14
        pink = r > g+23 and g < 231
        # 压缩后的细红线可能偏蓝，检查相对原背景增加的红色分量。
        red = pink or (r >= g-34 and dg < .465*dr and g < 209 and db < .34*dr)
        if red and not (white or yellow):
            votes.append("red")
        elif yellow or (not white and db < .55*dg):
            votes.append("yellow")
        else:
            votes.append("white")
    if len(votes) < 3:
        return "unknown"
    danger = votes.count("red")
    # 抬竿瞬间竿身和细线可能共线。若票数打平且线心整体仍亮白，忽略边缘竿身。
    if danger * 2 == len(votes):
        b, g, r = np.median(pixels, axis=0)
        if b >= 212 and g >= 218 and r <= g+10:
            return "white"
    if danger * 2 >= len(votes):
        return "red"
    if danger * 3 >= len(votes):
        return "unknown"
    return "yellow" if votes.count("yellow") > votes.count("white") else "white"


def _short_line(frame: Frame) -> tuple[str, PixelRect, int] | None:
    """卷轮已确认时补查靠近角色的短斜线。用线心相对水面的增色抵消画面偏蓝。"""
    h, w = frame.height, frame.width
    span = min(w, round(1.78*h))
    left = (w-span)//2
    width = round(span*324/h)
    im = cv2.resize(frame.image[:, left:left+span], (width, 324), interpolation=cv2.INTER_AREA)
    # 排除任务栏和两侧按钮。保留两种站位的竿尖以及靠近玩家的鱼。
    top, margin, gap = 52, round(.18*width), 3
    band = im[top:237, margin:width-margin].astype(np.int16)
    core, up, down = band[gap:-gap], band[:-2*gap], band[2*gap:]
    contrast = core[:,:,2] - np.maximum(up[:,:,2], down[:,:,2])
    ridges = ((contrast >= 15) & (core[:,:,2] >= 67)).astype(np.uint8)
    lines = cv2.HoughLinesP(ridges, 1, np.pi/360, 16, minLineLength=34, maxLineGap=10)
    if lines is None:
        return None
    best = None
    score = 0.
    for x, y, u, v in lines.reshape(-1,4)[:24]:
        length = float(np.hypot(u-x, v-y))
        if (u-x < 34 or abs(v-y) > 1.6*(u-x) or length < 46
                or max(y,v)+top+gap < 130 or length < score):
            continue
        cols = np.arange(x, u+1)
        axis = np.rint(y+(cols-x)*(v-y)/(u-x)).astype(int)
        rows = (axis+np.arange(-1,2)[:,None]).clip(0, len(contrast)-1)
        rows = rows[contrast[rows,cols].argmax(axis=0), np.arange(len(cols))]
        ok = ridges[rows,cols] > 0
        # 需有覆盖整段的细线。零散的水草、浪尖和人物衣服不能凑出一根线。
        if ok.mean() < .55 or min(part.mean() for part in np.array_split(ok, 4)) < .28:
            continue
        rows, cols = rows[ok], cols[ok]
        pixel = core[rows,cols]
        delta = pixel - (up[rows,cols]+down[rows,cols])*.5
        db, dg, dr = np.median(delta, axis=0)
        b, g, r = np.median(pixel, axis=0)
        if dr < 32:
            continue
        if (r > g+23 or (dg < .43*dr and db < .53*dr and g < 207)):
            color = "red"
        elif g >= 168 and dg >= .53*dr and r <= g+14:
            color = "yellow" if g-b >= 12 else "white"
        else:
            continue
        strength = length*ok.mean()
        if strength > score:
            score = strength
            rect = PixelRect(left+round((x+margin)*span/width), round((min(y,v)+top+gap)*h/324),
                             round((u-x+1)*span/width), max(3, round((abs(v-y)+1)*h/324)))
            best = color, rect, len(cols)
    return best


class LineTracker:
    """每次提竿新建。红线立即响应，离开红线需连续确认，禁止跨鱼沿用状态。"""

    def __init__(self) -> None:
        self.track: _Track | None = None
        self._danger = False
        self._clear_since: float | None = None

    def read(self, frame: Frame, *, reel_confirmed: bool = False) -> LineReading:
        now = frame.timestamp
        if self.track is not None and not 0 <= now-self.track.time <= .38:
            self.track = None
        h, w = frame.height, frame.width
        top = round(h*.14)
        gap = max(4, round(h*.008))
        if h < 80 or w < 120:
            return _unknown()
        # 超宽屏按高度限制采样跨度，避免同一根线被压缩到不足四段。
        span = min(.56*w, h*.995)
        xs = np.rint(w*.5 + span*(_X/_COLS-.5)).astype(np.int32)
        # 垂直方向不做缩放，直接在原始像素上比较线心和上下水面。
        band = np.ascontiguousarray(frame.image[top:round(.76*h), :, 2][:, xs])
        peaks = cv2.subtract(band[gap:-gap], cv2.max(band[:-2*gap], band[2*gap:]))
        # 海面亮波纹的红通道峰值仍低；先过滤，避免长浪纹压过靠岸的短线。
        peaks[band[gap:-gap] < 100] = 0
        match = _find_axis(peaks, h, max(3, round(.005*h)), self.track)
        if match is None:
            # 分辨率较低、抗锯齿或小窗时，细线的峰值较弱。用更严格的覆盖率复查。
            weak = cv2.add(peaks, 12)
            retry = _find_axis(weak, h, max(3, round(.005*h)), self.track)
            if retry is not None and len(retry[0]) >= 175:
                match = retry
        color = "unknown"
        if match is not None:
            x, y, center, rise = match
            xx, yy = xs[x], y + gap + top
            pixels = frame.image[yy, xx].astype(np.float32)
            bg = (frame.image[yy-gap, xx].astype(np.float32) + frame.image[yy+gap, xx])*.5
            color = _vote_line(pixels, bg, x)
        if color == "unknown":
            fallback = _short_line(frame) if reel_confirmed else None
            if fallback is None:
                self._clear_since = None
                return _unknown()
            color, box, count = fallback
        else:
            self.track = _Track(center, rise, now)
            box = PixelRect(int(xx.min()), int(yy.min()), int(np.ptp(xx))+1, max(3, int(np.ptp(yy))+1))
            count = int(x.size)
        if color == "red":
            self._danger = True
            self._clear_since = None
        elif self._danger:
            # 颜色确认与几何轨迹分开。慢帧机器也能用连续两次白/黄解除红线。
            if self._clear_since is None or not 0 <= now-self._clear_since <= 1.:
                self._clear_since = now
                color = "red"
            elif now-self._clear_since < .014:
                color = "red"
            else:
                self._danger = False
                self._clear_since = None
        zone, value = {"red": (TensionZone.DANGER, 1.), "yellow": (TensionZone.WARNING, .39),
                       "white": (TensionZone.SAFE, 0.)}[color]
        sample = TensionSample(value, value, value, 0., zone, count if color == "red" else 0, box)
        return LineReading(color, sample, [OverlayBox(box, f"LINE {color}", (30, 155, 255))])


def read_line(frame: Frame) -> LineReading:
    """单帧诊断接口。实机由同一个 LineTracker 连续读取。"""
    return LineTracker().read(frame)
