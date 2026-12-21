"""识别脚边的干湿沙带。坐标始终按原画面左右，不随巡航方向翻转。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class SandEdge:
    center: float     # 角色脚下的分界线高度，越小越靠内陆
    left: float       # 左右各提前观察四分之一屏
    right: float
    slope_deg: float


# 只看角色两侧。避开角色与鱼竿、右下操作栏和左上任务提示。
_X = np.r_[36:101:4, 140:205:4]


def sand_ahead(image: np.ndarray, right: bool) -> bool:
    """绿浅滩与红沙交接时，行进侧已上沙，身后侧仍是绿浅滩。"""
    small = cv2.resize(image, (240, 150), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    if not right:
        hsv = hsv[:, ::-1]
    behind = hsv[86:108, 38:100]
    shallow = cv2.inRange(behind, (30, 60, 62), (86, 255, 255))
    if cv2.countNonZero(shallow) < .5*shallow.size:
        return False
    ahead = hsv[86:108, 140:202]
    sand = (cv2.inRange(ahead, (0, 61, 66), (19, 255, 255))
            | cv2.inRange(ahead, (173, 61, 66), (179, 255, 255))
            | cv2.inRange(ahead, (132, 34, 32), (170, 109, 101)))
    return bool(np.mean(np.mean(sand > 0, axis=0) > .50) >= .30)


def detect_sand_edge(image: np.ndarray) -> SandEdge | None:
    """要求近处有连续干沙，远侧是同色系湿沙。白色浪尖不能充当湿沙。"""
    small = cv2.resize(image, (240, 150), interpolation=cv2.INTER_LINEAR)
    strips = cv2.blur(small, (7, 3))[:, _X]
    h, s, v = cv2.split(cv2.cvtColor(strips, cv2.COLOR_BGR2HSV).astype(np.int16))
    # 白天为橙红，黄昏和夜间逐渐变为紫色。比较局部色差以适应明暗变化。
    day = ((h < 22) | (h >= 174)) & (s >= 62) & (v > 58)
    night = (h >= 130) & (h < 174) & (s >= 30) & (s < 148) & (v >= 28) & (v <= 148)
    sand = day | night
    wet, dry, base = slice(55, 126), slice(63, 134), slice(69, 140)
    hue = np.abs(h[dry] - h[wet])
    hue = np.minimum(hue, 180-hue)
    rise = v[dry] - v[wet]
    fade = s[wet] - s[dry]
    stable = (sand[wet] & sand[dry] & sand[base] & (hue <= 24)
              & (np.abs(v[base]-v[dry]) <= 17) & (np.abs(s[base]-s[dry]) <= 32))
    # 深色湿沙到干沙有亮度跃升。日间红沙常常只有饱和度降低。
    contrast = (rise >= 8) | ((fade >= 14) & (rise >= -3))
    score = np.where(stable & contrast, rise + .55*np.maximum(0, fade) + .2*hue, 0.)
    # 日照下湿沙下沿有一条较红的细带。取饱和度峰值，避免选到更靠海的浪尖。
    crest = s[59:130]
    orange = (day[59:130] & day[base] & (crest >= 126) & (crest - s[base] >= 9)
              & (crest >= s[wet]-2) & (np.abs(v[base]-v[59:130]) <= 18))
    score = np.where(orange, 28 + .35*(crest-s[base]) + .4*(crest-s[wet]), score)
    # 宽窗口只用来确认两侧材质。优先选局部变化最大的一行，消除平坦色块的上沿偏差。
    sharp = np.maximum(0, v[60:131]-v[58:129]) + .55*np.maximum(0, s[58:129]-s[60:131])
    score += (score > 0)*np.minimum(sharp, 18)
    valid = score.max(axis=0) > 0
    xs = _X[valid]
    if (xs < 120).sum() < 5 or (xs > 120).sum() < 5:
        return None
    ys = score[:, valid].argmax(axis=0) + 59
    # 两侧跨人取中位斜率，剔除倒影、脚印和孤立暗块，再拟合局部切线。
    dx = xs[:, None]-xs
    across = dx >= 48
    slope = np.median((ys[:, None]-ys)[across]/dx[across])
    height = ys - slope*(xs-120)
    keep = np.abs(height-np.median(height)) <= 5
    if (keep.sum() < max(13, .57*len(xs)) or (xs[keep] < 120).sum() < 5
            or (xs[keep] > 120).sum() < 5):
        return None
    x = xs[keep] - 120
    y = ys[keep]
    xc = x - x.mean()
    slope = float(xc @ y / (xc @ xc))
    center = float(y.mean() - slope*x.mean()) / 150
    angle = math.degrees(math.atan(slope*240/150*image.shape[0]/image.shape[1]))
    if abs(angle) > 34:
        return None
    return SandEdge(center, center-.4*slope, center+.4*slope, angle)
