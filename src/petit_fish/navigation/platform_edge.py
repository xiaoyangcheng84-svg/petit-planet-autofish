"""中央平台的铺装和两段近岸。坐标按持竿时的脚下位置归一化。"""
from __future__ import annotations

import math

import cv2
import numpy as np


def post_side(hsv):
    """夜间隔堤的绿顶、灰色柱身及两侧水道。柱子在人物正后方时先继续横移。"""
    shaft = cv2.inRange(hsv[50:125], (84, 5, 40), (145, 97, 178))
    shaft = cv2.morphologyEx(shaft, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    green = cv2.inRange(hsv, (43, 90, 43), (78, 240, 190))
    wet = cv2.inRange(hsv, (80, 146, 24), (104, 255, 148))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(shaft)[2][1:].tolist():
        y += 50
        offset = x+w/2-160
        if not (15 <= w <= 48 and 14 <= h <= 56 and area > .56*w*h and 29 <= abs(offset) <= 104):
            continue
        if np.mean(green[y-22:y, x:x+w] > 0) < .38:
            continue
        flanks = ((x-59, x-13), (x+w+13, x+w+59))
        if min(np.mean(wet[58:97, max(0,l):min(320,r)] > 0) for l,r in flanks) >= .20:
            return 1 if offset > 0 else -1
    return 0


def paving(image, *, spanning=False):
    """从脚下的窄亮条估计回正角度。两边都要有暗砖，排除水帘和花丛。"""
    tile = cv2.resize(image, (480, 300))
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    stripe = cv2.inRange(hsv, (96, 38, 148), (118, 158, 255))
    stripe[:75] = stripe[267:] = 0
    stripe[120:194, 212:268] = 0
    if cv2.countNonZero(stripe) < 100:
        return None
    lines = cv2.HoughLinesP(stripe, 1, np.pi/360, 28, minLineLength=67, maxLineGap=13)
    if lines is None:
        return None
    paving = cv2.inRange(hsv, (99, 128, 38), (122, 220, 162))
    segments = lines.reshape(-1, 4).astype(float)
    lengths = np.hypot(segments[:, 2]-segments[:, 0], segments[:, 3]-segments[:, 1])
    t = np.linspace(0, 1, 25)
    for i in np.argsort(-lengths)[:24]:
        x, y, u, v = segments[i]
        dx, dy = u-x, v-y
        if abs((240-x)*dy-(194-y)*dx) > 60*lengths[i]:
            continue
        margins = np.array([[-6.], [6.]])/lengths[i]
        xs = np.rint(x+t*dx-margins*dy).clip(0, 479).astype(int)
        ys = np.rint(y+t*dy+margins*dx).clip(0, 299).astype(int)
        if np.min((paving[ys, xs] > 0).mean(axis=1)) >= .5:
            angle = math.degrees(math.atan2(dy, .75*dx))
            row = (y+(240-x)*dy/dx)/300 if abs(angle) < 50 else None
            if spanning:
                # 只用人物两侧同一条直线测距，防止在小角上把相邻两条岸轮流当成来路。
                if row is None or not .42 <= row <= .82:
                    continue
                cols = np.r_[60:205:3, 275:420:3]
                rows = np.rint(y+(cols-x)*dy/dx).astype(int)
                band = stripe[(rows[:, None]+np.arange(-4, 5)).clip(0, 299), cols[:, None]]
                if np.min(band.any(axis=1).reshape(2, -1).mean(axis=1)) < .53:
                    continue
            return angle, row
    return None


def corner_heading(wet, grass):
    """斜对拐角时，两段岸都在画面前方。用入弯岸估计已转过的角度。"""
    if min(np.mean(wet[48:99, x:x+65] > 0) for x in (53, 192)) < .48:
        return None
    # 直岸和远端横堤在右后方没有连续水面。
    if np.mean(wet[132:159, 234:289] > 0) < .34:
        return None
    seam = (cv2.blur(wet, (5, 9))[46:174] > 160) & (cv2.blur(grass, (5, 9))[56:184] > 135)
    rows = 178-np.argmax(seam[::-1], axis=0)
    xs = np.flatnonzero(seam.any(axis=0))
    left = xs[(xs >= 24) & (xs < 132)]
    right = xs[(xs >= 179) & (xs < 276)]
    if len(left) < 53 or len(right) < 19:
        return None
    slope, base = np.polyfit(left-160, rows[left], 1)
    if not (-.85 < slope < -.085 and 88 < base < 136):
        return None
    if np.mean(abs(rows[left]-base-slope*(left-160)) < 4) < .78:
        return None
    # 下一岸向右下延伸，必须和来路构成同一个角，排除斜直岸与孤立草块。
    start, end = np.median(rows[right[:9]]), np.median(rows[right[-9:]])
    if not (base-6 <= start <= base+27 and end-start >= 9 and end >= base+20):
        return None
    return math.degrees(math.atan(-slope/.75))
