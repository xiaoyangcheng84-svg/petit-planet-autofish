"""长按期间的落点圈判定和局部鱼影跟踪。距离统一换算到 800 高的游戏画面。"""
from __future__ import annotations

import math

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.vision.dusk import blue_body, brown_water, cool_water, dusk_body

Point = tuple[int, int]


def _patch(frame: Frame, center: Point, rx: int, ry: int) -> np.ndarray:
    scale = frame.height/800
    x, y = center
    # 仅处理目标附近，边界外复制边缘像素，保持坐标不偏移。
    crop = cv2.getRectSubPix(frame.image, (2*round(rx*scale)+1, 2*round(ry*scale)+1), (float(x), float(y)))
    return cv2.resize(crop, (rx*2+1, ry*2+1), interpolation=cv2.INTER_AREA)


def solid_ring(frame: Frame, marker: Point) -> bool:
    """浮漂周围必须有连续包围浮漂的亮椭圆。容忍鱼鳍或水波造成的 1~3px 微小断口，但拒绝虚线圈。"""
    crop = _patch(frame, marker, 90, 65)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    for mask in (
        cv2.inRange(gray, 150, 255),
        cv2.morphologyEx(
            (((gray >= 142) | ((gray >= 122) & (cv2.subtract(gray, cv2.GaussianBlur(gray, (15, 15), 0)) >= 16)))
             .astype(np.uint8) * 255),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        ),
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if 3600 < area < 11000 and cv2.pointPolygonTest(c, (90, 73), False) > 0:
                x, y, w, h = cv2.boundingRect(c)
                if 88 <= w <= 156 and 38 <= h <= 98 and abs(x + w / 2 - 90) < 13 and abs(y + h / 2 - 73) <= 15:
                    return True
    return False


def follow_shadow(frame: Frame, previous: Point, shoal: bool = False) -> Point | None:
    """只更新已确认目标。缩放镜头、虚线圈或浮漂将暗核切开时，合并附近残留的碎片。"""
    r = 104
    crop = _patch(frame, previous, r, r)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sea = (h >= 86) & (h <= 119) & (s > 74) & (v > 27) & (v < 225)
    cool = cool_water(hsv)
    if np.count_nonzero(cool) > cool.size*.35:
        med = int(np.median(v[cool]))
        core = blue_body(hsv) & (v <= med-9)
    elif np.count_nonzero(sea) < sea.size * 0.34:
        # 长按时镜头推近，鱼可能游到浅水与水草交界。用周围的暖色水面测光。
        warm = brown_water(hsv) | ((h >= 135) & (s >= 12) & (s < 76) & (v >= 60) & (v < 156))
        if np.count_nonzero(warm) < warm.size*.21:
            return None
        med = int(np.median(v[warm]))
        core = dusk_body(hsv) & (v <= med-13)
    else:
        med = int(np.median(v[sea]))
        drop = max(5, round(med * 0.078))
        smooth = cv2.blur(np.where(sea, np.minimum(v, med + 10), med).astype(np.uint8), (53, 53))
        core = sea & (v <= med - drop) & (cv2.subtract(smooth, v) >= max(4, drop - 2))
        if med < 162 and np.median(s[sea]) >= 228:
            # 夜间已锁定鱼影进入拖竿近景后，先保留暗核种子，再沿相连的偏蓝低饱和鱼体补全鱼头与鱼尾。
            med_h = int(np.median(h[sea]))
            med_s = int(np.median(s[sea]))
            core |= sea & (h >= 99) & (h <= 113) & (s >= 154) & (s < 243) & (v <= med-5)
            core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3), np.uint8)) > 0
            if np.any(core):
                chr_body = (
                    sea
                    & (h >= med_h + 3)
                    & (h <= min(124, med_h + 15))
                    & (s >= 145)
                    & (s <= max(145, med_s - 12))
                    & (v >= 20)
                    & (v <= med + 2)
                )
                num_c, lbl_c = cv2.connectedComponents(cv2.morphologyEx((core | chr_body).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
                if num_c > 1:
                    hits = np.unique(lbl_c[(lbl_c > 0) & core])
                    grown = np.isin(lbl_c, hits)
                    if np.count_nonzero(grown) <= max(np.count_nonzero(core) * 4, 1800):
                        core = grown
    _, _, stats, centers = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    parts = []
    for j, (_, _, w, ht, area) in enumerate(stats):
        if not j or not (12 <= area <= 4800 and 3 <= w <= 105 and 3 <= ht <= 105):
            continue
        x, y = centers[j] - r
        if math.hypot(x, y) <= 68:
            parts.append((x, y, float(area)))
    if not parts:
        return None
    if not shoal:
        # 抑制邻近的其他鱼或海岸纹理。优先朝靠近上一位置的主暗核移动。
        x, y, _ = max(parts, key=lambda p: p[2] / (1 + (p[0] ** 2 + p[1] ** 2) / 600))
        parts = [p for p in parts if math.hypot(p[0] - x, p[1] - y) <= 36]
    if sum(p[2] for p in parts) < 40 or (shoal and len(parts) < 2):
        return None
    weights = [min(p[2], 140) if shoal else p[2] for p in parts]
    dx, dy = np.average([p[:2] for p in parts], axis=0, weights=weights)
    scale = frame.height / 800
    return round(previous[0] + dx * scale), round(previous[1] + dy * scale)
