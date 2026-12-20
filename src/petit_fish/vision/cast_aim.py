"""长按期间的落点圈判定和局部鱼影跟踪。距离统一换算到 800 高的游戏画面。"""
from __future__ import annotations

import math

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.vision.dusk import blue_body, brown_water, cool_water, daylight_body, dusk_body, orange_water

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
    for mask_idx, mask in enumerate((
        cv2.inRange(gray, 150, 255),
        cv2.morphologyEx(
            (((gray >= 142) | ((gray >= 122) & (cv2.subtract(gray, cv2.GaussianBlur(gray, (15, 15), 0)) >= 16)))
             .astype(np.uint8) * 255),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        ),
    )):
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for idx, c in enumerate(contours):
            area = cv2.contourArea(c)
            if not (3600 < area < 11000):
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not (88 <= w <= 156 and 38 <= h <= 98 and abs(x + w / 2 - 90) < 13 and abs(y + h / 2 - 73) <= 15):
                continue
            if cv2.pointPolygonTest(c, (90, 73), False) > 0:
                return True
            # 高亮发光稀有鱼横跨实线圈上沿并与中心浮漂相连时，实线圈内孔会被局部凹陷，
            # 但外围白圈仍严格闭合（存在父轮廓 hier[3]>=0），用内孔凸包校验中心即可放行且绝不误判虚线圈。
            if mask_idx == 0 and hier[0][idx][3] >= 0 and cv2.pointPolygonTest(cv2.convexHull(c), (90, 73), False) > 0:
                return True
    return False


def follow_shadow(frame: Frame, previous: Point, shoal: bool = False, luminous: bool = False) -> Point | None:
    """只更新已确认目标。缩放镜头、虚线圈或浮漂将暗核切开时，合并附近残留的碎片；同时支持高亮发光鱼影追踪。"""
    r = 104
    crop = _patch(frame, previous, r, r)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    if luminous:
        glow = ((h >= 20) & (h <= 66) & (s >= 24) & (s <= 165) & (v >= 218)).astype(np.uint8)
        glow = cv2.morphologyEx(glow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, glabels, gstats, gcenters = cv2.connectedComponentsWithStats(glow)
        gparts = []
        for j, (_, _, w, ht, area) in enumerate(gstats):
            if not j or not (14 <= area <= 4200 and 3 <= w <= 95 and 3 <= ht <= 95):
                continue
            comp_s = s[glabels == j]
            if comp_s.size == 0 or float(np.percentile(comp_s, 85)) < 42.0:
                continue
            gx, gy = gcenters[j] - r
            if math.hypot(gx, gy) <= 68:
                gparts.append((gx, gy, float(area)))
        if gparts:
            gx, gy, _ = max(gparts, key=lambda p: p[2] / (1 + (p[0] ** 2 + p[1] ** 2) / 600))
            gparts = [p for p in gparts if math.hypot(p[0] - gx, p[1] - gy) <= 36]
            if sum(p[2] for p in gparts) >= 24:
                dx, dy = np.average([p[:2] for p in gparts], axis=0, weights=[p[2] for p in gparts])
                scale = frame.height / 800
                return round(previous[0] + dx * scale), round(previous[1] + dy * scale)
    sea = (h >= 86) & (h <= 119) & (s > 74) & (v > 27) & (v < 225)
    cool = cool_water(hsv)
    # 先在目标周围重新测光。水色从蓝转青时，不能只用偏蓝的少量鱼身像素估计背景。
    teal = (h >= 68) & (h <= 96) & (s >= 80) & (v >= 95) & (v < 225)
    if np.mean(teal) >= .29:
        med_h, med_s, med = (int(np.median(channel[teal])) for channel in (h, s, v))
        body = daylight_body(h, s, med_h, med_s)
        smooth = cv2.blur(np.where(teal, np.minimum(v, med + 10), med).astype(np.uint8), (53, 53))
        drop = max(8, round(med * .078))
        core = body & (v > 25) & (v <= med-drop) & (cv2.subtract(smooth, v) >= drop-2)
        if np.mean(cool) > .35:
            core |= blue_body(hsv) & (v <= med-9)
    elif np.mean(cool) > .35:
        med = int(np.median(v[cool]))
        core = blue_body(hsv) & (v <= med-9)
    elif np.count_nonzero(sea) < sea.size * 0.34:
        # 长按时镜头推近，鱼可能游到浅水与水草交界。用周围的暖色水面测光。
        warm = brown_water(hsv) | orange_water(hsv) | ((h >= 135) & (s >= 12) & (s < 76) & (v >= 60) & (v < 156))
        rose = (h <= 22) & (s >= 28) & (s <= 116) & (v > 150) & (v <= 224)
        if np.mean(rose) >= .45:
            warm |= rose
        if np.count_nonzero(warm) < warm.size*.21:
            return None
        med = int(np.median(v[warm]))
        core = dusk_body(hsv) & (v <= med-13)
        if med > 150:
            core |= (h <= 25) & (s >= 28) & (s <= 125) & (v <= .50*med)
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
    for j, (left, top, w, ht, area) in enumerate(stats):
        # 镜头推近后大鱼可略宽于跟踪窗的一半。只接受四周轮廓完整的目标。
        limit = 125 if (left > 3 and top > 3 and left+w < 2*r-3 and top+ht < 2*r-3) else 105
        if not j or not (12 <= area <= 4800 and 3 <= w <= limit and 3 <= ht <= limit):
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
