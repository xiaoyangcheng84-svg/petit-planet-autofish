"""长按期间的落点圈判定和局部鱼影跟踪。距离统一换算到 800 高的游戏画面。"""
from __future__ import annotations

import math

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.vision.day_sea import day_tracking_core, daylight_water
from petit_fish.vision.snow import snow_edge_core, snow_sea_core
from petit_fish.vision.dusk import bank_bodies, blue_body, brown_water, cool_water, dusk_body, sunset_bodies
from petit_fish.vision.pond import PondView, pond_body, pond_green, pond_surface, shaded_pool, shaded_water_gap

Point = tuple[int, int]


def _patch(frame: Frame, center: Point, rx: int, ry: int) -> np.ndarray:
    scale = frame.height/800
    x, y = center
    # 仅处理目标附近，边界外复制边缘像素，保持坐标不偏移。
    crop = cv2.getRectSubPix(frame.image, (2*round(rx*scale)+1, 2*round(ry*scale)+1), (float(x), float(y)))
    return cv2.resize(crop, (rx*2+1, ry*2+1), interpolation=cv2.INTER_AREA)


def sea_cast_clear(frame: Frame, point: Point) -> bool:
    """日间沿海在抛竿前确认落点仍有水面，排除紧贴沙地的边界和侧向岸角。"""
    patch = cv2.cvtColor(_patch(frame, point, 56, 52), cv2.COLOR_BGR2HSV)
    warm = brown_water(patch)
    if warm.mean() > .24:
        return warm[-18:].mean() >= .20 and min(warm[:, :18].mean(), warm[:, -18:].mean()) >= .25
    sea = daylight_water(patch) > 0
    if sea.mean() < .20 or np.median(patch[:, :, 1][sea]) >= 228:
        # 暮色和夜海沿用相应的全图识别和局部追踪。
        return True
    return (sea[-20:].mean() >= .12 and min(sea[:, :20].mean(), sea[:, -20:].mean()) >= .25)


def ring_geometry(frame: Frame, marker: Point, *, high_bank=False):
    """浮漂周围必须有连续包围浮漂的亮椭圆。容忍鱼鳍或水波造成的 1~3px 微小断口，但拒绝虚线圈。

    长按抛竿镜头拉近后落点圈会同步放大（实测 1.4~1.6 倍，整圈约 250×175），
    所以不再写死像素上限：用更大的检索窗，并要求椭圆包含浮漂中心、中心偏移随尺寸缩放。
    """
    rx_patch, ry_patch = 160, 115
    crop = _patch(frame, marker, rx_patch, ry_patch)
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
            if not ((2300 if high_bank else 3600) < area < 30000):
                continue
            if cv2.pointPolygonTest(c, (rx_patch, ry_patch), False) <= 0:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not ((72 if high_bank else 88) <= w <= 250 and (32 if high_bank else 38) <= h <= 175):
                continue
            if abs(x + w / 2 - rx_patch) > max(13., .12*w):
                continue
            if abs(y + h / 2 - ry_patch) > max(24. if high_bank else 15., .42*h):
                continue
            return x+w/2-rx_patch, y+h/2-ry_patch, w/2, h/2
    return None


def solid_ring(frame: Frame, marker: Point) -> bool:
    return ring_geometry(frame, marker) is not None


def farm_water_at(frame: Frame, point: Point, *, marker=False, landed=False) -> bool:
    """只允许落点在池水内。白色浮漂会遮住中心，在其外侧采样。"""
    x, y = point
    if not (.08*frame.width < x < .92*frame.width and .08*frame.height < y < .69*frame.height):
        return False
    if y > frame.height*.46 and abs(x/frame.width-.5) < .065:
        return False
    patch = _patch(frame, point, 42, 32)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    wet = pond_surface(hsv, pond_green(hsv)) > 0
    if marker:
        # 浮漂图标和圈线以外须有水。排除雪地、植被、红色禁投标记和角色衣服。
        red = ((hsv[:,:,0] < 10) | (hsv[:,:,0] > 170)) & (hsv[:,:,1] > 118) & (hsv[:,:,2] > 155)
        if landed:
            # 落水后的暖橙色漂芯不是蓄力时的禁投标记。只对已定位的漂芯放行。
            red[18:47, 28:57] = False
        if red.sum() > 15:
            return False
        wet = wet[:, np.r_[3:25, 60:82]]
        return wet.mean() > .52 and min(wet[:, :22].mean(), wet[:, 22:].mean()) > .27
    return wet.mean() > .62 and wet[21:44, 28:57].mean() > .78


def near_farm_body(frame: Frame, target: Point) -> Point | None:
    """只复核近岸已锁定的深蓝单鱼。用鱼身外圈测水色，避免连入旁边的暗水纹。"""
    r = 88
    hsv = cv2.cvtColor(_patch(frame, target, r, r), cv2.COLOR_BGR2HSV)
    body = cv2.inRange(hsv, (100, 195, 32), (111, 255, 114))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(body)
    wet = cv2.inRange(hsv, (78, 120, 24), (108, 255, 150)) > 0
    match = None
    for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not (140 <= area <= 4800 and 8 <= min(w, h) and max(w, h) <= 108
                and .22*w*h <= area <= .84*w*h and min(x, y, 2*r-x-w, 2*r-y-h) >= 10):
            continue
        dx, dy = centers[i] - r
        if math.hypot(dx, dy) > .048*800:
            continue
        point = (round(target[0]+dx*frame.height/800), round(target[1]+dy*frame.height/800))
        if not (.065 <= abs(point[0]/frame.width-.5) <= .155 and .40 <= point[1]/frame.height <= .56):
            continue
        region = labels == i
        rim = (cv2.dilate(region.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & ~region
        if wet[rim].mean() < .70:
            continue
        pixels = hsv[region]
        dh, ds, dv = np.median(pixels, axis=0) - np.median(hsv[rim & wet], axis=0)
        if dh < 4 or ds < 16 or dv > -9 or pixels[:, 2].std() > 13:
            continue
        # 柱影通常边缘模糊。要求鱼身边缘的色相与饱和度同时突变。
        hs = hsv[:, :, :2]
        hue, sat = cv2.split(cv2.subtract(hs, cv2.erode(hs, np.ones((5, 5), np.uint8))))
        if ((hue >= 4) & (sat >= 10))[region].mean() < .06:
            continue
        if match is not None:
            return None  # 两条鱼重叠在追踪范围内，无法确认原目标。
        match = point
    return match


def _farm_track(hsv, r, shoal, *, strong=False):
    """只认当前帧水里独立的蓝色鱼身。跟随镜头变色，排除亮圈、岸壁和人物。"""
    water = pond_surface(hsv, pond_green(hsv)) > 0
    if water.mean() < .28:
        return None
    # 仅采水色，避免雪地和图标污染局部测光。降采样计算中位数。
    samples = hsv[::3, ::3][water[::3, ::3]]
    if len(samples) < 80:
        return None
    light = np.median(samples, axis=0)
    blue = water & pond_body(hsv, light)
    if strong:
        blue &= hsv[:, :, 1] >= max(112, light[1]+32)
    mask = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    if not shoal and shaded_pool(*light):
        # 仅剔除闭运算跨过的池水，避免相邻两条鱼合成一个超宽轮廓。
        mask[~blue & (shaded_water_gap(hsv) > 0)] = 0
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    parts = []
    for k,(x,y,w,height,area) in enumerate(stats[1:].tolist(),1):
        if not (32 <= area <= 6600 and min(w,height) >= 4 and max(w,height) < 134
                and area >= .17*w*height and max(w,height) <= 6*min(w,height)):
            continue
        dx,dy = centers[k]-r
        if math.hypot(dx,dy) > 72 or min(x, y, hsv.shape[1]-x-w, len(hsv)-y-height) < 2:
            continue
        roi = np.s_[max(y-10,0):y+height+10, max(x-10,0):x+w+10]
        region = labels[roi] == k
        surround = water[roi] & ~region
        if surround.sum() < .58*(region.size-area):
            continue
        body = hsv[roi][region]
        rh, rs, rv = np.median(hsv[roi][surround], axis=0)
        hue, sat, val = np.median(body, axis=0)
        min_drop = 5 if rh >= 95 and rs >= 228 else 8
        # 柱子阴影内的夜鱼可能与水面等亮、饱和度相近，靠局部色相分离。
        shaded = rs >= 215 and sat >= 220 and hue-rh >= 5 and abs(val-rv) < 6
        # 雪夜深蓝池塘出现 1 格色相量化抖动。必须仍有独立深色实心鱼身、
        # 高饱和度突变、低纹理和连续水圈，只跟随已锁定单鱼，不扩展搜鱼范围。
        blue_night = (not shoal and 96 <= rh <= 103 and 151 <= rs <= 204
                      and (65 <= rv <= 119 or (119 < rv <= 135 and val <= .86*rv and sat-rs >= 27))
                      and 103 <= hue <= 108 and hue-rh >= 3 and sat-rs >= 23 and val <= rv-10
                      and 105 <= area <= 3800 and .27*w*height < area < .79*w*height
                      and body[:, 2].std() < 9 and surround.sum() >= .85*(region.size-area)
                      and math.hypot(dx,dy) <= 42)
        if (hue-rh < 3.5 and not blue_night) or (not shaded and sat-rs < 7 and val-rv > -min_drop) or body[:,2].std() > 22:
            continue
        parts.append((dx,dy,area))
    if not parts:
        if not strong and light[0] <= 80 and light[1] < 100:
            # 浅水里鱼身贴到岸影时只复核一次最饱和的鱼身，避免连到整面岸壁。
            return _farm_track(hsv, r, shoal, strong=True)
        return None
    # 单鱼优先保持离预期位置最近的真实鱼身。大鱼游过时不能按面积换锁，
    # 也不能把两条分开的鱼取平均，落到中间的空水。
    main = min(parts, key=lambda p: (math.hypot(p[0], p[1]), -p[2]))
    if shoal:
        group = [p for p in parts if p[2] <= 420 and math.dist(p[:2], main[:2]) <= 65]
        if len(group) >= 3:
            return tuple(np.median(np.asarray(group)[:, :2], axis=0))
    if main[2] >= 55:
        return main[:2]
    near = [p for p in parts if math.dist(main[:2],p[:2]) <= (58 if shoal else 36)]
    if sum(p[2] for p in near) < 55:
        return None
    return main[:2]


def farm_landed_fish(frame: Frame, marker: Point) -> Point | None:
    """落水后同时检查实测漂芯、附近的鱼身和两者周围的水面。"""
    scale = frame.height/800
    hsv = cv2.cvtColor(_patch(frame,marker,135,112),cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(hsv,(137,29,115),(179,185,255))
    orange = cv2.inRange(hsv,(0,50,142),(18,209,255))
    floats = cv2.morphologyEx(pink | orange,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(floats)
    for (_,_,w,h,area),(x,y) in zip(stats[1:],centers[1:]):
        if not (24 <= area <= 450 and 5 <= w <= 27 and 5 <= h <= 30
                and .52 <= w/h <= 1.8 and area >= .32*w*h):
            continue
        u, v = round(x), round(y)
        if orange[v,u]:
            # 橙色鱼线、草岸和红色禁投标记不应单独触发保竿。真漂旁有亮边或水纹。
            patch = hsv[max(0,v-17):v+18,max(0,u-17):u+18]
            if cv2.countNonZero(cv2.inRange(patch,(0,0,176),(179,80,255))) < 12:
                continue
        pos = (round(marker[0]+(x-135)*scale),round(marker[1]+(y-112)*scale))
        if not farm_water_at(frame,pos,marker=True,landed=True):
            continue
        fish = follow_shadow(frame,pos,river=True,farm=True)
        if fish is not None and math.dist(pos,fish) <= 66*scale:
            pool = PondView(frame.image)
            if pool.clear(pos, aiming=True) and pool.clear(fish, aiming=True):
                return fish
    return None


def follow_shadow(frame: Frame, previous: Point, shoal: bool = False, *, river=False, farm=False) -> Point | None:
    """只更新已确认目标。缩放镜头、虚线圈或浮漂将暗核切开时，合并附近残留的碎片。"""
    r = 104
    crop = _patch(frame, previous, r, r)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if not shoal:
        dusk = min(sunset_bodies(hsv, pond=bool(farm or river), tracking=True),
                   key=lambda b: math.dist(b.center, (r, r)), default=None)
        if dusk is None and (river or farm):
            dusk = min(bank_bodies(hsv), key=lambda b: math.dist(b.center, (r, r)), default=None)
        if dusk is not None and math.dist(dusk.center, (r, r)) <= 70:
            scale = frame.height/800
            return tuple(round(a+(b-r)*scale) for a, b in zip(previous, dusk.center))
    if farm or (river and cv2.countNonZero(pond_green(hsv)) > .40*r*r*4):
        offset = _farm_track(hsv, r, shoal)
        if offset is None:
            return None
        scale = frame.height/800
        return round(previous[0]+offset[0]*scale), round(previous[1]+offset[1]*scale)
    h, s, v = cv2.split(hsv)
    sea = (h >= (72 if river else 86)) & (h <= 119) & (s > 74) & (v > 27) & (v < 225)
    if river:
        sea |= pond_green(hsv) > 0
    cool = cool_water(hsv)
    day = None if river else day_tracking_core(hsv)
    snow = snow_sea_core(hsv) if day is None and not river and not shoal else None
    # 雪海转镜时亮浅滩会触发日间分割，把整片深水算成暗块。
    # 仅在这种大面积暗块里复核两种水色之间的鱼身，保留原跟踪半径。
    if day is not None and not shoal and np.count_nonzero(day) > .20*day.size:
        snow = snow_edge_core(hsv)
    if snow is not None:
        core = snow
    elif day is not None:
        core = day
    elif np.count_nonzero(cool) > cool.size*.35:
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
    if river and not shoal and sea.sum() > .25*sea.size:
        water_hue = np.median(h[sea])
        vivid = (s >= max(180, np.median(s[sea])+12)) & (h >= water_hue+3.5) & (v <= med+36)
        # 长按拉近后青蓝鱼身比周围水色高约 5~12 个色相，固定 102 会漏检并让跟踪漂到岸边暗部。
        blue_lo = min(102, max(88, int(round(float(water_hue))) + 10))
        blue = sea & (s >= 118) & (h >= blue_lo) & (h <= 118) & (v <= 155)
        blue &= vivid | ((h >= water_hue+6) & (v <= med+9))
        if np.count_nonzero(blue[r-28:r+29, r-28:r+29]) >= 45:
            core = blue
    _, _, stats, centers = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    parts = []
    # 推近时雪海大鱼会超过普通暗斑的 105 像素上限。仅放行已经单独验证的雪海轮廓。
    max_area, max_side = (10600, 160) if snow is not None else (4800, 105)
    for j, (_, _, w, ht, area) in enumerate(stats):
        if not j or not (12 <= area <= max_area and 3 <= w <= max_side and 3 <= ht <= max_side):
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
