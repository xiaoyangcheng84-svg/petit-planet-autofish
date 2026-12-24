"""实机海面分割、局部亮度校正、黑鱼影与鱼群检测、可选 YOLO ONNX。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from petit_fish.core.config import FishShadowConfig, resolve_project_path
from petit_fish.core.types import (
    FishShadowCandidate,
    FishTargetFilter,
    Frame,
    NormalizedROI,
    OverlayBox,
    PixelRect,
    RecognitionResult,
)
from petit_fish.vision.day_sea import day_bodies, daylight_water
from petit_fish.vision.dusk import bank_bodies, brown_water, calm_shallows, dusk_body, olive_surface, side_shadow, sunset_bodies
from petit_fish.vision.pond import (
    PondView, extra_water, grey_exposure, grey_pool_body, grey_pool_surface, pond_body, pond_green,
    shaded_pool, shaded_water_gap, sunlit_body,
)
from petit_fish.vision.recognizers import ONNXYOLODetector
from petit_fish.vision.roi import crop_normalized
from petit_fish.vision.snow import exposed_river_body, snow_bodies

logger = logging.getLogger("petit_fish.vision.fish")

# 寻鱼和转镜复核必须使用同一个下沿，否则边缘鱼影会在停步后消失。
PATROL_SCAN_BOTTOM = .56
_DENSE_FARM_TARGETS = 16


@dataclass
class CoastlineObservation:
    """单帧主视野中提取到的海面与海岸线几何观测（用于纯视觉沿岸自动寻路）。"""

    has_water: bool
    water_ratio: float
    water_center_norm: tuple[float, float]
    coast_y_center_norm: float
    coast_slope_deg: float
    water_mask: np.ndarray | None = None
    roi_offset: PixelRect | None = None
    coast_y_left: float | None = None
    coast_y_right: float | None = None
    coast_fitted: bool = True


def _segment_sunset_rippled_sea(
    crop: np.ndarray,
    hsv: np.ndarray,
    gray: np.ndarray,
    local_std: np.ndarray,
    full_frame_size: tuple[int, int],
    offset: PixelRect,
    config: FishShadowConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """阶段 3：粉红/暖橙/玫瑰晚霞海面分割（利用水面水平波纹极强 gy/gx 各向异性作种子 + 低饱和连通生长）。

    严格排除：高饱和红橙沙滩 (S>=125)、翠绿/黄昏草地 (S>=122 且无水平波纹)、
    纯平粉红天空 (lstd<1.2)、白雪/菜单 (S<28)、木栈桥窄条 (span<0.30 且 S 偏高)。
    """
    h, w = crop.shape[:2]
    hue, S, V = cv2.split(hsv)
    # 真正的粉红、橘色反光有明显暖色分量。草地横向过渡也可能有强梯度。
    warm = ((hue <= 32) | (hue >= 150)) & (crop[:,:,2] > crop[:,:,0])

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mean_gx = cv2.blur(gx, (25, 13))
    mean_gy = cv2.blur(gy, (25, 13))
    aniso = mean_gy / (mean_gx + 2.5)

    seed = (
        warm & (aniso >= 1.75)
        & (mean_gy >= 6.0)
        & (S >= 30)
        & (S <= 122)
        & (V >= 70)
        & (V <= 226)
        & (local_std >= 2.0)
        & (local_std <= 21.0)
    ).astype(np.uint8) * 255

    fw, fh = full_frame_size
    ui_x2 = max(0, min(w, int(fw * 0.24) - offset.x))
    ui_y2 = max(0, min(h, int(fh * 0.34) - offset.y))
    if ui_x2 > 0 and ui_y2 > 0:
        seed[:ui_y2, :ui_x2] = 0

    px1 = py1 = px2 = py2 = 0
    if len(config.exclude_player_box) == 4:
        pbox = NormalizedROI(*config.exclude_player_box).to_pixels(fw, fh)
        px1 = max(0, pbox.x - offset.x)
        py1 = max(0, pbox.y - offset.y)
        px2 = min(w, pbox.x2 - offset.x)
        py2 = min(h, pbox.y2 - offset.y)
        if px2 > px1 and py2 > py1:
            seed[py1:py2, px1:px2] = 0

    # 橙色天光下，远浪比近海饱和度高。只接纳有多排横纹、且连接暗红近海的浪带。
    # 不把同样偏橙的天空、沙地和珊瑚直接放进水色范围。
    orange_waves = None
    if cv2.countNonZero(cv2.inRange(hsv, (3, 123, 85), (14, 183, 201))) > .045*h*w:
        orange = (hue <= 14) & (S >= 63) & (S <= 186) & (V >= 61) & (V <= 205)
        orange[:ui_y2, :ui_x2] = False
        orange[py1:py2, px1:px2] = False
        crests = orange & (mean_gy >= 7) & (aniso >= 1.55) & (local_std >= 1.7) & (local_std <= 23.)
        if (crests.mean() > .04 and (crests.mean(axis=1) > .12).sum() > .12*h
                and (crests.mean(axis=0) > .08).sum() > .36*w):
            band = orange & (cv2.blur(crests.astype(np.float32), (39, 27)) >= .16)
            band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 13), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(band)
            dark = np.bincount(labels[(seed > 0) & (V < 112)], minlength=n)
            active = (dark > .003*h*w) & (stats[:, 2] > .35*w) & (stats[:, 3] > .14*h)
            active[0] = False
            orange_waves = active[labels] & orange
            seed[orange_waves & crests] = 255

    # 日落近岸呈低饱和灰紫色，只有远处带粉色的波峰有明显纹理。
    # 在大块灰紫水色内验证分散的水平波纹，再沿同色的平静水面延伸。
    b, g, r = cv2.split(crop.astype(np.int16))
    violet = ((b-g >= 3) & (b-g <= 22) & (r-g >= -2)
              & (S >= 10) & (S <= 77) & (V >= 58) & (V <= 157))
    # 夕阳变橙时，近岸水面几乎没有波纹，B/G 接近，亮度常低至 55。
    # 只从连片的远海横纹向下连通，不能用暗色本身推断水域。
    bronze = ((b-g >= -11) & (b-g <= 8) & (r-g >= 3) & (r-g <= 58)
              & (S >= 12) & (S <= 114) & (V >= 45) & (V <= 154))
    twilight_tone = violet | bronze
    if ui_x2 and ui_y2:
        twilight_tone[:ui_y2, :ui_x2] = False
    if px2 > px1 and py2 > py1:
        twilight_tone[py1:py2, px1:px2] = False
    dusk = None
    if np.count_nonzero(twilight_tone) > .06*h*w:
        soft = twilight_tone & (local_std < 8.)
        ripples = soft & (mean_gy > 3.8) & (mean_gy > mean_gx*1.45 + 1.)
        if (np.count_nonzero(ripples) > .019*h*w
                and np.count_nonzero(ripples.any(axis=0)) > .30*w
                and np.count_nonzero(ripples.any(axis=1)) > .13*h):
            # 波峰可比周围更亮、更暖。高饱和红沙、青绿草地和白雪不参与扩展。
            rose = warm & (S >= 20) & (S <= 93) & (V >= 72) & (V <= 215) & (local_std <= 19.)
            dusk = (soft | rose) & (cv2.blur(soft.astype(np.float32), (53, 39)) > .14)
            anchors = cv2.blur(ripples.astype(np.float32), (39, 23))
            seed[soft & (anchors > .13)] = 255

    seed_clean = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    seed_clean = cv2.morphologyEx(seed_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 13)))

    roi_area = float(max(1, h * w))
    seed_ratio = cv2.countNonZero(seed_clean) / roi_area
    cols_hit = np.count_nonzero(seed_clean.any(axis=0)) / float(max(1, w))
    if seed_ratio < 0.038 or cols_hit < 0.30:
        visible = np.ones((h, w), bool)
        visible[:ui_y2, :ui_x2] = False
        if px2 > px1 and py2 > py1:
            visible[py1:py2, px1:px2] = False
        return calm_shallows(hsv, local_std, visible)

    water_cand = (
        warm & (S >= 28)
        & (S <= 116)
        & (V >= 66)
        & (V <= 224)
        & (local_std >= 1.0)
        & (local_std <= 18.5)
        & (aniso >= 1.12)
    ).astype(np.uint8) * 255
    if dusk is not None:
        water_cand[dusk] = 255
    if orange_waves is not None:
        water_cand[orange_waves] = 255
    water_cand = cv2.bitwise_or(water_cand, seed_clean)
    if ui_x2 > 0 and ui_y2 > 0:
        water_cand[:ui_y2, :ui_x2] = 0
    if px2 > px1 and py2 > py1:
        water_cand[py1:py2, px1:px2] = 0

    num, labels = cv2.connectedComponents(water_cand)
    counts = np.bincount(labels[seed_clean > 0], minlength=num)
    counts[0] = 0
    grown = (counts[labels] >= 70).astype(np.uint8)*255

    pure_sea = cv2.morphologyEx(grown, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    closed = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 21)))
    wcnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(pure_sea)
    for wc in wcnts:
        if cv2.contourArea(wc) / roi_area >= 0.08:
            cv2.drawContours(filled, [wc], -1, 255, -1)

    if px2 > px1 and py2 > py1:
        filled[py1:py2, px1:px2] = 0
        pure_sea[py1:py2, px1:px2] = 0
    return filled, pure_sea


def segment_river(hsv, full_size, offset, config, *, walking=False):
    """窄河和人工池独立测光，保留暗青色池底，去掉雪岸、立壁与人物。"""
    hue, sat, val = cv2.split(hsv)
    green = pond_green(hsv) > 0
    surface = green | ((hue >= 72) & (hue <= 112) & (sat >= 75) & (val >= 25)
                       & (val <= 235) & ((sat >= 116) | (hue < 100)))
    # 雪地台阶的蓝色阴影也可能很平滑。要求周围有一片连续的深水或青绿水色。
    evidence = surface & (green | (sat >= 151) | (val < 135) | ((hue <= 95) & (sat >= 105)))
    surface &= cv2.blur(evidence.astype(np.float32), (35, 35)) > .22
    surface |= olive_surface(hsv) > 0
    fw, fh = full_size
    surface[:max(0, round(fh*(.23 if walking else .33))-offset.y), :max(0, round(fw*.24)-offset.x)] = False
    if len(config.exclude_player_box) == 4:
        p = NormalizedROI(*config.exclude_player_box).to_pixels(fw, fh)
        surface[max(0,p.y-offset.y):max(0,p.y2-offset.y), max(0,p.x-offset.x):max(0,p.x2-offset.x)] = False
    mask = cv2.morphologyEx(surface.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    v = val.astype(np.float32)
    smooth = cv2.blur(v*v, (11, 11)) - cv2.blur(v, (11, 11))**2 < 36
    support = np.bincount(labels[smooth], minlength=len(stats))
    good = (stats[:, cv2.CC_STAT_AREA] > .008*mask.size) & (support > .38*stats[:, cv2.CC_STAT_AREA])
    good[0] = False
    water = good[labels]
    return water.astype(np.uint8)*255, (water & smooth).astype(np.uint8)*255


def _river_bodies(hsv, water, offset, *, focus=None, walking=False):
    """青绿色河面上的蓝鱼和水面亮度可接近，用周围水色验证独立鱼身。

    长按抛竿时镜头拉近，鱼身偏青蓝（实测 H≈92~98，比周围水色高约 10）且会被
    白色浮漂/实线圈切穿。白色 UI 像素不算鱼身：检索时用略宽色相并闭运算接回被
    白圈断开的两段，统计鱼身/外环颜色时再剔除这些亮白像素。
    """
    for box in bank_bodies(hsv, walking=walking):
        if (water[box.y:box.y2, box.x:box.x2] > 0).mean() >= .66:
            rect = PixelRect(offset.x+box.x, offset.y+box.y, box.w, box.h)
            yield FishShadowCandidate(rect, .85, False, rect.area/water.size, "river_bank")
    for box in sunset_bodies(hsv, pond=True, walking=walking):
        if np.mean(water[box.y:box.y2,box.x:box.x2] > 0) >= .60:
            rect = PixelRect(offset.x+box.x, offset.y+box.y, box.w, box.h)
            yield FishShadowCandidate(rect, .88, False, rect.area/water.size, "river_dusk")
    hue_ch, sat_ch, val_ch = cv2.split(hsv)
    # 白色浮漂与实线圈：低饱和高亮。只当作遮挡物，不当作鱼身。
    overlay = ((sat_ch < 90) & (val_ch > 185)).astype(np.uint8) * 255
    near_water = cv2.dilate(water, np.ones((13, 13), np.uint8))
    water_px = hue_ch[water > 0]
    water_hue = int(np.median(water_px)) if water_px.size else 86
    # 随水色调整蓝色下限，保留深夜仅比水面偏蓝约 5 的鱼身。
    hue_lo = min(102, max(88, water_hue + 5))
    mask = cv2.inRange(hsv, (hue_lo, 118, 28), (118, 255, 155))
    if water_hue <= 80 and water_px.size and np.median(sat_ch[water > 0]) < 100:
        mask |= cv2.inRange(hsv, (84, 86, 28), (105, 255, 136))
    nearby_hue = cv2.blur(hue_ch, (49, 49))
    mask[(nearby_hue >= 98) & (sat_ch < 198)] = 0
    mask &= near_water
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 行走帧的图宽是普通检测的 2/3，避免把相邻小鱼连成一块。
    span = 7 if walking else 11
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (span, span)))
    # 阴影里深青池水会把鱼身连到远岸，闭运算也可能把相邻鱼粘在一起。
    # 只在蓝色鱼身旁剔除实测的低饱和水色，保留浮漂和圈线遮挡处的连接。
    if 65 <= water_hue <= 86:
        sample = hsv[::6, ::6][water[::6, ::6] > 0]
        if len(sample) >= 80 and shaded_pool(*np.median(sample, axis=0)):
            blue = cv2.inRange(hsv, (91, 166, 35), (101, 255, 94)) & mask
            blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            around = cv2.dilate(blue, np.ones((11, 11), np.uint8))
            mask[(around & shaded_water_gap(hsv)) > 0] = 0
    mask &= cv2.bitwise_or(water, cv2.bitwise_and(overlay, cv2.dilate(water, np.ones((9, 9), np.uint8))))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = list(enumerate(stats[1:].tolist(), 1))
    if focus and len(regions) >= _DENSE_FARM_TARGETS:
        # 密集池先复核靠近当前抛竿方向的轮廓，找到足够多可达鱼身即可结束。
        fx, fy = focus
        def distance(item):
            x, y, w, h, _ = item[1]
            return abs(x+w/2-fx) + abs(y+h/2-fy)
        regions.sort(key=distance)
    min_area, narrow, long = (34, 4, 10) if walking else (72, 6, 15)
    for k, (x, y, w, h, area) in regions:
        if not (min_area <= area <= 6000 and narrow <= min(w, h) and long <= max(w, h) <= 160
                and max(w, h) <= 4.5*min(w, h) and .24*w*h < area < .90*w*h):
            continue
        if min(x, y, mask.shape[0]-y-h, mask.shape[1]-x-w) < 7:
            continue
        roi = np.s_[y-7:y+h+7, x-7:x+w+7]
        patch = hsv[roi]
        ov = overlay[roi] > 0
        occluded = bool(ov[7:-7, 7:-7].any())
        rim = (water[roi] > 0) | ov
        rim[7:-7, 7:-7] = False
        if rim.sum() < (.62 if occluded else .78)*(rim.size-w*h):
            continue
        sea_rim = rim & ~ov
        if not sea_rim.any():
            continue
        body = patch[(labels[roi] == k) & ~ov]
        if len(body) < 24:
            continue
        hue, sat, val = np.median(body, axis=0)
        bh, bs, bv = np.median(patch[sea_rim], axis=0)
        rim_limit = 5.
        if bh <= 80:
            # 日照下鱼身下方还会有偏青的投影。仅用周围绿水测光，避免把投影
            # 带来的色差误判成岸边杂色，同时要求鱼身本身有足够深的蓝色暗核。
            green = sea_rim & (pond_green(patch) > 0)
            if green.sum() < .48*sea_rim.sum():
                continue
            sea_rim = green
            bh, bs, bv = np.median(patch[sea_rim], axis=0)
            if (hue-bh < 10 or sat-bs < 15
                    or pond_body(patch, (bh, bs, bv))[(labels[roi] == k) & ~ov].mean() < .50):
                continue
            # 鱼身下方的青色投影会混进外环。沿用日间海鱼的相对暗核判据，
            # 只有高对比、明显偏蓝的独立鱼身才容许周围绿水色相稍有起伏。
            if hue-bh >= 16 and sat-bs >= 28 and val <= .66*bv and body[:, 2].std() <= 10:
                rim_limit = 7.
        # 桥下阴影里实测鱼身比水亮 16，色相只差 5，饱和度高约 30。
        bright_blue = sat >= 180 and sat-bs >= 14 and hue-bh >= 3.5
        night_blue = 95 <= bh <= 108 and bs >= 228 and hue-bh >= 5 and sat >= 154 and val <= bv-5
        if ((not bright_blue and not night_blue and (hue-bh < 6 or val > bv+9))
                or val > bv+36 or body[:, 2].std() > (32 if occluded else 12)
                or patch[sea_rim, 0].std() > rim_limit):
            continue
        box = PixelRect(offset.x+x, offset.y+y, w, h)
        yield FishShadowCandidate(box, .88, False, area/mask.size, "river_blue")


def _grey_pool_targets(hsv, offset, size, config):
    """灰绿池水仅在常规扫描无鱼时补检，保留人物遮罩、左右边界和射程检查。"""
    wet = grey_pool_surface(hsv)
    if not cv2.countNonZero(wet):
        return
    fw, fh = size
    if len(config.exclude_player_box) == 4:
        p = NormalizedROI(*config.exclude_player_box).to_pixels(fw, fh)
        wet[max(0, p.y-offset.y):max(0, p.y2-offset.y), max(0, p.x-offset.x):max(0, p.x2-offset.x)] = 0
    body = cv2.morphologyEx(grey_pool_body(grey_exposure(hsv)) & wet, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(body)
    pad = 7
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not (60 <= area <= 4300 and min(w, h) >= 6 and 14 <= max(w, h) <= 106
                and max(w, h) <= 4.5*min(w, h) and .21*w*h < area < .88*w*h):
            continue
        if min(x, y, wet.shape[1]-x-w, wet.shape[0]-y-h) < pad:
            continue
        box = PixelRect(offset.x+x, offset.y+y, w, h)
        if box.x < .24*fw and box.y < .33*fh:
            continue
        roi = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
        rim = (wet[roi] > 0) & (body[roi] == 0)
        rim[pad:-pad, pad:-pad] = False
        if (rim.sum() < .74*(rim.size-w*h)
                or min(rim[:pad].mean(), rim[-pad:].mean(), rim[:, :pad].mean(), rim[:, -pad:].mean()) < .48):
            continue
        patch = hsv[roi]
        pixels = patch[labels[roi] == k]
        bh, bs, bv = np.median(patch[rim], axis=0)
        hue, sat, val = np.median(pixels, axis=0)
        if hue-bh >= 20 and sat-bs >= 14 and bv-val >= 10 and pixels[:, 2].std() < 9:
            yield FishShadowCandidate(box, .86, False, area/wet.size, "river_dusk"), wet


def _night_pool_targets(hsv, offset, size, pool, limit, water):
    """从深青水里分离高饱和的鱼身。用每条鱼自己的外环测光，避免把池底投影并入鱼群。"""
    fw, fh = size
    mask = cv2.inRange(hsv, (100, 204, 32), (110, 255, 118))
    if cv2.countNonZero(mask) < 110:
        return
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    bodies = []
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not (38 <= area <= 4000 and min(w,h) >= 5 and 11 <= max(w,h) <= 100
                and max(w,h) < 5*min(w,h) and .21*w*h <= area < .94*w*h):
            continue
        if min(x, y, mask.shape[1]-x-w, mask.shape[0]-y-h) < 8:
            continue
        box = PixelRect(offset.x+x, offset.y+y, w, h)
        cx, cy = box.center
        if not (.14*fw < cx < .86*fw and .18*fh < cy <= min(.65, limit)*fh):
            continue
        # 整个轮廓都要避开角色、鱼竿及任务栏。不能仅检查检测框中心。
        if (box.x < .24*fw and box.y < .33*fh) or (
                box.x < .57*fw and box.x2 > .43*fw and box.y2 > .39*fh):
            continue
        roi = np.s_[y-8:y+h+8, x-8:x+w+8]
        if np.mean(water[roi][labels[roi] == k] > 0) < .92:
            continue
        patch = hsv[roi]
        rim = cv2.inRange(patch, (79, 130, 24), (104, 255, 148)) > 0
        rim[8:-8, 8:-8] = False
        if rim.sum() < .80*(rim.size-w*h) or min(rim[:8].mean(), rim[-8:].mean()) < .55:
            continue
        body = patch[labels[roi] == k]
        bh, bs, bv = np.median(patch[rim], axis=0)
        hue, sat, val = np.median(body, axis=0)
        if (hue-bh < 4 or (sat-bs < 10 and (bv-val < 11 or hue-bh < 6)) or body[:,2].std() >= 16
                or not pool.clear(box.center, night=True)):
            continue
        if cy > .60*fh and area >= 220:
            continue
        bodies.append((box, area))
    # 鱼群以最靠近群中心的真实鱼身为锚点，单独的大鱼保留自己的位置。
    small = [(box, area) for box, area in bodies if area < 220]
    used = set()
    for box, _ in sorted(small, key=lambda item: abs(item[0].center[0]-fw/2)):
        if box.center in used:
            continue
        group = [b for b, _ in small if b.center not in used and math.dist(b.center, box.center) <= 68]
        if len(group) < 3:
            continue
        middle = np.median([b.center for b in group], axis=0)
        anchor = min(group, key=lambda b: math.dist(b.center, middle))
        used.update(b.center for b in group)
        yield FishShadowCandidate(anchor, .88, False, sum(b.area for b in group)/mask.size, "shoal")
    for box, area in bodies:
        if area >= 145 and box.center not in used:
            yield FishShadowCandidate(box, .86, False, area/mask.size, "river_blue")


def _pair_in_shadow(match, fish, blue, hsv, offset):
    """只拆中心落在暗绿池水、两边各有一条独立蓝鱼的普通暗斑。"""
    if match.label != "fish_shadow":
        return False
    box, a = match.box, fish.box
    mx, my = box.center
    x, y = mx-offset.x, my-offset.y
    if not (0 <= y < hsv.shape[0] and 0 <= x < hsv.shape[1]) or not shaded_pool(*hsv[y, x]):
        return False
    for other in blue:
        b = other.box
        cx, cy = b.center
        if not (box.x <= cx < box.x2 and box.y <= cy < box.y2):
            continue
        if b.x2 <= mx < a.x or a.x2 <= mx < b.x or b.y2 <= my < a.y or a.y2 <= my < b.y:
            return True
    return False


def _farm_fish(image, candidate):
    """封闭渔场的鱼身在青色水底上呈蓝色。完整检查四周，排除树冠、岸影和堤坝。"""
    box = candidate.box
    x, y, w, h = box.x, box.y, box.w, box.h
    if candidate.label in ("river_dusk", "river_bank"):
        # 暮色鱼已核对过四周水色，不能再要求日间的高饱和蓝色鱼身。
        return True
    pad = 11
    if min(x, y, image.shape[1]-x-w, image.shape[0]-y-h) < pad:
        return False
    patch = cv2.cvtColor(image[y-pad:y+h+pad, x-pad:x+w+pad], cv2.COLOR_BGR2HSV)
    water = (cv2.inRange(patch, (74, 118, 26), (108, 255, 172)) | extra_water(patch)) > 0
    rim = np.ones_like(water)
    rim[pad:-pad, pad:-pad] = False
    green = pond_green(patch) > 0
    sunlit = green[rim].mean() > .48
    if sunlit:
        water |= green
    if water[rim].mean() < .83 or min(water[:pad].mean(), water[-pad:].mean(),
                                      water[:, :pad].mean(), water[:, -pad:].mean()) < .60:
        return False
    around = patch[rim & (green if sunlit else water)]
    bh, bs, bv = np.median(around, axis=0)
    deep = 101 < bh <= 106 and bs >= 150 and bv <= 85
    variation = around[:, 2].std()
    if (bh > 101 and not deep) or variation > 24:
        return False
    if not sunlit and variation > 16:
        # 雪岸立壁的下沿有时被水纹切成小块。蓝色深暗边在上方连续延伸。
        top = np.median(patch[:pad][water[:pad]], axis=0)
        bottom = np.median(patch[-pad:][water[-pad:]], axis=0)
        if top[0] > bottom[0]+5 and top[2] < bottom[2]-25:
            return False
    body = patch[pad:-pad, pad:-pad]
    if sunlit or deep or (bh < 95 and candidate.label != "shoal"):
        # 斜岸的深色壁面也会偏蓝。蓝色延伸到明暗混杂的外环时沿用原暗核要求。
        if bh <= 80 and shaded_pool(bh, bs, bv) and (
                candidate.label == "shoal" or
                (variation > 16 and pond_body(patch, (bh, bs, bv))[rim].mean() > .09)):
            core = sunlit_body(body, bv, bs) > 0
        else:
            core = pond_body(body, (bh, bs, bv))
        if core.sum() < max(35, w*h*(.07 if candidate.label == "shoal" else .17)):
            return False
        hue, sat, val = np.median(body[core], axis=0)
        if sunlit:
            return hue-bh >= 10 and sat-bs >= 15 and body[:, :, 2][core].std() < 19
        # 夜间角色投影被水纹切开时，每一块都可能通过暗斑检查。仅复核暗青水里
        # 色差较小的普通目标。保留轮廓清楚的近身鱼，不扩大人物遮罩。
        if (80 < bh < 95 and bv <= 105 and val < bv and hue-bh < 9 and sat-bs < 25
                and not candidate.is_gold and candidate.label in ("fish_shadow", "river_blue")):
            # 从带外环的原图取两像素邻域，避免把检测框或遮罩边界当成鱼身边缘。
            hs = patch[:, :, :2]
            delta = cv2.subtract(hs, cv2.erode(hs, np.ones((5, 5), np.uint8)))
            dh, ds = cv2.split(delta[pad:-pad, pad:-pad])
            edge = (dh >= 4) & (ds >= 10) & ((body[:, :, 1] >= 185) | (ds >= 18))
            if np.count_nonzero(edge & core) < .035 * np.count_nonzero(core):
                return False
        return (hue-bh >= 5 and (sat-bs >= 12 or bv-val >= 15)
                and val <= bv+34 and body[:, :, 2][core].std() < 18)
    core = cv2.inRange(patch, (101, 175, 22), (118, 255, 159))
    blue = body[core[pad:-pad, pad:-pad] > 0]
    if len(blue) < max(35, w*h*(.07 if candidate.label == "shoal" else .17)):
        return False
    hue, sat, val = np.median(blue, axis=0)
    # 雪岸立柱在蓝水中投下宽斑，斑块与周围水面等亮，上沿连着更暗的堤影。
    # 仅复核这种大块普通目标，保留同一位置有独立轮廓的鱼。
    if (candidate.label == "river_blue" and not candidate.is_gold
            and len(blue) >= .002 * image.shape[0] * image.shape[1]
            and bv <= 125 and abs(val-bv) < 10 and hue-bh < 7):
        above = patch[:pad, pad:-pad]
        bank = (above[:, :, 2] < bv-10) & (above[:, :, 1] > bs+5)
        if bank.mean() > .45:
            hs = patch[:, :, :2]
            delta = cv2.subtract(hs, cv2.erode(hs, np.ones((5, 5), np.uint8)))
            dh, ds = cv2.split(delta[pad:-pad, pad:-pad])
            edge = (dh >= 4) & (ds >= 16) & (core[pad:-pad, pad:-pad] > 0)
            if np.count_nonzero(edge) < .08 * len(blue):
                return False
    if candidate.label == "shoal":
        # 整条堤影可能与水纹组合成“鱼群”。至少要有一个不贯穿窗口的独立鱼身。
        if hue < 102 or hue-bh < 5:
            return False
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        islands = cv2.connectedComponentsWithStats(core)[2][1:]
        sizes = [area for cx, cy, cw, ch, area in islands.tolist()
                 if cw < core.shape[1] and ch < core.shape[0] and cx < w+pad and cy < h+pad
                 and cx+cw > pad and cy+ch > pad]
        if max(sizes, default=0) < 32 and sum(area >= 13 for area in sizes) < 3:
            return False
    return (hue-bh >= 4 and (sat >= 211 or sat-bs >= 16)
            and val <= bv+34 and blue[:, 2].std() < 18)


def _sea_visible(shape, full_size, offset, config):
    fw, fh = full_size
    visible = np.ones(shape, bool)
    visible[:max(0, round(.34*fh)-offset.y), :max(0, round(.24*fw)-offset.x)] = False
    if len(config.exclude_player_box) == 4:
        p = NormalizedROI(*config.exclude_player_box).to_pixels(fw, fh)
        visible[max(0,p.y-offset.y):max(0,p.y2-offset.y),
                max(0,p.x-offset.x):max(0,p.x2-offset.x)] = False
    return visible


def segment_smooth_water(
    crop: np.ndarray,
    config: FishShadowConfig,
    full_frame_size: tuple[int, int],
    offset: PixelRect,
    *,
    navigation: bool = False,
    fish_cyan: bool = True,
    hsv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """从大片连续水面向局部浅水扩展。返回可搜索区域及用于测光的纯水像素。"""
    h, w = crop.shape[:2]
    empty = np.zeros((h, w), np.uint8)
    if min(h, w) < 20:
        return empty, empty
    fw, fh = full_frame_size
    if hsv is None:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    b, g, r = cv2.split(crop.astype(np.int16))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (11, 11))
    std = np.sqrt(np.maximum(0., cv2.blur(gray*gray, (11, 11))-mean*mean))
    # 去除缓慢变化的深浅渐变，量化草叶、碎石和发光水草的细纹。
    grain = cv2.blur(np.abs(gray-cv2.blur(gray, (7, 7))), (23, 23))
    visible = _sea_visible((h, w), full_frame_size, offset, config)

    # 排除画面顶部高明低饱和平滑晴朗蓝天（防止平视机位把顶部蓝天误认成 7% 远海）
    sky = np.zeros((h, w), bool)
    sky_lim = max(0, round(.32 * fh) - offset.y)
    if sky_lim > 0:
        sky[:sky_lim] = (val[:sky_lim] >= 224) & (sat[:sky_lim] <= 105) & (grain[:sky_lim] < 1.1) & (std[:sky_lim] < 3.5)

    # 夜间沙滩和草地之间有一条暗蓝色过渡带，色相和海水接近。
    # 暗处要求足够的相对色差，亮处保留低饱和的阴天水面。
    # 晨光下 H=88~89 的青海常有 G-B=5~10，原先在鱼身周围形成断带。
    # 只补足平滑的高饱和青水，后续仍检查连片面积、岸边纹理和鱼身。
    fish_cyan = fish_cyan and not navigation
    cyan = fish_cyan and (b >= g-10) & (b-r >= 55) & (sat >= 130) & (val >= 105) & (grain < 1.4)
    blue = ((hue >= 88) & (hue <= 125) & (b-r >= 18) & ((b >= g-4) | cyan)
            & (val >= 32) & (val <= 242) & (sat >= 58) & (~sky)
            & ((g-r >= 12) | ((hue >= 100) & (b-g >= 13))))
    cap = float(np.clip(config.water_max_texture_std, 3., 8.))
    open_water = (blue & visible & (std <= cap)
                  & (((val >= 83) & (sat >= 90) & (g-r >= 25))
                     | ((sat >= 155) & (g-r >= 17) & (grain < 1.0))
                     | ((grain < .56) & (std < 1.45) & (g-r >= 18))))
    # 日落偏绿与护眼暖屏下，只有足够平整且连片的区域能独立作为水面。
    # 夜草与沙滩边缘虽有相同色相，通常不具备这种空间连续性。
    teal = ((hue >= 55) & (hue < 88) & (val >= 75) & (val <= 238)
            & (g-r >= 38) & (b-r >= 7) & (sat >= 65) & (~sky))
    green = teal & visible & (grain < .62) & (std < 1.65)
    if navigation:
        # 低机位近岸碎浪与晴天平视青蓝波浪反差较大（std 可达 15~18）。仅导航时补回高连片海面，不扩大鱼影搜索区。
        waves = (visible & (~sky) & (hue >= 92) & (hue <= 104) & (sat >= 176)
                 & (val >= 95) & (val <= 235) & (g-r >= 45))
        sunlit = (visible & (~sky) & (hue >= 84) & (hue <= 106) & (sat >= 96)
                  & (val >= 110) & (val <= 222) & (b-r >= 55) & (g-r >= 40)
                  & (b >= g - 12) & (std <= 20.0))
        nav_band = waves | sunlit
        open_water |= nav_band & (cv2.blur(nav_band.astype(np.float32), (31, 19)) > .56)
    seeds = open_water | green
    # 用局部覆盖率去掉散落在草丛、岩石和栏杆之间的小色块。
    density = cv2.blur(seeds.astype(np.float32), (31, 23))
    seeds &= density >= (.39 if navigation else .48)
    clean = cv2.morphologyEx(seeds.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    approved = np.zeros(n, np.uint8)
    min_area = max(200, int(h*w*(.011 if navigation else .019)))
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < min_area or cw < .115*w or ch < .065*h:
            continue
        region = np.s_[y:y+ch,x:x+cw]
        component = labels[region] == i
        # 透视下的远海会延伸到画面上部；底部孤立的反光、阴影不能启动寻路。
        if offset.y+y > fh*.43:
            continue
        strong = component & open_water[region]
        deep = np.count_nonzero(strong & ((val[region] >= 83) | (sat[region] >= 158)))
        if deep < .17*area:
            if (cw < .33*w or area < .09*h*w or
                    np.mean(grain[region][component]) > .48):
                continue
        approved[i] = 255
    core = approved[labels]
    if not cv2.countNonZero(core):
        return _segment_sunset_rippled_sea(crop, hsv, gray, std, full_frame_size, offset, config)

    # 少量蓝色水洼有时会先通过常规检测，不能因此错过主体为灰紫色的海面。
    if (cv2.countNonZero(core) < .18*h*w
            and np.count_nonzero((b-g >= -11) & (b-g <= 22) & (r-g >= -2) & (sat < 115) & visible) > .10*h*w):
        dusk, pure_dusk = _segment_sunset_rippled_sea(crop, hsv, gray, std, full_frame_size, offset, config)
        if cv2.countNonZero(dusk) > 2*cv2.countNonZero(core):
            return dusk, pure_dusk

    # 仅在已验证水面附近吸收碎浪和低照度过渡，不能把整片陆地并入水域。
    near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 29))) > 0
    water_tone = (blue & (std <= (20.0 if navigation else cap + 2.5))) | (teal & (std < 2.4) & (grain < .86))
    pure = ((core > 0) | (near & visible & water_tone & (std < cap))).astype(np.uint8)*255
    glare = (val > 170) & (sat < 155) & (b >= r-8)
    # 鱼周围的金环可与人物遮罩相切。保留紧靠海面的环线，再有限填洞。
    gold = cv2.inRange(hsv, tuple(config.gold_hsv.lower), tuple(config.gold_hsv.upper)) > 0
    expanded = ((pure > 0) | (near & visible & (water_tone | glare | gold))).astype(np.uint8)*255
    if fish_cyan and np.count_nonzero(cyan & (hue >= 88) & (hue <= 90)) > .035*h*w:
        # 近岸鱼身使平滑度检测留下缺口。只补同色水包围、紧邻已确认海面的部分。
        field = cv2.inRange(hsv, (86, 130, 60), (92, 255, 225))
        support = cv2.blur(field, (37, 37)) >= 210
        close_to_sea = cv2.dilate(core, np.ones((61, 61), np.uint8)) > 0
        expanded[support & close_to_sea & visible & (field > 0)] = 255
    closed = cv2.morphologyEx(expanded, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27, 23)))
    # 金环的外缘若已碰到遮罩，先验证环外有足够纯水，再单独填回环内部分。
    rings, _ = cv2.findContours(gold.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for ring in rings:
        x, y, cw, ch = cv2.boundingRect(ring)
        if not (18 <= max(cw, ch) <= 110 and min(cw, ch) >= 10):
            continue
        if cv2.contourArea(ring) < .4*cw*ch:
            continue
        region = np.s_[max(0,y-13):y+ch+13, max(0,x-13):x+cw+13]
        if np.mean(pure[region] > 0) >= .33:
            cv2.drawContours(closed, [ring], -1, 255, -1)
    # 只填鱼影大小的内部空洞，避免环形水域包围的陆地和大块木板也被涂成海。
    holes, _ = cv2.findContours(cv2.bitwise_not(closed), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for hole in holes:
        x, y, cw, ch = cv2.boundingRect(hole)
        if x and y and x+cw < w and y+ch < h and cw <= 115 and ch <= 100:
            cv2.drawContours(closed, [hole], -1, 255, -1)
    closed[~visible] = 0
    pure[~visible] = 0
    return closed, pure


def _exclude_snow_bank(frame, mask, offset):
    """仅修正沿海导航掩码。由岸边连片白雪确认蓝色阴影，保留有浪纹的水面。"""
    if not cv2.countNonZero(mask):
        return mask
    h, w = mask.shape
    # 在小图上复核，连同识鱼区域下方的陆地一起看。
    scale = min(1., 320/frame.width)
    small = cv2.resize(frame.image, (round(frame.width*scale), round(frame.height*scale)))
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    snow = cv2.inRange(sat, 0, 52) & cv2.inRange(val, 174, 255)
    if cv2.countNonZero(snow) < snow.size*.025:
        return mask
    snow = cv2.morphologyEx(snow, cv2.MORPH_OPEN, np.ones((7, 11), np.uint8))
    snow[:round(len(snow)*.27)] = 0
    if cv2.countNonZero(snow) < snow.size*.018:
        return mask
    shade = ((hue >= 97) & (hue <= 122) & (sat >= 40) & (sat <= 117)
             & (val >= 144) & (cv2.absdiff(val, cv2.blur(val, (7, 7))) < 6))
    shade = cv2.morphologyEx(shade.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(shade)
    near = cv2.dilate(snow, np.ones((11, 11), np.uint8)) > 0
    contact = np.bincount(labels[near], minlength=n)
    reject = ((contact >= .65*stats[:, 2]) & (stats[:, 4] >= .012*shade.size)
              & (stats[:, 2] >= .12*small.shape[1]))
    reject[0] = False
    if not reject.any():
        return mask
    ice = cv2.dilate(reject[labels].astype(np.uint8), np.ones((9, 9), np.uint8))
    ice = cv2.resize(ice, (frame.width, frame.height), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(mask, mask, mask=1-ice[offset.y:offset.y+h, offset.x:offset.x+w])


def _bridge_shadow(image: np.ndarray, box: PixelRect, core: np.ndarray) -> bool:
    """回看搜索框外的阴影和桥板。只否决连在桥上的局部目标。"""
    x, y, w, h = box.x, box.y, box.w, box.h
    left, top = max(0, x-60), max(0, y-65)
    i, j = y-top, x-left
    if i < 12:
        return False
    patch = cv2.cvtColor(image[top:y+h+20, left:x+w+60], cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(patch)
    ch, cs, cv = np.median(core, axis=0)
    # 夜间桥影和海面色相相近。检查暗核是否向上延伸并横向展开，
    # 或被扫描上沿截成宽扁碎片。保留同一位置有独立色差的真鱼。
    if 78 <= ch <= 120:
        rows = slice(max(0, i-18), i)
        dark = (np.abs(hue[rows].astype(np.int16)-ch) <= 6) & (val[rows] <= cv+min(8, cv*.10))
        above = dark[:, j:j+w].mean()
        if above > .36:
            sides = np.hstack((dark[:, max(0, j-28):j], dark[:, j+w:j+w+28]))
            wide = sides.size and sides.mean() > .30
            if (wide or w >= 2.7*h) and (abs(ch-np.median(hue[i:])) <= 2.5 or h <= 8):
                return True
    # 白天桥板下的横向投影及桥面板缝。要求连续多行木色或灰紫板面，
    # 避免仅因画面里有桥、金色图标或一条反光就忽略周围的鱼。
    wood = ((hue[:i] <= 23) | (hue[:i] >= 170)) & (sat[:i] >= 48) & (val[:i] >= 81)
    planks = np.count_nonzero(wood.mean(axis=1) > .60) >= 12
    if planks and w >= 1.5*h and 78 <= ch <= 100 and cs < 188:
        return True
    if cs < 95 and (ch > 122 or ch < 25):
        deck = (sat < 92) & ((hue > 118) | (hue < 23))
        # 横向波纹本身也能呈暖色，桥面还需有横跨多行的板缝或立柱边缘。
        edges = np.abs(np.diff(val[:i].astype(np.int16), axis=1)) > 9
        return bool((planks or deck.mean() > .53) and edges.mean() > .045)
    return False


def _shadow_core(body, candidate):
    # 鱼群框里经常有超过八成的空水。取最暗的一小部分，避免把同亮度的整片水算进桥影。
    if candidate.label == "shoal":
        pixels = body.reshape(-1, 3)
        count = min(len(pixels), max(8, round(.08*len(pixels))))
        return pixels[np.argpartition(pixels[:, 2], count-1)[:count]]
    return body[body[:, :, 2] <= np.percentile(body[:, :, 2], 18)]


def _attached_to_scenery(image: np.ndarray, candidate: FishShadowCandidate, *, coastal=False) -> bool:
    """使用完整工作帧检查候选上方是否连接码头，以及暗部是否属于成片水草。"""
    if candidate.label in ("river_blue", "river_dusk", "river_bank"):
        # 已验证独立鱼身和周围水色，暗核验证会误删亮于水面的鱼。
        return False
    box = candidate.box
    x, y, w, h = box.x, box.y, box.w, box.h
    x0, y0 = max(0, x-10), max(0, y-22)
    patch = cv2.cvtColor(image[y0:y+h+10, x0:x+w+10], cv2.COLOR_BGR2HSV)
    i, j = y-y0, x-x0
    hue, sat, val = cv2.split(patch)
    body = patch[i:i+h, j:j+w]
    core = _shadow_core(body, candidate)
    if _bridge_shadow(image, box, core):
        return True
    if candidate.is_gold:
        return False
    ch, cs, _ = np.median(core, axis=0)
    ring = np.ones(hue.shape, bool)
    ring[i:i+h, j:j+w] = False
    if not ring.any():
        return True
    # 近岸新增的搜索带里，石缝和码头倒影通常只是水面变暗。
    # 蓝色鱼身应有独立色差，或明显深于外围的水色。
    if (y+h/2 > image.shape[0]*.52 and cs > 145 and 85 <= ch <= 123
            and ch - np.median(hue[ring]) < 3
            and np.median(val[ring]) - np.median(core[:, 2]) < 21):
        return True
    # 查到搜索区外，避免码头底部被裁成孤立的暗块。只检查蓝绿水面。
    if not 78 <= ch <= 123 or i < 6:
        return False
    top = patch[:i, max(0,j-4):j+w+4]
    th, ts, tv = cv2.split(top)
    structure = ((ts < 135) & (tv < 172)) | ((th >= 104) & (tv < 85) & (ts < 224))
    # 阴天和深夜整片水都可能低饱和，只有上方与下方背景明显不同才判为柱子。
    below = patch[i+h:, :, :]
    if not below.size:
        return False
    bh, bs, bv = np.median(below.reshape(-1,3), axis=0)
    different = (abs(np.median(th)-bh) >= 4 or abs(np.median(ts)-bs) >= 28
                 or abs(np.median(tv)-bv) >= 15)
    # 暮色下暗青鱼身与灰紫海面的色相不同，鱼身上下同为低饱和暮色水面时不能判成桥柱。
    twilight = (candidate.label == "shoal" and bh >= 125 and np.median(th) >= 125
                and bs < 74 and np.median(ts) < 74
                and abs(np.median(tv)-bv) < 14 and cs < 115)
    # 暮色的泡沫、透出水草的浅水、本体都可能低饱和。先看暗核是否
    # 在上方延续成柱子，再核对鱼的轮廓和周围暖水，不能把整片浅海当成桥。
    if different and 88 <= ch <= 123 and 17 <= cs < 140:
        body_fill = dusk_body(body).mean()
        core_v = np.median(core[:, 2])
        extension = dusk_body(top[-6:]) & (tv[-6:] <= core_v+8)
        if (.11 < body_fill < .77 and extension.mean() < .10
                and brown_water(patch)[ring].mean() >= .20
                and np.median(val[ring]) - core_v >= 15):
            return False
    if different and not twilight and structure.mean() > .31 and structure[-6:].mean() > .19:
        return True
    if different and h > 1.8*w and (structure.mean() > .24 or np.mean((th < 55) & (ts > 40)) > .28):
        return True

    if coastal and 81 <= np.median(th) <= 106 and 140 <= np.median(ts) < 228 and np.median(tv) >= 132:
        # 横向浅滩会被水域边界切出一条或多条暗纹。直接检查原图中暗纹下方的水色，
        # 单鱼和聚合后的鱼群都必须有独立暗核，不能靠海面与海床之间的色差通过。
        drop = np.median(tv) - np.median(core[:, 2])
        if np.mean(daylight_water(below) > 0) < .70 and drop < 46:
            return True
        if (drop >= 50 and cs >= 120 and 81 <= ch <= 108
                and np.mean(daylight_water(patch)[ring] > 0) >= .65):
            return False

    # 水草向周围延伸并呈青绿色。保留颜色明显比周围水草偏蓝的真鱼。
    vegetation = (hue >= 63) & (hue <= 95) & (sat >= 125)
    green = vegetation[ring]
    if green.mean() < .17:
        return False
    local_h = float(np.median(hue[ring]))
    # 青海和草的色相会重叠。鱼体与外圈有明显亮度落差、且四周绝大部分
    # 是同色海水时，不让一两条高光拉高标准差后把整条鱼归为水草。
    if (86 <= local_h <= 91 and 84 <= ch <= 96 and np.median(val[ring]) >= 110
            and np.median(val[ring]) - np.median(core[:, 2]) >= 35
            and np.mean((np.abs(hue[ring] - local_h) <= 3) & (sat[ring] >= 130)) >= .83):
        return False
    return (ch <= 98 and ch <= local_h+2.5 and cs >= 155
            and (np.std(val[ring]) >= 5 or np.std(hue[ring]) >= 2))


def _night_body(hsv: np.ndarray, local_v: np.ndarray) -> np.ndarray:
    """高饱和夜海里，暗鱼身会褪色并略偏蓝。补回只看明度时断开的鱼尾。"""
    h, s, v = cv2.split(hsv)
    return ((h >= 99) & (h <= 113) & (s >= 154) & (s < 243)
            & (v >= 23) & (cv2.subtract(local_v, v) >= 5))


def _expand_night_box(
    box: PixelRect,
    offset: PixelRect,
    hsv: np.ndarray,
    water_mask: np.ndarray,
    local_v: np.ndarray,
    med_h: int,
    med_s: int,
) -> PixelRect:
    """从已确认的夜间暗核出发，沿相连的偏蓝低饱和鱼体色度像素补全鱼头、鱼尾和胸鳍。"""
    gh, gw = water_mask.shape[:2]
    x, y = box.x - offset.x, box.y - offset.y
    w, h = box.w, box.h
    pad_x, pad_y = 26, 26
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(gw, x + w + pad_x), min(gh, y + h + pad_y)
    sub_hsv = hsv[y1:y2, x1:x2]
    sh, ss, sv = cv2.split(sub_hsv)
    sub_wm = water_mask[y1:y2, x1:x2] > 0
    sub_lv = local_v[y1:y2, x1:x2]
    s_hi = max(145, med_s - 12)
    chr_mask = (
        sub_wm
        & (sh >= med_h + 3)
        & (sh <= min(124, med_h + 15))
        & (ss >= 145)
        & (ss <= s_hi)
        & (sv >= 20)
        & (sv <= cv2.add(sub_lv, 2))
    ).astype(np.uint8)
    seed = np.zeros_like(chr_mask)
    sy1, sy2 = max(0, y - y1), min(chr_mask.shape[0], y + h - y1)
    sx1, sx2 = max(0, x - x1), min(chr_mask.shape[1], x + w - x1)
    seed[sy1:sy2, sx1:sx2] = 1
    # 轻微闭运算跨过鱼鳍与鱼身之间 1~2px 的亮纹间隙，仅保留与种子框相连的像素
    chr_mask = cv2.morphologyEx(chr_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, labels = cv2.connectedComponents(chr_mask)
    if num <= 1:
        return box
    hit_labels = np.unique(labels[(labels > 0) & (seed > 0)])
    if hit_labels.size == 0:
        return box
    grown = np.isin(labels, hit_labels)
    # 与原检测框取并集，避免只因局部色差减弱反而缩框
    ys, xs = np.nonzero(grown)
    nx1 = min(x, x1 + int(xs.min()))
    ny1 = min(y, y1 + int(ys.min()))
    nx2 = max(x + w, x1 + int(xs.max()) + 1)
    ny2 = max(y + h, y1 + int(ys.max()) + 1)
    nw, nh = nx2 - nx1, ny2 - ny1
    if nw > 115 or nh > 115 or max(nw, nh) / float(max(1, min(nw, nh))) > 4.5:
        return box
    # 若扩出面积异常激增（说明贴到了浅水色带），放弃扩框
    if nw * nh > max(w * h * 4.5, 4200):
        return box
    return PixelRect(offset.x + nx1, offset.y + ny1, nw, nh)


def _night_shadow_supported(
    candidate: FishShadowCandidate, hsv: np.ndarray, offset: PixelRect
) -> bool:
    """用紧邻鱼身的水色复核夜间目标，排除码头阴影、带发光点的水草和碎浪。"""
    if candidate.is_gold:
        return True
    box = candidate.box
    x, y = box.x-offset.x, box.y-offset.y
    w, h = box.w, box.h
    x0, y0 = max(0, x-10), max(0, y-10)
    patch = hsv[y0:y+h+10, x0:x+w+10]
    ring = np.ones(patch.shape[:2], bool)
    ring[y-y0:y-y0+h, x-x0:x-x0+w] = False
    if ring.sum() < 64:
        return False
    inner = hsv[y:y+h, x:x+w]
    dark = _shadow_core(inner, candidate)
    hue, sat, value = np.median(dark, axis=0)
    around = patch[ring]
    bg_h, bg_s, bg_v = np.median(around, axis=0)
    # 强蓝夜海的鱼影通常比周围水面偏蓝且略褪色。水草间隙、横向浪谷
    # 保留草地偏绿的色相，码头立柱则比水面灰得多。
    if bg_h < 95 or hue < bg_h-1 or sat < bg_s-73:
        return False
    support = ((around[:,0] >= 95) & (around[:,0] <= 115)
               & (around[:,1] >= 190) & (around[:,2] > value+5))
    if support.mean() < .52:
        return False
    if hue < bg_h+1.5 and (np.std(around[:,2]) > 5.5 or np.std(around[:,0]) > 1.8):
        return False
    return bg_v-value >= max(6., bg_v*.054)


class FishShadowDetector:
    """结合防反光主海色平滑分割与实心黑鱼影/金边双核验证的实机鱼影检测器。"""

    def __init__(self, config: FishShadowConfig, project_root: Path | None = None) -> None:
        self.config = config
        self._project_root = project_root
        self._onnx: ONNXYOLODetector | None = None
        self._last_frame: Frame | None = None
        self._last_coast: CoastlineObservation | None = None
        self._last_coast_has_cyan = False
        self._last_nav_frame: Frame | None = None
        self._last_nav_coast: CoastlineObservation | None = None
        self.sample_hook = None
        self._model_previous = None
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        if not self.config.onnx_model_path:
            return
        model_path = resolve_project_path(self.config.onnx_model_path, self._project_root)
        if not model_path.exists():
            logger.warning("配置的 ONNX 模型不存在: %s，将使用传统 CV 鱼影识别", model_path)
            return
        try:
            self._onnx = ONNXYOLODetector(model_path, conf_threshold=self.config.onnx_conf_threshold)
        except Exception as exc:
            logger.warning("ONNX 模型初始化失败 (%s)，回退至传统 CV 鱼影识别", exc)
            self._onnx = None

    def _expand_navigation_waves(
        self,
        crop: np.ndarray,
        water: np.ndarray,
        full_size: tuple[int, int],
        offset: PixelRect,
    ) -> np.ndarray:
        """仅用于导航测距：将已确认海面连通的近岸高亮蓝浪并入水域，消除把脚边浪带当陆地而反复按 W 往前凑的问题。
        严格要求高蓝绿差 (B-G>=16, H>=94)，绝不吞入可站立的青绿焦散浅滩、湿沙滩或草地。
        """
        h, w = crop.shape[:2]
        if cv2.countNonZero(water) < int(h * w * 0.04):
            return water
        fw, fh = full_size
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        b, g, r = cv2.split(crop.astype(np.int16))
        visible = np.ones((h, w), bool)
        visible[: max(0, round(0.34 * fh) - offset.y), : max(0, round(0.24 * fw) - offset.x)] = False
        if len(self.config.exclude_player_box) == 4:
            p = NormalizedROI(*self.config.exclude_player_box).to_pixels(fw, fh)
            visible[
                max(0, p.y - offset.y) : max(0, p.y2 - offset.y),
                max(0, p.x - offset.x) : max(0, p.x2 - offset.x),
            ] = False
        waves = (
            visible
            & (hue >= 94)
            & (hue <= 108)
            & (sat >= 176)
            & (val >= 95)
            & (val <= 242)
            & ((b - g) >= 16)
            & ((g - r) >= 45)
        )
        wave_band = (waves & (cv2.blur(waves.astype(np.float32), (25, 17)) > 0.45)).astype(np.uint8) * 255
        if not cv2.countNonZero(wave_band):
            return water
        merged = cv2.morphologyEx(
            cv2.bitwise_or(water, wave_band),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 15)),
        )
        merged[~visible] = 0
        near_seed = cv2.dilate(water, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
        num, labels, _, _ = cv2.connectedComponentsWithStats(merged)
        out = water.copy()
        for j in range(1, num):
            comp = labels == j
            if np.any(comp & near_seed):
                out[comp] = 255
        out[~visible] = 0
        return out

    def extract_coastline(self, frame: Frame) -> CoastlineObservation:
        """从主视野提取海面分布与海岸线几何倾角（自动 960px 归一化），供海岸线寻路使用。"""
        if frame is self._last_nav_frame and self._last_nav_coast is not None and self._last_nav_coast.water_ratio >= .06:
            return self._last_nav_coast
        work_frame = frame
        if frame.width > 1100:
            work_w = 960
            work_h = max(64, int(round(frame.height * (work_w / float(frame.width)))))
            work_frame = Frame(
                image=cv2.resize(frame.image, (work_w, work_h), interpolation=cv2.INTER_AREA),
                timestamp=frame.timestamp,
                frame_id=frame.frame_id,
                source=frame.source,
            )

        crop, offset = crop_normalized(work_frame, self.config.roi)
        if crop.size == 0:
            return CoastlineObservation(False, 0.0, (0.5, 0.5), 0.5, 0.0, coast_fitted=False)

        # 寻鱼允许补齐青色浅滩内的鱼身。沿岸测距沿用 1.2.2 的水色条件，
        # 不能把寻鱼补全的浅滩算成深水。没有青色候选时仍可直接复用同帧掩码。
        if (frame is self._last_frame and not self._last_coast_has_cyan
                and self._last_coast is not None and self._last_coast.water_mask is not None):
            base_water = self._last_coast.water_mask
        else:
            base_water, _ = segment_smooth_water(crop, self.config, (work_frame.width, work_frame.height),
                                                 offset, fish_cyan=False)
        nav_water = self._expand_navigation_waves(crop, base_water, (work_frame.width, work_frame.height), offset)
        nav_water = _exclude_snow_bank(work_frame, nav_water, offset)
        obs = self._coast_geometry(nav_water, offset, work_frame)
        if obs.has_water and obs.water_ratio >= 0.06:
            self._last_nav_frame = frame
            self._last_nav_coast = obs
            return obs

        # 导航时可看更低的窄水带，但使用与寻鱼一致的陆地排除条件。
        nav_roi = NormalizedROI(0.04, 0.085, 0.92, 0.72)
        ncrop, noff = crop_normalized(work_frame, nav_roi)
        shallow, _ = segment_smooth_water(
            ncrop, self.config, (work_frame.width, work_frame.height), noff, navigation=True)
        fallback = self._coast_geometry(_exclude_snow_bank(work_frame, shallow, noff), noff, work_frame)
        res_obs = fallback if fallback.water_ratio > obs.water_ratio else obs
        self._last_nav_frame = frame
        self._last_nav_coast = res_obs
        return res_obs

    @staticmethod
    def _coast_geometry(water: np.ndarray, offset: PixelRect, work_frame: Frame) -> CoastlineObservation:
        h, w = water.shape[:2]
        water_px = int(cv2.countNonZero(water))
        ratio = water_px / float(max(1, h * w))
        if ratio < 0.04:
            return CoastlineObservation(
                False, ratio, (0.5, 0.5), 0.5, 0.0, water_mask=water, roi_offset=offset, coast_fitted=False
            )

        m = cv2.moments(water, binaryImage=True)
        cx_norm = (offset.x + (m["m10"] / max(1e-5, m["m00"]))) / float(max(1, work_frame.width))
        cy_norm = (offset.y + (m["m01"] / max(1e-5, m["m00"]))) / float(max(1, work_frame.height))

        xs_sample: list[float] = []
        ys_sample: list[float] = []
        step = max(4, w // 48)
        left, middle, right = [], [], []
        for col in range(0, w, step):
            col_ys = np.flatnonzero(water[:, col])
            if col_ys.size <= 8:
                continue
            y_bot = int(col_ys[-1])
            x = (offset.x + col) / work_frame.width
            y = (offset.y + y_bot) / work_frame.height
            # 弯岸处，屏幕两边的近水会把直线拟合拉到人物脚下。
            # 在人物遮罩上方直接测中心距离，两侧各取一段用于沿行进方向预判。
            if .425 < x < .575:
                if y < .415 and y_bot < h - 4:
                    middle.append(y)
                continue
            if .24 <= x <= .40:
                left.append(y)
            elif .60 <= x <= .76:
                right.append(y)
            if y_bot < h - 4:
                xs_sample.append(float(col))
                ys_sample.append(float(y_bot))

        slope_deg = 0.0
        coast_fitted = False
        coast_y_norm = (offset.y + h)/work_frame.height if ratio > .55 else cy_norm
        if len(xs_sample) >= 5:
            vx, vy = np.array(xs_sample), np.array(ys_sample)
            a, b = np.polyfit(vx, vy, 1)
            # 过滤礁石、草地突起产生的局部离群点。只有一侧可见时不向屏幕外推算距离。
            keep = np.abs(vy - (a*vx + b)) < h*.105
            if np.count_nonzero(keep) >= 6:
                vx, vy = vx[keep], vy[keep]
                a, b = np.polyfit(vx, vy, 1)
            slope_deg = math.degrees(math.atan(float(a)))
            center_y_local = float(a * np.clip(w/2, vx.min(), vx.max()) + b)
            coast_y_norm = (offset.y + center_y_local) / float(max(1, work_frame.height))
            coast_fitted = True

        # 中央至少四列同时看到较远的岸线，单列浪花缺口不改变距离。
        if len(middle) >= 4 and np.ptp(middle) < .10:
            coast_y_norm = min(coast_y_norm, float(np.median(middle)))
            coast_fitted = True

        return CoastlineObservation(
            has_water=True,
            water_ratio=round(ratio, 4),
            water_center_norm=(round(cx_norm, 3), round(cy_norm, 3)),
            coast_y_center_norm=round(float(np.clip(coast_y_norm, 0.0, 1.0)), 3),
            coast_slope_deg=round(slope_deg, 2),
            water_mask=water,
            roi_offset=offset,
            coast_y_left=round(float(np.median(left)), 3) if len(left) >= 3 else None,
            coast_y_right=round(float(np.median(right)), 3) if len(right) >= 3 else None,
            coast_fitted=coast_fitted,
        )

    @staticmethod
    def _shoals(hsv: np.ndarray, water: np.ndarray, offset: PixelRect,
                med_v: int, local_v: np.ndarray,
                med_h: int = 98, med_s: int = 180, *, pond=False) -> list[FishShadowCandidate]:
        """群鱼由多个窄小暗影组成。分别验证每条，再按邻近关系聚合，避免放宽普通鱼面积门限。"""
        h, s, v = cv2.split(hsv)
        # 用防浪花污染的局部基准 local_v 封顶，避免夜海高亮青白浪花把 bg 拉高后将浪间空水误判成群鱼
        bg = cv2.blur(np.minimum(v, cv2.add(local_v, 8)), (39, 39))
        if 80 <= med_h <= 120 and med_s >= 120:
            hue_ok = (h >= 92) & (h <= 114)
            s_lo = 142
        else:
            dh = np.abs(h.astype(np.int16) - med_h)
            hue_ok = np.minimum(dh, 180 - dh) <= 28
            s_lo = max(24, min(142, med_s - 45))
        dark = ((water > 0) & hue_ok & (s > s_lo)
                & (cv2.subtract(local_v, v) >= 7) & (cv2.subtract(bg, v) >= 10))
        # 暗水中小鱼与水面的亮度差可能只有 6~10。仅给偏蓝且成群的独立鱼身补色差。
        dim_school = 81 <= med_h <= 106 and 32 <= med_v <= 129 and med_s >= 145
        if dim_school:
            richer = (s >= med_s+13) if pond else False
            dark |= ((water > 0) & (h >= med_h+4) & (h <= 115) & (s >= 148)
                     & ((cv2.subtract(local_v, v) >= 6) | (richer & (v <= med_v+3))))
        elif pond and 55 <= med_h <= 80:
            dark |= (water > 0) & (sunlit_body(hsv, med_v, med_s) > 0)
        if (med_h >= 135 or med_h <= 18) and med_s < 115 and med_v < 155:
            # 晚霞下鱼群仍然偏青，只接受明显暗于周围的青色轮廓，不聚合暖色浪谷。
            if med_h >= 135:
                # 紫色海面的浪谷与偏紫鱼身同色，仍需更强的青色对比。
                dark = ((water > 0) & (h >= 78) & (h <= 115) & (s >= 26) & (s < 132)
                        & (cv2.subtract(local_v, v) >= 21) & (cv2.subtract(bg, v) >= 16))
            else:
                dark = ((water > 0) & dusk_body(hsv)
                        & (cv2.subtract(local_v, v) >= 15) & (cv2.subtract(bg, v) >= 12))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        valid = [j for j, (x, y, w, ht, area) in enumerate(stats) if j and 10 <= area <= 290
                 and 3 <= w <= 26 and 3 <= ht <= 38 and max(w, ht) >= min(w, ht) * 0.4]
        found = []
        # 半径 58 的相邻小鱼只可能出现在本格或相邻八格，避免全图逐对比距离。
        cells = {}
        points = centers.tolist()
        for j in valid:
            x, y = points[j]
            cells.setdefault((int(x//58), int(y//58)), []).append(j)
        grouped = set()
        for j in valid:
            x, y = points[j]
            cx, cy = int(x//58), int(y//58)
            if j in grouped:
                continue
            nearby = [q for a in range(cx-1, cx+2) for b in range(cy-1, cy+2)
                      for q in cells.get((a, b), ()) if math.dist(points[j], points[q]) < 58]
            if len(nearby) < 2:
                continue
            group = stats[nearby]
            # 水面反光有时将鱼群遮到只剩两条。此时要求两个独立且足够深的鱼影。
            pair = len(nearby) == 2
            if pair and (min(group[:, 4]) < 36 or np.linalg.norm(centers[nearby[0]] - centers[nearby[1]]) < 16):
                continue
            x, y = group[:, :2].min(axis=0)
            x2, y2 = (group[:, :2]+group[:, 2:4]).max(axis=0)
            w, ht = x2-x, y2-y
            if not (22 <= w <= 96 and (8 if pair else 12) <= ht <= 64 and 60 <= group[:,4].sum() < .55*w*ht):
                continue
            if x < 10 or y < 9 or x2+10 >= v.shape[1] or y2+10 >= v.shape[0]:
                continue
            ring = np.s_[y-9:y2+9, x-10:x2+10]
            if np.mean(water[ring]) < 245 or np.std(v[ring]) > 25:
                continue
            core = v[y:y2,x:x2][dark[y:y2,x:x2]]
            if core.size < 16:
                continue
            ring_lv = float(np.median(local_v[ring]))
            core_drop = ring_lv - float(np.percentile(core, 15))
            req_drop = max(13.5, (21.0 if pair else 14.5) * min(1.0, max(0.85, ring_lv / 135.0)))
            if core_drop < req_drop:
                if not dim_school or pair or len(nearby) > 10:
                    continue
                # 仅允许至少三个独立、相近的小鱼身通过弱对比补检。拒绝长条、浪谷和过密噪点。
                shapes = group[:, 2:4]
                compact = ((shapes.max(axis=1) <= 4*shapes.min(axis=1))
                           & (group[:, 4] >= 13) & (group[:, 4] <= 185))
                if compact.sum() < 3 or np.std(v[ring]) > 10:
                    continue
                pixels = hsv[y:y2, x:x2][np.isin(labels[y:y2, x:x2], np.asarray(nearby)[compact])]
                ch, cs, cv = np.median(pixels, axis=0)
                bh, bs, bv = np.median(hsv[ring].reshape(-1, 3), axis=0)
                if (ch < bh+4 or (bv-cv < 6 and not (pond and cs-bs >= 15 and cv <= bv+3))
                        or pixels[:, 0].std() > 4 or pixels[:, 2].std() > 9):
                    continue
            # 排除被高亮青白浪花网格包裹的空水孔洞（真鱼群即便紧贴浪缘，其暗核压降也远大于浪花空隙）
            foam_ratio = float(np.mean(v[ring] > cv2.add(local_v[ring], 14)))
            if foam_ratio > 0.28 or (foam_ratio > 0.14 and core_drop < 20.0):
                continue
            box = PixelRect(int(x+offset.x), int(y+offset.y), int(w), int(ht))
            if all(np.linalg.norm(np.subtract(f.center, box.center)) > 65 for f in found):
                found.append(FishShadowCandidate(box, .82, False, float(group[:,4].sum()/v.size), "shoal"))
                grouped.update(nearby)
        return found

    def _detect_with_onnx(self, crop: np.ndarray, offset: PixelRect) -> list[FishShadowCandidate]:
        assert self._onnx is not None
        raw = self._onnx.detect(crop)
        roi_area = max(1, crop.shape[0] * crop.shape[1])
        gold_ids = set(self.config.onnx_gold_class_ids)
        candidates: list[FishShadowCandidate] = []
        for local_box, cid, conf in raw:
            g_box = PixelRect(offset.x + local_box.x, offset.y + local_box.y, local_box.w, local_box.h)
            is_gold = cid in gold_ids
            candidates.append(
                FishShadowCandidate(
                    box=g_box,
                    confidence=conf,
                    is_gold=is_gold,
                    area_ratio=g_box.area / float(roi_area),
                    label="gold_fish" if is_gold else "fish_shadow",
                )
            )
        return candidates

    def _model_fallback(self, frame, crop, offset, water, *, river, farm, walking):
        """只有连续两帧同一目标且通过原水面、人物、投影和隔堤检查才补充。"""
        previous, self._model_previous = self._model_previous, None
        if water is None or not cv2.countNonZero(water):
            return []
        try:
            boxes = self._detect_with_onnx(crop, offset)
        except Exception as exc:
            logger.warning("ONNX 推理失败，本次会话仅使用 OpenCV。%s", exc)
            self._onnx = None
            return []
        size = frame.width, frame.height
        visible = _sea_visible(water.shape, size, offset, self.config)
        valid = []
        for candidate in boxes:
            b = candidate.box
            x, y = b.x-offset.x, b.y-offset.y
            if (not .00015 <= candidate.area_ratio <= .04 or min(x, y, offset.w-x-b.w, offset.h-y-b.h) < 6
                    or not visible[y:y+b.h, x:x+b.w].all()
                    or (water[y-6:y+b.h+6, x-6:x+b.w+6] > 0).mean() < .80):
                continue
            if _attached_to_scenery(frame.image, candidate, coastal=not (farm or river)):
                continue
            if farm or river:
                if not PondView(frame.image).clear(candidate.center, walking=walking):
                    continue
            valid.append(candidate)
        key = (size, farm, river, walking)
        self._model_previous = (key, frame.timestamp, valid)
        if not previous or previous[0] != key or not 0 < frame.timestamp-previous[1] <= .5:
            return []
        return [f for f in valid if any(f.is_gold == p.is_gold and math.dist(f.center, p.center) < .045*frame.height
                                        for p in previous[2])]

    def _detect_with_cv(
        self,
        crop: np.ndarray,
        hsv: np.ndarray,
        offset: PixelRect,
        full_size: tuple[int, int],
        river: bool = False,
        *, pond: tuple[np.ndarray, np.ndarray] | None = None,
        walking: bool = False,
    ) -> tuple[list[FishShadowCandidate], np.ndarray | None]:
        h, w = crop.shape[:2]
        if h < 16 or w < 16:
            return [], None

        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        water_mask: np.ndarray | None = None
        pure_sea: np.ndarray | None = None
        inner_water: np.ndarray | None = None
        if river or pond is not None or self.config.use_water_mask:
            if walking and pond is not None:
                # 行走帧已有池水分割，复用同一份测光，避免再做一次海岸分割。
                water_mask, pure_sea = pond
            elif river:
                water_mask, pure_sea = segment_river(hsv, full_size, offset, self.config)
            else:
                water_mask, pure_sea = segment_smooth_water(crop, self.config, full_size, offset, hsv=hsv)
                if pond is not None:
                    # 在海鱼的局部测光、明暗适配和鱼群检测之前补入淡水区。
                    water_mask |= pond[0]
                    pure_sea |= pond[1]
            if cv2.countNonZero(water_mask) < int(h * w * (.015 if river else .05)) or cv2.countNonZero(pure_sea) < 250:
                # 画面里没有足够的光滑海面 -> 直接判定无鱼影，立刻交给海岸线寻路找海面！
                return [], water_mask
            inner_water = cv2.erode(water_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            if cv2.countNonZero(inner_water) < 300:
                return [], water_mask

        gold_mask = cv2.inRange(hsv, tuple(self.config.gold_hsv.lower), tuple(self.config.gold_hsv.upper))

        v_work = V.copy()
        night_blue = False
        dim = False
        med_v = self.config.dark_v_max
        med_h = 98
        med_s = 180
        local_v: np.ndarray | None = None
        if inner_water is not None and water_mask is not None and pure_sea is not None:
            sea_sel = (pure_sea > 0) & (inner_water > 0)
            sea_vals = V[sea_sel]
            if sea_vals.size < 180:
                return [], water_mask
            med_v = int(np.median(sea_vals))
            med_h = int(np.median(H[sea_sel]))
            med_s = int(np.median(S[sea_sel]))
            # 根据海面测光选择暗水阈值，不依赖系统时间。
            night_blue = 95 <= med_h <= 108 and med_s >= 228 and med_v <= 162
            dim = med_v <= 90 and 84 <= med_h <= 124
            if med_v < 32:
                return [], water_mask
            # 粉红/暖橙晚霞波纹海面本身存在明暗浪纹（波谷振幅约 15~28），提高暗核门限并关闭小点群鱼聚合，杜绝浪纹误抛
            is_warm_rippled_sea = not (52 <= med_h <= 134)
            # 远处海面天然比近岸亮，按当前时段海色自适应剔除低饱和白浪与高亮度青白浪花带，真实拟合局部海面亮度
            clean_s_min = max(28 if is_warm_rippled_sea else 42, min(150, med_s - 34))
            if is_warm_rippled_sea:
                clean_v_max = min(232, med_v + 32)
                clean_sea = ((pure_sea > 0) & (inner_water > 0) & (S >= clean_s_min) & (V <= clean_v_max)).astype(np.float32)
            else:
                gray_cv = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gm1 = cv2.boxFilter(gray_cv, cv2.CV_32F, (11, 11))
                gm2 = cv2.boxFilter(gray_cv * gray_cv, cv2.CV_32F, (11, 11))
                cv_lstd = np.sqrt(np.maximum(0.0, gm2 - gm1 * gm1))
                v_f32 = V.astype(np.float32)
                vm1_25 = cv2.boxFilter(v_f32, cv2.CV_32F, (25, 25))
                vm2_25 = cv2.boxFilter(v_f32 * v_f32, cv2.CV_32F, (25, 25))
                v_std25 = np.sqrt(np.maximum(0.0, vm2_25 - vm1_25 * vm1_25))
                # 普通海面 (<= med_v+16 且平滑) 或高饱和超平滑远海 (<= med_v+38 且 25x25 极平滑、非褪色浪花)
                normal_sea = (V <= min(232, med_v + 16)) & (cv_lstd <= 3.8)
                bright_offshore = (
                    (V <= min(232, med_v + 38))
                    & (v_std25 <= 2.0)
                    & (S >= max(clean_s_min, med_s - 10))
                )
                clean_sea = (
                    (pure_sea > 0)
                    & (inner_water > 0)
                    & (S >= clean_s_min)
                    & (normal_sea | bright_offshore)
                ).astype(np.float32)
            density = cv2.blur(clean_sea, (65, 65))
            mean = cv2.blur(clean_sea * V, (65, 65)) / np.maximum(density, 0.001)
            lv_hi = min(230, med_v + 38)
            local_v = np.where(density > 0.14, np.clip(mean, max(30, med_v - 24), lv_hi), med_v).astype(np.uint8)
            # 相对于局部海面基准判定高光反光，避免把阴天/黄昏低饱和海面误当反光抹平
            glare_s_cap = max(24 if is_warm_rippled_sea else 32, min(148, med_s - 36))
            glare = (V > cv2.add(local_v, 14)) | (S < glare_s_cap)
            v_work[water_mask == 0] = med_v
            v_work[glare | (gold_mask > 0)] = local_v[glare | (gold_mask > 0)]
            # 暗夜深海 (local_v≈55~108) 与明亮海面 (local_v≈155+) 按局部亮度自适应缩放暗度门限
            eff_delta = np.clip(
                np.rint(local_v.astype(np.float32) * (float(self.config.dark_contrast_delta) / 136.0)),
                6,
                18,
            ).astype(np.uint8)
            if night_blue or dim:
                # 夜间微弱鱼影只在平稳水域放宽阈值。浪花边缘保留原阈值。
                stable = (v_std25 < 6.) & (density > .50)
                eff_delta[stable] = np.maximum(4, eff_delta[stable].astype(np.int16)-3)
            if is_warm_rippled_sea:
                eff_delta = np.maximum(eff_delta, 24).astype(np.uint8)
            abs_v_cap = cv2.subtract(local_v, eff_delta)
        else:
            is_warm_rippled_sea = False
            eff_delta = np.full_like(V, self.config.dark_contrast_delta, dtype=np.uint8)
            abs_v_cap = np.full_like(V, self.config.dark_v_max, dtype=np.uint8)

        ksize = max(75, (min(h, w) // 4) | 1)
        if pond is not None and min(h, w) >= 128:
            # 这里只需水面大尺度的背景亮度，鱼身、暗核和鱼群轮廓仍按原有分辨率判断。
            coarse = cv2.resize(v_work, (w//4, h//4), interpolation=cv2.INTER_AREA)
            kernel = max(3, round(ksize/4) | 1)
            smooth = cv2.GaussianBlur(coarse, (kernel, kernel), .15*ksize/4)
            bg_v = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            bg_v = cv2.GaussianBlur(v_work, (ksize, ksize), 0)
        contrast = cv2.subtract(bg_v, V)

        # 实心黑鱼影判据：相对局部暗 >= eff_delta、绝对亮度 <= local_v - eff_delta、色相/饱和度跟随当前时段海面（支持0/179环形晚霞色相）
        if river:
            hue_ok = (H >= 72) & (H <= 115)
            fish_s_lo = max(75, min(140, med_s-55))
        elif 80 <= med_h <= 120 and med_s >= 120:
            hue_ok = (H >= 84) & (H <= 115)
            fish_s_lo = 140
        else:
            dh = np.abs(H.astype(np.int16) - med_h)
            hue_ok = np.minimum(dh, 180 - dh) <= 34
            fish_s_lo = max(24, min(140, med_s - 48))
        dark_cond = (
            (contrast >= eff_delta)
            & (V <= abs_v_cap)
            & hue_ok
            & (S >= fish_s_lo)
        )
        twilight = (med_h >= 135 or med_h <= 18) and med_s < 115 and med_v < 155
        if twilight and local_v is not None:
            if med_h >= 135:
                dark_cond |= ((H >= 78) & (H <= 115) & (S >= 26) & (S < 132)
                              & (contrast >= 18) & (V <= cv2.subtract(local_v, 18)))
            else:
                dark_cond |= dusk_body(hsv) & (contrast >= 14) & (V <= cv2.subtract(local_v, 15))
        if night_blue:
            body = _night_body(hsv, local_v)
            dark_cond |= body & (contrast >= 3) & (v_std25 < 14)
        if inner_water is not None:
            # 允许靠近浅滩礁草边缘 9px 以外的纯水区鱼影（避免 15px 过度腐蚀切掉近岸鱼尾）
            fish_water = cv2.erode(water_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            dark_cond &= fish_water > 0

        dark_mask = dark_cond.astype(np.uint8) * 255
        # 先 3x3 轻度去单点水纹噪点（保留 6~8px 宽的竖向游动鱼身！），再 7x7 闭运算连接被水波切断的鱼头与鱼尾
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = float(max(1, h * w))
        min_ratio = min(self.config.min_area_ratio, 0.00014)
        candidates: list[FishShadowCandidate] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_ratio = area / roi_area
            if area < 48.0 or area_ratio < min_ratio or area_ratio > self.config.max_area_ratio:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            # 旋转对称尺寸门限：兼容横向鱼影 (22x9) 与正对/背对岸边竖向游动的窄鱼影 (6x22)
            if min(bw, bh) < 5 or max(bw, bh) < 11:
                continue
            aspect = max(bw, bh) / float(max(1, min(bw, bh)))
            if aspect > 4.5:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / max(1.0, hull_area)
            if solidity < 0.43:
                continue

            foam_ratio = 0.0
            ring_sea_med: float | None = None
            if water_mask is not None:
                check_pad = 8
                cx1, cy1 = max(0, bx - check_pad), max(0, by - check_pad)
                cx2, cy2 = min(w, bx + bw + check_pad), min(h, by + bh + check_pad)
                surround = cv2.countNonZero(water_mask[cy1:cy2, cx1:cx2]) / float(max(1, (cx2 - cx1) * (cy2 - cy1)))
                # 极清澈且无浪花的深色大鱼贴近人物遮罩或浅水发光带时，放宽周围水域占比下限（仍须通过暗核与场景校验）
                if surround < 0.72:
                    continue
                if surround < 0.86:
                    if local_v is None:
                        continue
                    _fp = (V[cy1:cy2, cx1:cx2] > cv2.add(local_v[cy1:cy2, cx1:cx2], 14)) & (gold_mask[cy1:cy2, cx1:cx2] == 0)
                    _vals = V[by : by + bh, bx : bx + bw][dark_mask[by : by + bh, bx : bx + bw] > 0]
                    _lv = float(local_v[by + bh // 2, bx + bw // 2])
                    if float(np.count_nonzero(_fp)) / float(max(1, _fp.size)) >= 0.08 or _vals.size < 24 or (_lv - float(np.percentile(_vals, 15))) < 28.0:
                        continue
                ring_sea_mask = (water_mask[cy1:cy2, cx1:cx2] > 0) & (dark_mask[cy1:cy2, cx1:cx2] == 0)
                if int(np.count_nonzero(ring_sea_mask)) >= 20:
                    ring_sea_med = float(np.median(V[cy1:cy2, cx1:cx2][ring_sea_mask]))
                # 排除大白浪/亮青浪花夹缝中的深蓝波谷伪影（真鱼影外围是平滑蓝海或金环，不会被高亮浪脊包夹）
                if local_v is not None:
                    foam_patch = (V[cy1:cy2, cx1:cx2] > cv2.add(local_v[cy1:cy2, cx1:cx2], 14)) & (gold_mask[cy1:cy2, cx1:cx2] == 0)
                    foam_ratio = float(np.count_nonzero(foam_patch)) / float(max(1, foam_patch.size))
                    if foam_ratio > 0.24:
                        continue

            # 实心暗核校验：排除焦散花纹、浅暗波纹与近岸整片暗水洼（同时约束相对局部海面基准与紧邻外环海面亮度）
            sub_dark_bool = dark_mask[by : by + bh, bx : bx + bw] > 0
            vals = V[by : by + bh, bx : bx + bw][sub_dark_bool]
            if vals.size < 24:
                continue
            p15 = float(np.percentile(vals, 15))
            baseline = float(local_v[by + bh // 2, bx + bw // 2]) if local_v is not None else float(med_v)
            eff_base = min(baseline, ring_sea_med) if ring_sea_med is not None else baseline
            eff_core_delta = max(11.0, min(float(self.config.core_dark_delta), eff_base * (float(self.config.core_dark_delta) / 135.0)))
            if (night_blue or dim) and foam_ratio < .06 and v_std25[by+bh//2, bx+bw//2] < 10:
                # 大鱼占了测光窗口的一部分，均值会被鱼身拉低。仅当外环平稳且
                # 两个亮度估计接近时，采用不包含鱼身的外环中位数。
                if ring_sea_med is not None and 0 < ring_sea_med-baseline <= 4:
                    eff_base = ring_sea_med
                eff_core_delta = max(6., min(eff_core_delta, eff_base*.062))
            if is_warm_rippled_sea:
                # 晚霞照成褐色的水里，暗青色鱼身与暖色浪谷可用色相区分。
                cool = False
                if twilight:
                    color = hsv[by:by+bh, bx:bx+bw]
                    if med_h >= 135:
                        hues = color[:, :, 0][sub_dark_bool]
                        cool = np.mean((hues >= 78) & (hues <= 115)) > .8
                    else:
                        cool = np.mean(dusk_body(color)[sub_dark_bool]) > .72
                eff_core_delta = max(eff_core_delta, 18. if cool else 36.)
            if local_v is not None:
                if p15 > eff_base - eff_core_delta:
                    continue
                if foam_ratio > 0.14 and (eff_base - p15) < 22.0:
                    continue
            if float(np.std(vals)) > 17.5:
                continue

            # 检测鱼影外扩环形带是否具有金色稀有光晕
            pad = max(6, int(min(bw, bh) * 0.35))
            x1 = max(0, bx - pad)
            y1 = max(0, by - pad)
            x2 = min(w, bx + bw + pad)
            y2 = min(h, by + bh + pad)
            sub_dark = dark_mask[y1:y2, x1:x2]
            sub_gold = gold_mask[y1:y2, x1:x2]
            ring = cv2.subtract(cv2.dilate(sub_dark, np.ones((pad | 1, pad | 1), np.uint8)), sub_dark)
            ring_pixels = int(cv2.countNonZero(ring))
            gold_hits = int(cv2.countNonZero(cv2.bitwise_and(sub_gold, ring)))
            gold_ratio = gold_hits / float(max(1, ring_pixels))
            is_gold = gold_ratio >= self.config.gold_ring_ratio_threshold

            core_drop = max(0.0, baseline - p15) if water_mask is not None else float(cv2.mean(contrast[by : by + bh, bx : bx + bw])[0])
            conf = min(1.0, 0.42 + (core_drop / 45.0) * 0.40 + (0.18 if is_gold else 0.0))

            global_box = PixelRect(offset.x + bx, offset.y + by, bw, bh)
            candidates.append(
                FishShadowCandidate(
                    box=global_box,
                    confidence=round(conf, 3),
                    is_gold=is_gold,
                    area_ratio=round(area_ratio, 5),
                    label="gold_fish" if is_gold else "fish_shadow",
                )
            )

        # 若多条紧邻的小单鱼直接检出（如清晰鱼群），自动聚合成单个 shoal 目标以稳定瞄准鱼群中心
        small_idx = [i for i, c in enumerate(candidates) if not c.is_gold and c.label != "shoal" and c.area_ratio < 0.0022]
        # 密集鱼群交给下方的局部检测。传递合并会把横跨池塘的鱼连成一条。
        if len(small_idx) >= 8:
            small_idx = []
        used_small: set[int] = set()
        merged_clusters: list[FishShadowCandidate] = []
        for i in small_idx:
            if i in used_small:
                continue
            cluster = [j for j in small_idx if j not in used_small and math.dist(candidates[i].center, candidates[j].center) <= 58]
            if len(cluster) >= 2:
                # 闭包扩展同一鱼群内的相邻小鱼
                changed = pond is None and not river
                while changed:
                    changed = False
                    for j in small_idx:
                        if j not in cluster and j not in used_small and any(math.dist(candidates[k].center, candidates[j].center) <= 48 for k in cluster):
                            cluster.append(j)
                            changed = True
                xs1 = min(candidates[k].box.x for k in cluster)
                ys1 = min(candidates[k].box.y for k in cluster)
                xs2 = max(candidates[k].box.x2 for k in cluster)
                ys2 = max(candidates[k].box.y2 for k in cluster)
                if xs2-xs1 > 112 or ys2-ys1 > 88:
                    continue
                used_small.update(cluster)
                total_ratio = round(sum(candidates[k].area_ratio for k in cluster), 5)
                merged_clusters.append(
                    FishShadowCandidate(
                        box=PixelRect(xs1, ys1, xs2 - xs1, ys2 - ys1),
                        confidence=0.83,
                        is_gold=False,
                        area_ratio=total_ratio,
                        label="shoal",
                    )
                )
        if used_small:
            candidates = [c for idx, c in enumerate(candidates) if idx not in used_small] + merged_clusters

        if inner_water is not None and local_v is not None and (not is_warm_rippled_sea or twilight):
            for group in self._shoals(hsv, inner_water, offset, med_v, local_v,
                                      med_h=med_h, med_s=med_s, pond=pond is not None):
                # _shoals 已验证至少 2 条独立小鱼构成鱼群；若其中有小单鱼碎片被主检测检出，统一替换为鱼群整体中心
                overlapping_small = [
                    c for c in candidates
                    if not c.is_gold and c.area_ratio < 0.0018 and math.dist(c.center, group.center) <= 58
                ]
                if overlapping_small:
                    candidates = [c for c in candidates if c not in overlapping_small]
                    candidates.append(group)
                elif all(math.dist(c.center, group.center) > 48 for c in candidates):
                    candidates.append(group)
        if night_blue:
            candidates = [c for c in candidates if _night_shadow_supported(c, hsv, offset)]
            # 波纹有时将一条大鱼分成“头”和“尾”，避免跟踪器一直等待第二条鱼。
            for j, cand in enumerate(candidates):
                if cand.label == "shoal":
                    x, y = cand.box.x-offset.x, cand.box.y-offset.y
                    patch = body[y:y+cand.box.h, x:x+cand.box.w].astype(np.uint8)
                    joined = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((4,4), np.uint8))
                    areas = cv2.connectedComponentsWithStats(joined)[2][1:, cv2.CC_STAT_AREA]
                    if areas.size and areas.max() >= 110 and areas.max() >= .83*areas.sum():
                        candidates[j] = replace(cand, label="fish_shadow")
                if candidates[j].label == "fish_shadow" and not candidates[j].is_gold and water_mask is not None and local_v is not None:
                    grown = _expand_night_box(candidates[j].box, offset, hsv, water_mask, local_v, med_h, med_s)
                    if grown != candidates[j].box:
                        candidates[j] = replace(candidates[j], box=grown)
        if (not river and pond is None and water_mask is not None and 82 <= med_h <= 103
                and 140 <= med_s < 228 and 132 <= med_v <= 225):
            visible = _sea_visible((h, w), full_size, offset, self.config)
            for fish in day_bodies(hsv, water_mask, offset, med_v):
                box = fish.box
                x, y = box.x-offset.x, box.y-offset.y
                if not visible[y:y+box.h, x:x+box.w].all():
                    continue
                # 浪线会把同一条鱼切成几小块。仅合并被完整鱼身覆盖的碎片，保留邻鱼。
                parts = [c for c in candidates if box.x-4 <= c.center[0] <= box.x2+4
                         and box.y-4 <= c.center[1] <= box.y2+4]
                if any(c.is_gold or (c.label == "shoal" and c.box.area > box.area*1.5) for c in parts):
                    continue
                if len(parts) == 1 and parts[0].label != "shoal" and parts[0].box.area >= .75*box.area:
                    continue
                candidates = [c for c in candidates if c not in parts]
                candidates.append(fish)
        if not river and pond is None and water_mask is not None and is_warm_rippled_sea:
            # 红褐海面上的青色鱼影有时与海水等亮，亮度差不足以给出暗核。
            visible = _sea_visible(hsv.shape[:2], full_size, offset, self.config)
            for b in sunset_bodies(hsv, pond=False):
                if not visible[b.y:b.y2, b.x:b.x2].all():
                    continue
                if (water_mask[b.y-8:b.y2+8,b.x-8:b.x2+8] > 0).mean() < .58:
                    continue
                box = PixelRect(b.x+offset.x, b.y+offset.y, b.w, b.h)
                if not any(math.dist(c.center, box.center) < 18 for c in candidates):
                    candidates.append(FishShadowCandidate(box, .87, False, box.area/water_mask.size, "sea_dusk"))
        if river and water_mask is not None:
            # 水纹和河底石块形成的一组弱暗点会随波光跳动，不能单靠位移确认为鱼群。
            green = pond_green(hsv) > 0
            def separate(c):
                if c.is_gold:
                    return True
                x, y, w, h = c.box.x-offset.x, c.box.y-offset.y, c.box.w, c.box.h
                patch = hsv[y:y+h,x:x+w]
                if not patch.size:
                    return False
                roi = np.s_[max(0,y-10):y+h+10, max(0,x-10):x+w+10]
                wet = green[roi]
                if wet.mean() > .35:
                    # 日照投影也通过海鱼暗度判断，须有独立青蓝鱼身才能保留。
                    bs, bv = np.median(hsv[roi][:, :, 1:][wet], axis=0)
                    return cv2.countNonZero(sunlit_body(patch, bv, bs)) >= max(35, w*h*.15)
                blue = cv2.inRange(patch,(103,193,20),(119,255,162))
                return (cv2.countNonZero(blue) >= max(43, w*h*.18)
                        or (c.label != "shoal" and c.confidence >= .66 and c.area_ratio >= .0005))
            candidates = [c for c in candidates if separate(c)]
            for fish in _river_bodies(hsv, water_mask, offset):
                if any(c.is_gold and math.dist(fish.center, c.center) < 22 for c in candidates):
                    continue
                candidates = [c for c in candidates if math.dist(fish.center, c.center) >= 22]
                candidates.append(fish)
        return candidates, water_mask

    def detect(self, frame: Frame, *, max_y_ratio: float = 1., patrol_sides: bool = False,
               river: bool = False, farm: bool = False, walking: bool = False) -> RecognitionResult:
        # 统一归一化到标准工作宽度 960px 运行视觉分割，保证 1080p / 2.5K / 4K 核尺度完全一致且提速 4~6 倍
        work_frame = frame
        inv_scale_x = 1.0
        inv_scale_y = 1.0
        if walking:
            farm = True
        if frame.width > (640 if walking else 1100):
            work_w = 640 if walking else 960
            work_h = max(64, int(round(frame.height * (work_w / float(frame.width)))))
            resized = cv2.resize(frame.image, (work_w, work_h),
                                 interpolation=cv2.INTER_LINEAR if walking else cv2.INTER_AREA)
            work_frame = Frame(image=resized, timestamp=frame.timestamp, frame_id=frame.frame_id, source=frame.source)
            inv_scale_x = frame.width / float(work_w)
            inv_scale_y = frame.height / float(work_h)

        # 走线时鱼在侧面，沿路游到人物左右时会越过普通抛竿搜索区的下沿。
        roi = [.02, .13, .96, .68] if walking else self.config.roi
        crop, offset = crop_normalized(work_frame, roi)
        if crop.size == 0:
            return RecognitionResult(hit=False, algorithm="FishShadowDetector")

        water_mask: np.ndarray | None = None
        size = work_frame.width, work_frame.height
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pond = segment_river(hsv, size, offset, self.config, walking=walking) if farm else None
        blue = []
        if pond is not None:
            pool = PondView(work_frame.image)

            def reachable(c, mask):
                x, y = c.center[0]/work_frame.width, c.center[1]/work_frame.height
                if walking:
                    # 观察阶段只验证鱼身和当地水面，转镜后仍须按真实岸线复核射程。
                    return (y <= max_y_ratio and .04 < x < .96
                            and _farm_fish(work_frame.image, c) and pool.clear(
                                c.center, walking=True, aiming=c.label == "river_bank"))
                if not (.22 < x < .79 and y <= max_y_ratio):
                    return False
                if y > .51:
                    # 低位鱼须在人物两侧，且鱼身下方仍有连续水面。
                    if abs(x-.5) < .105:
                        return False
                    left, top = c.box.x-offset.x, c.box.y2-offset.y
                    below = mask[top:top+13, left:left+c.box.w]
                    if below.shape[0] < 10 or cv2.countNonZero(below) < .82*below.size:
                        return False
                return _farm_fish(work_frame.image, c) and pool.clear(c.center)

            focus = (work_frame.width*.5-offset.x, work_frame.height*.36-offset.y)
            for c in _river_bodies(hsv, pond[0], offset, focus=focus, walking=walking):
                if reachable(c, pond[0]):
                    blue.append(c)
                    if len(blue) == _DENSE_FARM_TARGETS:
                        break
        # 已有足够多可抛的独立鱼身时，无需再把同一批鱼聚成群。
        # 如有金边线索则仍走原始分类，保留既有的用户筛选设置。
        dense = len(blue) >= 8 and self.config.filter_mode != FishTargetFilter.GOLD_ONLY
        if dense and self.config.filter_mode != FishTargetFilter.ALL:
            near_water = cv2.dilate(pond[0], np.ones((9, 9), np.uint8))
            dense = not cv2.countNonZero(cv2.inRange(hsv, tuple(self.config.gold_hsv.lower), tuple(self.config.gold_hsv.upper)) & near_water)
        if dense:
            candidates, water_mask = blue, pond[0]
        else:
            candidates, water_mask = self._detect_with_cv(crop, hsv, offset, size, river, pond=pond, walking=walking)
        if water_mask is not None:
            # 巡线的小图和池水掩码都不适用于沿海寻路，不能覆盖海岸缓存。
            if not farm and not river:
                obs_cached = self._coast_geometry(water_mask, offset, work_frame)
                self._last_frame = frame
                self._last_coast = obs_cached
                self._last_coast_has_cyan = bool(cv2.countNonZero(
                    cv2.inRange(hsv, (88, 130, 105), (90, 255, 255))))
            candidates = [c for c in candidates if not _attached_to_scenery(
                work_frame.image, c, coastal=not (farm or river))]
            if pond is not None and not dense:
                candidates = [c for c in candidates if reachable(c, water_mask)]
                # 同一位置若能分离出完整鱼身，优先瞄鱼身，避免水纹和池底投影
                # 拉偏暗斑框的中心。真正的鱼群仍保留整群，避免改锁其中一小块。
                for c in blue:
                    x, y = c.center
                    match = next((b for b in candidates if b.box.x-9 <= x <= b.box.x2+9
                                  and b.box.y-9 <= y <= b.box.y2+9), None)
                    if match and (match.is_gold or match.label == "river_blue"
                                  or (c.box.area < match.box.area*.50
                                      and not _pair_in_shadow(match, c, blue, hsv, offset))):
                        continue
                    if match:
                        candidates.remove(match)
                    candidates.append(c)
                if not walking and self.config.filter_mode != FishTargetFilter.GOLD_ONLY:
                    for fish in _night_pool_targets(hsv, offset, size, pool, max_y_ratio, pond[0]):
                        radius = 55 if fish.label == "shoal" else 22
                        near = [c for c in candidates if math.dist(fish.center, c.center) < radius]
                        if any(c.is_gold or c.label == "shoal" for c in near):
                            continue
                        if near and fish.label != "shoal":
                            continue
                        candidates = [c for c in candidates if c not in near or c.box.area > 1050]
                        candidates.append(fish)
                    # 亮度交界处常规分支可能只看见灰池中的一条蓝鱼。仅在其余
                    # 区域补足独立轮廓，已有金边、成群或其他优先目标时不追加。
                    if not candidates or (len(candidates) == 1 and candidates[0].label == "river_blue"
                                          and not candidates[0].is_gold):
                        for c, mask in _grey_pool_targets(hsv, offset, size, self.config):
                            if all(math.dist(c.center, p.center) > 17 for p in candidates) and reachable(c, mask):
                                candidates.append(c)
            if not dense and self.config.filter_mode != FishTargetFilter.GOLD_ONLY:
                fresh = farm or river
                visible = None
                for b in snow_bodies(crop, hsv, river=fresh):
                    if visible is None:
                        visible = _sea_visible(hsv.shape[:2], size, offset, self.config)
                    partial = False
                    if not visible[b.y:b.y2, b.x:b.x2].all():
                        if not fresh or len(self.config.exclude_player_box) != 4:
                            continue
                        player = NormalizedROI(*self.config.exclude_player_box).to_pixels(*size)
                        b = exposed_river_body(hsv, b, player.y-offset.y)
                        if b is None or not visible[b.y:b.y2, b.x:b.x2].all():
                            continue
                        partial = True
                    box = PixelRect(offset.x+b.x, offset.y+b.y, b.w, b.h)
                    fish = FishShadowCandidate(box, .88, False, box.area/water_mask.size,
                                               "river_blue" if fresh else "sea_snow")
                    wet = pond[0] if farm else water_mask
                    if (wet[b.y:b.y2, b.x:b.x2] > 0).mean() < .65:
                        continue
                    if fresh:
                        cx, cy = b.center
                        if not wet[cy, cx]:
                            continue
                        if partial:
                            # 局部框的下边仍是鱼身，不能把它当作背景测光。
                            view = pool if farm else PondView(work_frame.image)
                            if not view.clear(box.center, walking=walking):
                                continue
                        elif farm and not reachable(fish, wet):
                            continue
                    nearby = [c for c in candidates if c.box.x-4 <= fish.center[0] <= c.box.x2+4
                              and c.box.y-4 <= fish.center[1] <= c.box.y2+4]
                    if any(c.is_gold or c.label in ("shoal", "river_blue") for c in nearby):
                        continue
                    candidates = [c for c in candidates if c not in nearby]
                    candidates.append(fish)
        algo = "FishShadow(River)" if river else "FishShadow(AntiGlareCV)"

        if self._onnx is not None and not candidates:
            candidates = self._model_fallback(work_frame, crop, offset, water_mask, river=river,
                                              farm=farm, walking=walking)
            if candidates:
                algo = "FishShadow(CV+ONNX)"
        else:
            self._model_previous = None

        def _scale_rect(r: PixelRect) -> PixelRect:
            if inv_scale_x == 1.0 and inv_scale_y == 1.0:
                return r
            return PixelRect(
                int(round(r.x * inv_scale_x)),
                int(round(r.y * inv_scale_y)),
                max(1, int(round(r.w * inv_scale_x))),
                max(1, int(round(r.h * inv_scale_y))),
            ).clamp(frame.width, frame.height)

        if inv_scale_x != 1.0 or inv_scale_y != 1.0:
            candidates = [
                FishShadowCandidate(
                    box=_scale_rect(c.box),
                    confidence=c.confidence,
                    is_gold=c.is_gold,
                    area_ratio=c.area_ratio,
                    label=c.label,
                )
                for c in candidates
            ]
            offset = _scale_rect(offset)

        if self.config.filter_mode == FishTargetFilter.GOLD_ONLY:
            filtered = [c for c in candidates if c.is_gold]
        else:
            filtered = list(candidates)

        filtered = [c for c in filtered if c.center[1] <= frame.height*max_y_ratio]
        # 只在巡岸常规扫描无结果时复核侧下方，不扩大中央脚边的搜索区。
        if (patrol_sides and not farm and not river and not filtered and self.config.filter_mode != FishTargetFilter.GOLD_ONLY
                and water_mask is not None and cv2.countNonZero(water_mask) > .05*water_mask.size):
            side = side_shadow(work_frame.image, water_mask, obs_cached.roi_offset)
            if side is not None:
                candidate = FishShadowCandidate(side, .74, False, side.area / water_mask.size,
                                                "fish_shadow")
                if not _attached_to_scenery(work_frame.image, candidate):
                    extra = replace(candidate, box=_scale_rect(side))
                    candidates.append(extra)
                    filtered.append(extra)
        roi_cx, roi_cy = offset.center
        diag = max(1.0, float(np.hypot(offset.w, offset.h)))

        def _rank_key(cand: FishShadowCandidate) -> tuple[int, float]:
            gold_priority = 1 if (cand.is_gold and self.config.filter_mode != FishTargetFilter.ALL) else 0
            dist_norm = float(np.hypot(cand.center[0] - roi_cx, cand.center[1] - roi_cy)) / diag
            score = cand.confidence * 0.7 + (1.0 - dist_norm) * 0.3
            return (gold_priority, score)

        filtered.sort(key=_rank_key, reverse=True)

        overlays: list[OverlayBox] = [OverlayBox(offset, "Water ROI", (170, 140, 60), 1)]
        if water_mask is not None and cv2.countNonZero(water_mask) > 0:
            wx, wy, ww, wh = cv2.boundingRect(water_mask)
            wbox = PixelRect(
                int(round(offset.x + wx * inv_scale_x)),
                int(round(offset.y + wy * inv_scale_y)),
                max(1, int(round(ww * inv_scale_x))),
                max(1, int(round(wh * inv_scale_y))),
            ).clamp(frame.width, frame.height)
            overlays.append(OverlayBox(wbox, "Smooth Sea", (215, 195, 65), 1))

        for idx, cand in enumerate(candidates):
            if cand.is_gold:
                color = (0, 215, 255)
                tag = f"GOLD {cand.confidence:.2f}"
            else:
                color = (40, 255, 90) if (filtered and cand == filtered[0]) else (200, 180, 80)
                tag = f"FISH {cand.confidence:.2f}"
            thickness = 3 if (filtered and cand == filtered[0]) else 1
            overlays.append(OverlayBox(cand.box, f"{'*' if idx == 0 else ''}{tag}", color, thickness))

        if self.sample_hook and water_mask is not None and cv2.countNonZero(water_mask) > .06*water_mask.size:
            self.sample_hook(frame, "hit_"+filtered[0].label if filtered else "miss_water")
        if not filtered:
            return RecognitionResult(
                hit=False,
                score=0.0,
                algorithm=algo,
                detail={"total_detected": len(candidates), "filter_mode": self.config.filter_mode.value},
                overlays=overlays,
            )

        best = filtered[0]
        return RecognitionResult(
            hit=True,
            score=best.confidence,
            box=best.box,
            algorithm=algo,
            detail={
                "best": best,
                "candidates": filtered,
                "is_gold": best.is_gold,
                "total_detected": len(candidates),
            },
            overlays=overlays,
        )
