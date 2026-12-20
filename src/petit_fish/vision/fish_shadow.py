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
from petit_fish.vision.dusk import brown_water, calm_shallows, daylight_body, dusk_body, side_shadow
from petit_fish.vision.recognizers import ONNXYOLODetector, build_hsv_mask
from petit_fish.vision.roi import crop_normalized

logger = logging.getLogger("petit_fish.vision.fish")

# 寻鱼和转镜复核必须使用同一个下沿，否则边缘鱼影会在停步后消失。
PATROL_SCAN_BOTTOM = .56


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

    def calm_fallback():
        visible = np.ones((h, w), bool)
        visible[:ui_y2, :ui_x2] = False
        if px2 > px1 and py2 > py1:
            visible[py1:py2, px1:px2] = False
        return calm_shallows(hsv, local_std, visible)

    if seed_ratio < 0.038 or cols_hit < 0.30:
        return calm_fallback()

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
    # 横纹数量足够但分散时，连通面积过滤仍可能清空整片海。
    if not cv2.countNonZero(filled):
        return calm_fallback()
    return filled, pure_sea


def segment_smooth_water(
    crop: np.ndarray,
    config: FishShadowConfig,
    full_frame_size: tuple[int, int],
    offset: PixelRect,
    *,
    navigation: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """从大片连续水面向局部浅水扩展。返回可搜索区域及用于测光的纯水像素。"""
    h, w = crop.shape[:2]
    empty = np.zeros((h, w), np.uint8)
    if min(h, w) < 20:
        return empty, empty
    fw, fh = full_frame_size
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    b, g, r = cv2.split(crop.astype(np.int16))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (11, 11))
    std = np.sqrt(np.maximum(0., cv2.blur(gray*gray, (11, 11))-mean*mean))
    # 去除缓慢变化的深浅渐变，量化草叶、碎石和发光水草的细纹。
    grain = cv2.blur(np.abs(gray-cv2.blur(gray, (7, 7))), (23, 23))
    visible = np.ones((h, w), bool)
    visible[:max(0, round(.34*fh)-offset.y), :max(0, round(.24*fw)-offset.x)] = False
    if len(config.exclude_player_box) == 4:
        p = NormalizedROI(*config.exclude_player_box).to_pixels(fw, fh)
        visible[max(0,p.y-offset.y):max(0,p.y2-offset.y),
                max(0,p.x-offset.x):max(0,p.x2-offset.x)] = False

    # 排除画面顶部高明低饱和平滑晴朗蓝天（防止平视机位把顶部蓝天误认成 7% 远海）
    sky = np.zeros((h, w), bool)
    sky_lim = max(0, round(.32 * fh) - offset.y)
    if sky_lim > 0:
        sky[:sky_lim] = (val[:sky_lim] >= 224) & (sat[:sky_lim] <= 105) & (grain[:sky_lim] < 1.1) & (std[:sky_lim] < 3.5)

    # 夜间沙滩和草地之间有一条暗蓝色过渡带，色相和海水接近。
    # 暗处要求足够的相对色差，亮处保留低饱和的阴天水面。
    blue = ((hue >= 88) & (hue <= 125) & (b-r >= 18) & (b >= g-4)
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
    gold = build_hsv_mask(crop, [config.gold_hsv]) > 0
    expanded = ((pure > 0) | (near & visible & (water_tone | glare | gold))).astype(np.uint8)*255
    closed = cv2.morphologyEx(expanded, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27, 23)))
    # 青色水面上，鱼身周围的纹理缺口可能与水波或搜索框边界相连。
    # 只补回上下或左右都有海水支撑的同色暗部。纯水测光和人物遮罩不变。
    samples = hsv[::6, ::6][pure[::6, ::6] > 0]
    if samples.size:
        sh, ss, sv = (int(q) for q in np.median(samples, axis=0))
        if 76 <= sh <= 96 and ss >= 126 and sv >= 100:
            vertical = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, np.ones((73, 1), np.uint8), borderValue=0)
            horizontal = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, np.ones((1, 85), np.uint8), borderValue=0)
            supported = ((vertical | horizontal) > 0) & (cv2.blur(pure, (75, 65)) >= 65)
            closed[supported & visible & daylight_body(hue, sat, sh, ss)
                   & (val >= 40) & (val <= sv+15)] = 255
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


def _attached_to_scenery(image: np.ndarray, candidate: FishShadowCandidate) -> bool:
    """使用完整工作帧检查候选上方是否连接码头，以及暗部是否属于成片水草。"""
    box = candidate.box
    x, y, w, h = box.x, box.y, box.w, box.h
    x0, y0 = max(0, x-10), max(0, y-22)
    patch = cv2.cvtColor(image[y0:y+h+10, x0:x+w+10], cv2.COLOR_BGR2HSV)
    i, j = y-y0, x-x0
    hue, sat, val = cv2.split(patch)
    body = patch[i:i+h, j:j+w]
    if candidate.is_gold and body.size and float(np.percentile(body[:, :, 2], 82)) >= 225.0:
        return False
    core = body[body[:,:,2] <= np.percentile(body[:,:,2], 18)]
    if _bridge_shadow(image, box, core):
        return True
    if candidate.is_gold:
        return False
    ch, cs, _ = np.median(core, axis=0)
    ring = np.ones(hue.shape, bool)
    ring[i:i+h, j:j+w] = False
    if not ring.any():
        return True
    # 暖色沙纹和板影常带有地面底色。保留玫瑰色海面上明显深于外围的鱼身。
    if (ch <= 35 and cs >= 35 and np.mean(core[:, 0] <= 35) > .65
            and np.mean((core[:, 0] >= 78) & (core[:, 0] <= 148)) < .10
            and np.median(core[:, 2]) > .50*np.median(val[ring])):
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

    # 水草向周围延伸并呈青绿色。保留颜色明显比周围水草偏蓝、或开阔海面 (H>=91) 中暗核反差极大 (>=52) 的真鱼。
    vegetation = (hue >= 63) & (hue <= 95) & (sat >= 125)
    green = vegetation[ring]
    if green.mean() < .17:
        return False
    local_h = float(np.median(hue[ring]))
    # 鱼尾、邻鱼和偶发反光会拉高标准差。用外围水色的中间 80% 判断是否连片，
    # 仅放行深色独立鱼身，同时保留开阔蓝海 (H>=91) 中极高反差真鱼的放行。
    if (76 <= local_h <= 96 and abs(ch-local_h) <= 5 and cs >= 120
            and np.median(sat[ring]) >= 126 and np.median(val[ring]) >= 100
            and np.median(core[:, 2]) <= .80*np.median(val[ring])
            and np.ptp(np.percentile(hue[ring], [10, 90])) <= 5
            and np.ptp(np.percentile(val[ring], [10, 90])) <= 19):
        return False
    v_drop = float(np.median(val[ring]) - np.median(core[:, 2]))
    if local_h >= 91.0 and v_drop >= 52.0:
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
    dark = inner[inner[:,:,2] <= np.percentile(inner[:,:,2], 18)]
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
        self._last_nav_frame: Frame | None = None
        self._last_nav_coast: CoastlineObservation | None = None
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
        蓝浪按蓝绿差筛选，青色碎浪只在已确认的近岸水面旁按当前水色补齐。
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
        # 晨间青浪的 B-G 可能为负。以连片水面为锚，只延伸一小段同色、同亮度的波带。
        sample = hsv[::5, ::5][water[::5, ::5] > 0]
        if sample.size:
            sea_h, sea_s, sea_v = (int(q) for q in np.median(sample, axis=0))
            if 76 <= sea_h < 94 and sea_s >= 125 and sea_v >= 100:
                band = (visible & (hue >= max(76, sea_h-3)) & (hue <= sea_h+5)
                        & (sat >= max(112, sea_s-36)) & (val >= sea_v-14)
                        & (val <= sea_v+32) & (b-r >= 42) & (g-r >= 45))
                near = cv2.dilate(water, np.ones((33, 21), np.uint8)) > 0
                waves |= band & near & (cv2.blur(band.astype(np.float32), (21, 13)) > .66)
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

        if frame is self._last_frame and self._last_coast is not None and self._last_coast.water_mask is not None:
            base_water = self._last_coast.water_mask
        else:
            base_water, _ = segment_smooth_water(crop, self.config, (work_frame.width, work_frame.height), offset)
        nav_water = self._expand_navigation_waves(crop, base_water, (work_frame.width, work_frame.height), offset)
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
        fallback = self._coast_geometry(shallow, noff, work_frame)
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
                med_h: int = 98, med_s: int = 180) -> list[FishShadowCandidate]:
        """群鱼由多个窄小暗影组成。分别验证每条，再按邻近关系聚合，避免放宽普通鱼面积门限。"""
        h, s, v = cv2.split(hsv)
        # 用防浪花污染的局部基准 local_v 封顶，避免夜海高亮青白浪花把 bg 拉高后将浪间空水误判成群鱼
        bg = cv2.blur(np.minimum(v, cv2.add(local_v, 8)), (39, 39))
        if 80 <= med_h <= 120 and med_s >= 120:
            hue_ok = (h >= 92) & (h <= 114)
            s_lo = max(142, min(170, med_s - 28)) if med_s >= 165 else 142
        else:
            dh = np.abs(h.astype(np.int16) - med_h)
            hue_ok = np.minimum(dh, 180 - dh) <= 28
            s_lo = max(24, min(142, med_s - 45))
        dark = ((water > 0) & hue_ok & (s > s_lo)
                & (cv2.subtract(local_v, v) >= 7) & (cv2.subtract(bg, v) >= 10))
        if 76 <= med_h <= 96 and med_s >= 126 and med_v >= 100:
            dark |= ((water > 0) & daylight_body(h, s, med_h, med_s)
                     & (cv2.subtract(local_v, v) >= 24) & (cv2.subtract(bg, v) >= 18))
        if (med_h >= 135 or med_h <= 18) and med_s < 115 and med_v < 155:
            # 晚霞下鱼群仍然偏青，只接受明显暗于周围的青色轮廓，不聚合暖色浪谷。
            if med_h >= 135:
                # 紫色海面的浪谷与偏紫鱼身同色，仍需更强的青色对比。
                dark = ((water > 0) & (h >= 78) & (h <= 115) & (s >= 26) & (s < 132)
                        & (cv2.subtract(local_v, v) >= 21) & (cv2.subtract(bg, v) >= 16))
            else:
                dark = ((water > 0) & dusk_body(hsv)
                        & (cv2.subtract(local_v, v) >= 15) & (cv2.subtract(bg, v) >= 12))
        _, _, stats, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        valid = [j for j, (x, y, w, ht, area) in enumerate(stats) if j and 10 <= area <= 290
                 and 3 <= w <= 26 and 3 <= ht <= 38 and max(w, ht) >= min(w, ht) * 0.4]
        found = []
        for j in valid:
            nearby = [q for q in valid if np.linalg.norm(centers[j]-centers[q]) < 58]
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
                continue
            # 排除被高亮青白浪花网格包裹的空水孔洞（真鱼群即便紧贴浪缘，其暗核压降也远大于浪花空隙）
            foam_ratio = float(np.mean(v[ring] > cv2.add(local_v[ring], 14)))
            if foam_ratio > 0.28 or (foam_ratio > 0.14 and core_drop < 20.0):
                continue
            if 80 <= med_h <= 120 and 165 <= med_s <= 220 and med_v >= 115:
                foam_mild = float(np.mean(v[ring] > cv2.add(local_v[ring], 8)))
                if foam_mild > 0.12:
                    continue
            box = PixelRect(int(x+offset.x), int(y+offset.y), int(w), int(ht))
            if all(np.linalg.norm(np.subtract(f.center, box.center)) > 65 for f in found):
                found.append(FishShadowCandidate(box, .82, False, float(group[:,4].sum()/v.size), "shoal"))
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

    def _detect_with_cv(
        self,
        crop: np.ndarray,
        offset: PixelRect,
        full_size: tuple[int, int],
    ) -> tuple[list[FishShadowCandidate], np.ndarray | None]:
        h, w = crop.shape[:2]
        if h < 16 or w < 16:
            return [], None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        self._last_dawn_blue = False
        water_mask: np.ndarray | None = None
        pure_sea: np.ndarray | None = None
        inner_water: np.ndarray | None = None
        if self.config.use_water_mask:
            water_mask, pure_sea = segment_smooth_water(crop, self.config, full_size, offset)
            if cv2.countNonZero(water_mask) < int(h * w * 0.05) or cv2.countNonZero(pure_sea) < 250:
                # 画面里没有足够的光滑海面 -> 直接判定无鱼影，立刻交给海岸线寻路找海面！
                return [], water_mask
            inner_water = cv2.erode(water_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            if cv2.countNonZero(inner_water) < 300:
                return [], water_mask

        gold_mask = build_hsv_mask(crop, [self.config.gold_hsv])

        v_work = V.copy()
        night_blue = False
        dim = False
        dawn_blue = False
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
            dawn_blue = 80 <= med_h <= 120 and 165 <= med_s <= 220 and 115 <= med_v <= 185
            if med_v < 32:
                return [], water_mask
            self._last_dawn_blue = dawn_blue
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
            if night_blue or dim or dawn_blue:
                # 夜间及清晨/白天平滑蓝海水域里，微弱或小型鱼影只在平稳纯水处适度放宽阈值；浪花边缘保留原阈值。
                stable = (v_std25 < 6.5) & (density > .50)
                eff_delta[stable] = np.maximum(4, eff_delta[stable].astype(np.int16)-3)
            if is_warm_rippled_sea:
                eff_delta = np.maximum(eff_delta, 24).astype(np.uint8)
            abs_v_cap = cv2.subtract(local_v, eff_delta)
        else:
            is_warm_rippled_sea = False
            eff_delta = np.full_like(V, self.config.dark_contrast_delta, dtype=np.uint8)
            abs_v_cap = np.full_like(V, self.config.dark_v_max, dtype=np.uint8)

        # 三次等宽均值滤波近似大核高斯，等效标准差约为箱宽的一半。
        # 浮点累积到最后再取整，保留暗夜小鱼与水纹之间的微小亮度差。
        ksize = max(75, (min(h, w) // 4) | 1)
        width = round(0.15 * ksize + .35) * 2 + 1
        bg = v_work.astype(np.float32)
        for _ in range(3):
            bg = cv2.blur(bg, (width, width))
        bg_v = cv2.convertScaleAbs(bg)
        contrast = cv2.subtract(bg_v, V)

        # 实心黑鱼影判据：相对局部暗 >= eff_delta、绝对亮度 <= local_v - eff_delta、色相/饱和度跟随当前时段海面（支持0/179环形晚霞色相）
        is_blue_sea = 80 <= med_h <= 120 and med_s >= 120
        if is_blue_sea:
            hue_ok = (H >= 84) & (H <= 115)
            # 随当前时段海水饱和度联动抬升鱼影饱和度下限，排斥清晨/白天低饱和水草斑块、湿沙与人物影子 (S≈126..158)
            fish_s_lo = max(140, min(170, med_s - 28)) if med_s >= 165 else 140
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
        daylight = local_v is not None and 76 <= med_h <= 96 and med_s >= 126 and med_v >= 100
        if daylight:
            dark_cond |= (daylight_body(H, S, med_h, med_s) & (contrast >= 18)
                          & (cv2.subtract(local_v, V) >= 24))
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
            if area < 48.0 or area_ratio < min_ratio or area_ratio > min(self.config.max_area_ratio, 0.020):
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            # 排斥清晨/白天成片暗色水草与沙滩投影（真实单鱼在 960p 下远小于 105x85）
            if bw > 105 or bh > 85:
                continue
            # 旋转对称尺寸门限：兼容横向鱼影 (22x9) 与正对/背对岸边竖向游动的窄鱼影 (6x22)
            if min(bw, bh) < 5 or max(bw, bh) < 11:
                continue
            aspect = max(bw, bh) / float(max(1, min(bw, bh)))
            if aspect > 4.5:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / max(1.0, hull_area)
            if solidity < 0.35:
                continue

            foam_ratio = 0.0
            ring_sea_med: float | None = None
            ring_sea_sat: float | None = None
            ring_sea_std: float = 0.0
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
                    ring_sea_sat = float(np.median(S[cy1:cy2, cx1:cx2][ring_sea_mask]))
                    ring_sea_std = float(np.std(V[cy1:cy2, cx1:cx2][ring_sea_mask]))
                # 排除大白浪/亮青浪花夹缝中的深蓝波谷伪影（真鱼影外围是平滑蓝海或金环，不会被高亮浪脊包夹）
                if local_v is not None:
                    foam_patch = (V[cy1:cy2, cx1:cx2] > cv2.add(local_v[cy1:cy2, cx1:cx2], 14)) & (gold_mask[cy1:cy2, cx1:cx2] == 0)
                    foam_ratio = float(np.count_nonzero(foam_patch)) / float(max(1, foam_patch.size))
                    if foam_ratio > 0.24:
                        continue
            # 无浪花时才允许 0.35..0.43 的新月/展鳍小鱼轮廓，避免浪花碎片误入
            if solidity < 0.43 and foam_ratio >= 0.08:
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
            elif (dawn_blue and foam_ratio < .06
                  and ring_sea_std < 9.5 and v_std25[by+bh//2, bx+bw//2] < 10):
                # 清晨/白天平滑蓝海中的小型鱼对比度略低于大鱼，保留 11.0 最小压降下限以防低对比波纹误报。
                if ring_sea_med is not None and 0 < ring_sea_med-baseline <= 4:
                    eff_base = ring_sea_med
                eff_core_delta = max(11.0, min(eff_core_delta, eff_base * 0.082))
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
                # 亮水中的透明鱼鳍和深色鱼身反差大，要求外围平静且主体有足够暗度。
                if not (daylight and ring_sea_med is not None
                        and np.ptp(np.percentile(V[cy1:cy2, cx1:cx2][ring_sea_mask], [20, 80])) <= 10
                        and foam_ratio < .08 and np.median(vals) <= .76*eff_base
                        and np.std(vals) < 26):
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
            # 清晨/白天蓝海的非金边目标必须被真实高饱和海水包围，彻底排斥湿沙滩上的人物影子与近岸暗色水草
            if (not is_gold and is_blue_sea and med_s >= 165 and ring_sea_sat is not None
                    and ring_sea_sat < max(140.0, min(175.0, float(med_s - 28)))):
                continue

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
        used_small: set[int] = set()
        merged_clusters: list[FishShadowCandidate] = []
        for i in small_idx:
            if i in used_small:
                continue
            cluster = [j for j in small_idx if j not in used_small and math.dist(candidates[i].center, candidates[j].center) <= 58]
            if len(cluster) >= 2:
                # 闭包扩展同一鱼群内的相邻小鱼
                changed = True
                while changed:
                    changed = False
                    for j in small_idx:
                        if j not in cluster and j not in used_small and any(math.dist(candidates[k].center, candidates[j].center) <= 48 for k in cluster):
                            cluster.append(j)
                            changed = True
                used_small.update(cluster)
                xs1 = min(candidates[k].box.x for k in cluster)
                ys1 = min(candidates[k].box.y for k in cluster)
                xs2 = max(candidates[k].box.x2 for k in cluster)
                ys2 = max(candidates[k].box.y2 for k in cluster)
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
            for group in self._shoals(hsv, inner_water, offset, med_v, local_v, med_h=med_h, med_s=med_s):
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
        if water_mask is not None:
            for glow_cand in self._detect_glowing_fish(hsv, water_mask, offset):
                if all(math.dist(c.center, glow_cand.center) > 28 for c in candidates):
                    candidates.append(glow_cand)
        return candidates, water_mask

    @staticmethod
    def _detect_glowing_fish(
        hsv: np.ndarray,
        water_mask: np.ndarray,
        offset: PixelRect,
    ) -> list[FishShadowCandidate]:
        """识别海面/近岸浪带上的高亮发光稀有鱼影（浅金/浅黄绿发光体，亮度高于海面而非暗影）。"""
        h, w = hsv.shape[:2]
        if water_mask is None or cv2.countNonZero(water_mask) < 400:
            return []
        H, S, V = cv2.split(hsv)
        # 发光稀有鱼影：浅黄/浅黄绿高亮度发光体，与青白色浪花及低饱和湖面阳光反光区分
        glow = ((H >= 20) & (H <= 66) & (S >= 22) & (S <= 165) & (V >= 218)).astype(np.uint8) * 255
        # 允许出现在平滑海面及其紧邻的近岸白浪带（向外扩张 26px，仍严格排除远处干沙滩）
        sea_zone = cv2.dilate(water_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (53, 53)))
        glow = cv2.bitwise_and(glow, sea_zone)
        glow = cv2.morphologyEx(glow, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        glow = cv2.morphologyEx(glow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        contours, _ = cv2.findContours(glow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = float(max(1, h * w))
        results: list[FishShadowCandidate] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 28.0 or area / roi_area > 0.015:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if min(bw, bh) < 5 or max(bw, bh) < 11:
                continue
            if max(bw, bh) / float(max(1, min(bw, bh))) > 4.5:
                continue
            sub_mask = glow[by : by + bh, bx : bx + bw] > 0
            sub_s = S[by : by + bh, bx : bx + bw][sub_mask]
            sub_v = V[by : by + bh, bx : bx + bw][sub_mask]
            # 1) 必须包含纯白高亮度发光核（V>=236 占比 >= 25% 且 P90 >= 252），排除普通阳光反光与亮草地
            if sub_v.size < 18 or float((sub_v >= 236).mean()) < 0.25 or float(np.percentile(sub_v, 90)) < 252.0:
                continue
            # 2) 阳光反光为均匀低饱和米白色（S_med≈28..32, S_p85<=35），亮草地为高饱和实色（S_med>100）；
            #    真实发光稀有鱼自带明显的黄绿/金黄发光色带（S_med=37..85, S_p85>=47, S_max>=56）及外围金绿光晕
            s_med = float(np.median(sub_s))
            s_p85 = float(np.percentile(sub_s, 85))
            if not (37.0 <= s_med <= 85.0 and s_p85 >= 47.0 and int(sub_s.max()) >= 56):
                continue
            hx1, hy1 = max(0, bx - 4), max(0, by - 4)
            hx2, hy2 = min(w, bx + bw + 4), min(h, by + bh + 4)
            halo_mask = (H[hy1:hy2, hx1:hx2] >= 22) & (H[hy1:hy2, hx1:hx2] <= 68) & (V[hy1:hy2, hx1:hx2] >= 180)
            if int((S[hy1:hy2, hx1:hx2][halo_mask] >= 48).sum()) < 30:
                continue
            # 周围上下文校验：外环需紧邻真实海水，且不能落在橙红沙滩上
            pad = 22
            x1, y1 = max(0, bx - pad), max(0, by - pad)
            x2, y2 = min(w, bx + bw + pad), min(h, by + bh + pad)
            sea_near = cv2.countNonZero(water_mask[y1:y2, x1:x2]) / float(max(1, (x2 - x1) * (y2 - y1)))
            if sea_near < 0.16:
                continue
            patch_h = H[y1:y2, x1:x2]
            patch_s = S[y1:y2, x1:x2]
            patch_v = V[y1:y2, x1:x2]
            dry_sand = ((patch_h <= 18) | (patch_h >= 170)) & (patch_s >= 60) & (patch_v >= 110)
            if float(dry_sand.mean()) > 0.20:
                continue

            results.append(
                FishShadowCandidate(
                    box=PixelRect(offset.x + bx, offset.y + by, bw, bh),
                    confidence=0.92,
                    is_gold=True,
                    area_ratio=round(area / roi_area, 5),
                    label="gold_fish",
                )
            )
        return results

    def detect(self, frame: Frame, *, max_y_ratio: float = 1., patrol_sides: bool = False) -> RecognitionResult:
        # 统一归一化到标准工作宽度 960px 运行视觉分割，保证 1080p / 2.5K / 4K 核尺度完全一致且提速 4~6 倍
        work_frame = frame
        inv_scale_x = 1.0
        inv_scale_y = 1.0
        if frame.width > 1100 and self._onnx is None:
            work_w = 960
            work_h = max(64, int(round(frame.height * (work_w / float(frame.width)))))
            resized = cv2.resize(frame.image, (work_w, work_h), interpolation=cv2.INTER_AREA)
            work_frame = Frame(image=resized, timestamp=frame.timestamp, frame_id=frame.frame_id, source=frame.source)
            inv_scale_x = frame.width / float(work_w)
            inv_scale_y = frame.height / float(work_h)

        crop, offset = crop_normalized(work_frame, self.config.roi)
        if crop.size == 0:
            return RecognitionResult(hit=False, algorithm="FishShadowDetector")

        self._last_dawn_blue = False
        water_mask: np.ndarray | None = None
        if self._onnx is not None:
            candidates = self._detect_with_onnx(crop, offset)
            algo = "FishShadow(ONNX)"
        else:
            candidates, water_mask = self._detect_with_cv(crop, offset, (work_frame.width, work_frame.height))
            if water_mask is not None:
                obs_cached = self._coast_geometry(water_mask, offset, work_frame)
                self._last_frame = frame
                self._last_coast = obs_cached
                candidates = [c for c in candidates if not _attached_to_scenery(work_frame.image, c)]
            algo = "FishShadow(AntiGlareCV)"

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
        # 清晨/白天高饱和蓝海已有主检出覆盖；side_shadow 的灰绿/褐水色带会误框浅滩暗色水草与沙滩投影。
        if (patrol_sides and not filtered and not getattr(self, "_last_dawn_blue", False)
                and self.config.filter_mode != FishTargetFilter.GOLD_ONLY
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
