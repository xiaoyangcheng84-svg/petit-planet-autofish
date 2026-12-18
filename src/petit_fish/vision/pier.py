"""识别从沙滩通往码头的木坡道。用成排板缝估计转向和离开栏杆所需的距离。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PierView:
    angle: float
    bottom: float
    sand: float
    grass: float
    visible: bool
    sea: float
    rail_exit: int = 0
    dock: bool = False


def _front_rail_exit(b: np.ndarray, g: np.ndarray, r: np.ndarray) -> int:
    """近距离侧看桥身时板缝接近竖直。用桥灯和下方蓝色栏板确定离开方向。"""
    lamps = ((r > 220) & (g > 170) & (r-b > 27) & (r > g+2)).astype(np.uint8)
    lamps[:70] = lamps[215:] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(lamps)
    if len(stats) < 3 or len(stats) > 100:
        return 0
    blue = (b > 76) & (b-g > 19) & (g-r > 15)
    points = []
    for x, y, w, h, area in stats[1:]:
        if not (6 <= area <= 110 and 4 <= w <= 17 and 2 <= h <= 11):
            continue
        u, v = int(x+w//2), int(y+h//2)
        if 18 <= u < 462 and blue[v+9:v+44, u-7:u+8].mean() > .48:
            points.append((u, v))
    # 两端必须由同一条栏杆相连，避免把任务图标和水中高光拼成桥灯。
    points.sort()
    for i, (x, y) in enumerate(points):
        for u, v in points[i+1:]:
            if u-x < 58 or u-x > 205 or max(y,v) < 128 or u < 135 or x > 345:
                continue
            slope = (v-y)/(u-x)
            if abs(slope) > .85:
                continue
            cols = np.arange(x,u,4)
            rows = np.rint(y+(cols-x)*slope).astype(int)
            if blue[rows[:,None]+np.arange(14,35), cols[:,None]].mean() > .58:
                return (1 if slope < 0 else -1) if abs(slope) > .10 else (1 if x+u < 480 else -1)
    return 0


def _lit_ramp(b: np.ndarray, g: np.ndarray, r: np.ndarray, hue: np.ndarray) -> tuple[float, float] | None:
    """有人物挡住板缝时，用两排成对桥灯估计板缝角度，用近侧蓝栏下沿测距离。"""
    lights = ((r > 212) & (g > 170) & (r-b > 22) & (r-g > 1)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(lights[52:225, 242:])
    pts = [(242+int(x+w/2), 52+int(y+h/2)) for x, y, w, h, a in stats[1:]
           if 4 <= a <= 85 and 3 <= w <= 14 and 2 <= h <= 9]
    if not 4 <= len(pts) <= 24:
        return None
    pairs = [(x, y, u, v) for x, y in pts for u, v in pts
             if 60 <= u-x <= 172 and abs(v-y) < .45*(u-x)]
    for x,y,u,v in pairs:
        for a,c,d,e in pairs:
            if not (15 <= c-y <= 62 and abs((e-v)-(c-y)) <= 8 and e-v >= 13
                    and -.06 <= (d-a)/(u-x)-1 <= .30 and abs(a-x) <= c-y):
                continue
            # 栏杆从靠近画面中央的一列灯向下延伸，排除平躺的横栏和浮光。
            rail = ((hue >= 104) & (hue <= 115) & (b > 105) & (b-g > 22) & (g-r > 18))
            strip = rail[c-6:280, max(235,a-55):a+46]
            count, _, boxes, _ = cv2.connectedComponentsWithStats(strip.astype(np.uint8))
            for _, top, w, h, area in boxes[1:count]:
                if top <= 18 and h >= 43 and area >= 480 and h > w*.9:
                    slope = ((v-y)/(u-x) + (e-c)/(d-a))*.5
                    return float(np.degrees(np.arctan(slope))), float(c-6+top+h)/300
    return None


def _dock_visible(
    h: np.ndarray,
    s: np.ndarray,
    v: np.ndarray,
    b_ch: np.ndarray,
    g_ch: np.ndarray,
    r_ch: np.ndarray,
) -> bool:
    """木平台边缘和下方海水，或沿同一条边排列的蓝色浮筒。
    严格排除：夜空天际线（偏蓝且横贯画面）、海面白月光反光（高V低S偏冷）与灰蓝礁石。
    """
    sea = (h >= 87) & (h <= 104) & (s >= 140) & (v >= 65)
    # 真实木平台：白天/亮灯暖木色 (R-B>=18, R>=G+6) 或夜间暖灰紫木板 (V∈[46,148], S∈[16,95], R>=B-6 且 R>=G-6)
    warm_wood = (h < 26) & (s >= 55) & (s < 180) & (v >= 55) & (v < 208) & ((r_ch - b_ch) >= 18) & ((r_ch - g_ch) >= 6)
    night_wood = (v >= 46) & (v <= 148) & (s >= 16) & (s < 96) & ((r_ch - b_ch) >= -6) & ((r_ch - g_ch) >= -6)
    wood = warm_wood | night_wood
    # 从木板向下找紧邻的水带。忽略顶栏、天际线顶部、近岸沙地和中央人物。
    upper = cv2.blur(wood.astype(np.float32), (9, 14))
    lower = cv2.blur(sea.astype(np.float32), (9, 14))
    border = ((upper[29:159] > .57) & (lower[48:178] > .46)).astype(np.uint8)
    border[86:, 203:277] = 0
    border = cv2.morphologyEx(border, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    for x,y,w,z,area in cv2.connectedComponentsWithStats(border)[2][1:]:
        # 浮码头是有界平台（40<=w<=310），横贯画面的天空/海天交界线宽度 >310 且贴顶，必须排除
        if 40 <= w <= 310 and z < 1.65*w and area >= 4*w:
            # 屏幕边缘的棕色通知横幅会完全浮在海上，顶边同样紧邻蓝水。
            if (x < 52 or x+w > 428) and 25 <= y <= 72 and z <= 26:
                if sea[y:y+13, x:x+w].mean() > .65:
                    continue
            return True
    # 侧面有浮筒时木板与海水之间存在间隔，要求至少两块且上下材质吻合。
    blocks = ((h >= 102) & (h <= 123) & (v >= 18) & (v < 166)
              & (s >= 114) & (s <= 238)).astype(np.uint8)
    blocks[:32] = blocks[170:] = 0
    blocks[115:,203:277] = 0
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    found = []
    for x,y,w,z,area in cv2.connectedComponentsWithStats(blocks)[2][1:]:
        if not (17 <= w <= 92 and 9 <= z <= 44 and 1.05 <= w/z <= 4 and area > .32*w*z):
            continue
        if wood[y-17:y,x:x+w].mean() < .23 or sea[y+z:y+z+19,x:x+w].mean() < .17:
            continue
        cx, cy = x+w/2, y+z/2
        if any(24 <= abs(cx-u) <= 117 and abs(cy-t) <= .5*abs(cx-u)+4 for u,t in found):
            return True
        found.append((cx,cy))
    return False


def inspect_pier(image: np.ndarray, right: bool, *, tracking: bool = False) -> PierView:
    """把行进方向统一到右侧。近岸单条浪线、木箱边缘不能作为坡道。"""
    im = cv2.resize(image, (480, 300), interpolation=cv2.INTER_AREA)
    if not right:
        im = cv2.flip(im, 1)
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    b_ch = im[:, :, 0].astype(np.int16)
    g_ch = im[:, :, 1].astype(np.int16)
    r_ch = im[:, :, 2].astype(np.int16)
    ground = np.s_[207:278, 94:386]
    # 夜里沙地呈低饱和紫色，草地则会偏青；不要把草地当成栈桥出口的水带。
    night_sand = (h >= 132) & (h < 171) & (s >= 34) & (s < 110) & (v >= 32) & (v < 102)
    day_sand = ((h <= 19) | (h >= 173)) & (s > 60) & (v > 65)
    sand = float(np.mean((day_sand | night_sand)[ground]))
    grass = float(np.mean(((h > 30) & (h < 86) & (s > 66) & (g_ch > b_ch+8))[ground]))
    sea_mask = ((h >= 88) & (h <= 121) & (s > 70) & (v >= 42) & (v < 238)
                & (b_ch-r_ch >= 24) & (g_ch-r_ch >= 18)
                & ((v >= 85) | (s >= 165))).astype(np.uint8)
    sea_mask[:45, :] = sea_mask[176:, :] = 0
    sea_mask[:102, :115] = 0
    sea_mask[120:, 207:273] = 0
    sea = float(cv2.morphologyEx(sea_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).mean())
    exit_side = _front_rail_exit(b_ch, g_ch, r_ch) if grass < .12 and sand >= .22 else 0
    if not right:
        exit_side = -exit_side
    # 木码头只存在于沙滩海岸，草地海岸绝不把海面反光/远岸礁石/夜空误判成浮码头
    dock = _dock_visible(h, s, v, b_ch, g_ch, r_ch) if (grass < .18 and sand >= .18) else False
    empty = PierView(0., 0., sand, grass, False, sea, exit_side, dock)
    if sand >= .24 and grass < .12 and (tracking or sea > .009):
        lit = _lit_ramp(b_ch, g_ch, r_ch, h)
        if lit is not None:
            angle, bottom = lit
            return PierView(angle if right else -angle, bottom, sand, grass, True, sea, exit_side, dock)
    # 严格要求暖木色（R > G > B 且排除海面青绿反光），防止黄昏夕阳水波纹误判为木栈桥板缝
    wood = (
        (h >= 12)
        & (h <= 25)
        & (s >= 62)
        & (s < 186)
        & (v >= 76)
        & (v < 248)
        & ((r_ch - b_ch) >= 35)
        & ((r_ch - g_ch) >= 15)
    ).astype(np.uint8)
    night = np.mean(wood[78:265, 255:435]) < .065
    if night:
        # 夜间桥板呈灰紫色，限制在已见水面、暗色沙滩及低饱和的桥面区域。
        # 复核和绕行时允许桥面遮住海；仍须通过脚下沙地和连续板缝检查。
        if (not tracking and sea < .026) or night_sand[ground].mean() < .24 or grass > .12:
            return empty
        wood = ((h >= 110) & (s < 92) & (v >= 54) & (v < 136)).astype(np.uint8)
        if np.mean(wood[78:265, 255:435]) < .10:
            return empty
    edges = cv2.Canny(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 12 if night else 25, 33 if night else 62)
    mask = edges & cv2.erode(cv2.dilate(wood, np.ones((3, 3), np.uint8)), np.ones((4, 4), np.uint8))
    mask[:68, :] = 0
    mask[:, :44] = mask[:, 437:] = 0
    mask[115:210, 203:277] = 0
    lines = cv2.HoughLinesP(mask, 1, np.pi/180, 22, minLineLength=33, maxLineGap=5)
    if lines is None:
        return empty
    candidates = []
    for x, y, u, z in lines.reshape(-1, 4):
        if u-x < 32 or abs(int(z-y)) > .9*(u-x) or (x+u)/2 < 240:
            continue
        candidates.append((float(np.degrees(np.arctan2(float(z-y), float(u-x)))), (y+z)/2., x, u))
    if len(candidates) < 4:
        return empty
    # 多根近似平行的板缝分布在不同高度，防止同一条高亮边缘重复投票。
    angles, centers, starts, ends = np.asarray(candidates).T
    mode = max(angles, key=lambda a: np.count_nonzero(abs(angles-a) < 6))
    good = abs(angles-mode) < 7
    levels = centers[good]
    if len(levels) < 4 or np.ptp(levels) < 34 or len(np.unique(np.rint(levels/10))) < 3:
        return empty
    # 多段反光落在不同列，或只有脚下的湿沙有亮边，都不能当作桥板。
    # 把每段直线投影到同一列，合并同一条板缝的上下边，检查连续板缝。
    required = 5 if night else 4
    slopes = np.tan(np.deg2rad(angles))
    for col in range(260, 437, 10):
        crosses = good & (starts <= col) & (ends >= col)
        if np.count_nonzero(crosses) < required:
            continue
        rows = np.sort((centers + slopes*(col - (starts+ends)/2))[crosses])
        if rows[0] > 156 or np.ptp(rows) < (58 if night else 34):
            continue
        seams = [rows[0]]
        for row in rows[1:]:
            if row - seams[-1] >= 7:
                seams.append(row)
        gaps = np.diff(seams)
        # 夕阳照亮整片海时，只有一望无际的平行波纹，缺少有限宽度的桥面。
        top, bottom = max(0, int(rows[0])), min(300, int(rows[-1])+1)
        if not night and wood[top:bottom].mean() > .66:
            continue
        if len(seams) < required:
            continue
        groups = np.lib.stride_tricks.sliding_window_view(gaps, required-1)
        if np.any(groups.max(axis=1) <= np.minimum(38, groups.min(axis=1)*2.5)):
            break
    else:
        return empty
    angle = float(np.median(angles[good])) * (1 if right else -1)
    return PierView(angle, float(np.max(levels)/300), sand, grass, True, sea, exit_side, dock)
