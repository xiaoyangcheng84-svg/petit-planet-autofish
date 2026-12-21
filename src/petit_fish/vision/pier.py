"""识别从沙滩通往码头的木坡道、桥柱平台、蓝色浮筒与木桥面。用成排板缝、桥柱边沿与桥灯确定转向和脱桥方向。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DockEvidence:
    branch: str
    box: tuple[int, int, int, int]  # 未镜像的 480×300 游戏画面
    shape: str
    edge_density: float
    sand_dist: float | None  # 归一化 BGR 色度距离，消除阴影亮度影响
    ahead: bool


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
    dock_ahead: bool = True
    on_deck: bool = False
    deck_exit: int = 0
    evidence: DockEvidence | None = None


def _mask_hud(mask: np.ndarray, right: bool, *, mask_quest: bool = True, mask_player: bool = True) -> None:
    """屏蔽左上角任务栏/菜单、右上角图标栏、底角按键与画面中央角色（含帽子黄星）。"""
    def _zero(y1: int, y2: int, x1: int, x2: int) -> None:
        if right:
            mask[y1:y2, x1:x2] = 0
        else:
            mask[y1:y2, 480 - x2 : 480 - x1] = 0

    _zero(0, 50, 0, 100)
    _zero(0, 34, 285, 480)
    _zero(248, 300, 0, 85)
    _zero(222, 300, 415, 480)
    if mask_quest:
        _zero(48, 126, 0, 168)
    if mask_player:
        mask[116:212, 216:268] = 0


def _front_rail_exit(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    hue: np.ndarray,
    sat: np.ndarray,
    right: bool,
) -> int:
    """近距离侧看桥身时板缝接近竖直。用桥灯和下方蓝色木栏板确定离开方向，严格排除任务栏与角色帽星。"""
    lamps = ((r > 220) & (g > 170) & (r - b > 27) & (r > g + 2)).astype(np.uint8)
    lamps[:70] = lamps[215:] = 0
    _mask_hud(lamps, right, mask_quest=True, mask_player=True)
    _, _, stats, _ = cv2.connectedComponentsWithStats(lamps)
    if len(stats) < 3 or len(stats) > 100:
        return 0
    # 真实蓝色木栏板偏钴蓝且带一定红通道或中等饱和度，排斥高饱和青蓝开阔深海 (H≈96..100, S>210, R<20)
    blue = (
        (b > 76)
        & (b - g > 19)
        & (g - r > 15)
        & (hue >= 103)
        & (hue <= 128)
        & ((sat <= 205) | (r >= 24))
    )
    points = []
    for x, y, w, h, area in stats[1:]:
        if not (6 <= area <= 110 and 4 <= w <= 17 and 2 <= h <= 11):
            continue
        u, v = int(x + w // 2), int(y + h // 2)
        if 18 <= u < 462 and blue[v + 9 : v + 44, u - 7 : u + 8].mean() > .48:
            points.append((u, v))
    # 两端必须由同一条蓝栏相连，且栏杆上方不能同为蓝色（排除开阔水面误连）。
    points.sort()
    for i, (x, y) in enumerate(points):
        for u, v in points[i + 1 :]:
            if u - x < 58 or u - x > 205 or max(y, v) < 128 or u < 135 or x > 345:
                continue
            slope = (v - y) / (u - x)
            if abs(slope) > .85:
                continue
            cols = np.arange(x, u, 4)
            rows = np.rint(y + (cols - x) * slope).astype(int)
            below = blue[np.clip(rows[:, None] + np.arange(14, 35), 0, 299), cols[:, None]].mean()
            above = blue[np.clip(rows[:, None] - np.arange(8, 20), 0, 299), cols[:, None]].mean()
            if below > .58 and above < .45:
                return (1 if slope < 0 else -1) if abs(slope) > .10 else (1 if x + u < 480 else -1)
    return 0


def _lit_ramp(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    hue: np.ndarray,
) -> tuple[float, float] | None:
    """有人物挡住板缝时，用两排成对桥灯估计板缝角度，用近侧蓝栏下沿测距离。"""
    lights = ((r > 212) & (g > 170) & (r - b > 22) & (r - g > 1)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(lights[52:225, 242:])
    pts = [
        (242 + int(x + w / 2), 52 + int(y + h / 2))
        for x, y, w, h, a in stats[1:]
        if 4 <= a <= 85 and 3 <= w <= 14 and 2 <= h <= 9
    ]
    if not 4 <= len(pts) <= 24:
        return None
    pairs = [
        (x, y, u, v)
        for x, y in pts
        for u, v in pts
        if 60 <= u - x <= 172 and abs(v - y) < .45 * (u - x)
    ]
    for x, y, u, v in pairs:
        for a, c, d, e in pairs:
            if not (
                15 <= c - y <= 62
                and abs((e - v) - (c - y)) <= 8
                and e - v >= 13
                and -.06 <= (d - a) / (u - x) - 1 <= .30
                and abs(a - x) <= c - y
            ):
                continue
            # 栏杆从靠近画面中央的一列灯向下延伸，排除平躺的横栏和浮光。
            rail = (hue >= 104) & (hue <= 115) & (b > 105) & (b - g > 22) & (g - r > 18)
            strip = rail[c - 6 : 280, max(235, a - 55) : a + 46]
            count, _, boxes, _ = cv2.connectedComponentsWithStats(strip.astype(np.uint8))
            for _, top, w, h, area in boxes[1:count]:
                if top <= 18 and h >= 43 and area >= 480 and h > w * .9:
                    slope = ((v - y) / (u - x) + (e - c) / (d - a)) * .5
                    return float(np.degrees(np.arctan(slope))), float(c - 6 + top + h) / 300
    return None


def _distinct_parallel_seams(lines: np.ndarray | None) -> int:
    """按垂直于主线方向的投影去重，统计不同高度上的平行木板缝条数（单条弯曲海岸线只计 0~1）。"""
    if lines is None:
        return 0
    segs: list[tuple[float, float, float]] = []
    for x, y, u, z in lines.reshape(-1, 4):
        if float(np.hypot(u - x, z - y)) < 32.0:
            continue
        ang = float(np.degrees(np.arctan2(float(z - y), float(u - x))))
        if ang < -90.0:
            ang += 180.0
        elif ang >= 90.0:
            ang -= 180.0
        segs.append((ang, (x + u) * 0.5, (y + z) * 0.5))
    if len(segs) < 3:
        return 0

    def _ang_diff(a: float, b: float) -> float:
        d = abs(a - b) % 180.0
        return min(d, 180.0 - d)

    angs = [s[0] for s in segs]
    best_a = max(angs, key=lambda a: sum(1 for x in angs if _ang_diff(x, a) < 7.0))
    good = [s for s in segs if _ang_diff(s[0], best_a) < 7.0]
    rad = np.deg2rad(best_a)
    nx, ny = -np.sin(rad), np.cos(rad)
    ps = sorted(cx * nx + cy * ny for _, cx, cy in good)
    seams = [ps[0]]
    for p in ps[1:]:
        if p - seams[-1] >= 7.0:
            seams.append(p)
    if len(seams) < 3 or (seams[-1] - seams[0]) < 24.0:
        return 0
    return len(seams)


def _platform_shape(gray: np.ndarray, mask: np.ndarray, similar: bool, clipped: bool) -> str:
    """在木色范围内寻找分离的板缝、桥柱或平台轮廓。波沫的边缘密度也很高。"""
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return ""
    height, width = gray.shape
    x, y, u, v = segments.reshape(-1, 4).T
    dx, dy = u-x, v-y
    # 线段须覆盖木材，避免把下方的平行浪线算进来。
    near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    xs = np.linspace(x, u, 7).astype(int).clip(0, width-1)
    ys = np.linspace(y, v, 7).astype(int).clip(0, height-1)
    valid = np.count_nonzero(near[ys, xs], axis=0) >= 5
    beams = valid & (abs(dx) >= 15) & (abs(dy) <= .8*abs(dx))
    posts = valid & (abs(dy) >= 14) & (abs(dx) <= .36*abs(dy))
    if posts.any() and np.ptp((x[posts]+u[posts])/2) >= 15:
        if beams.any() or abs(dy[posts]).max() >= 24:
            return "posts"
    if not beams.any():
        return ""
    span = abs(dx[beams]).max()/width
    if not similar and span >= .80 and mask.mean() > .42:
        return "edge"
    if clipped and span >= .38 and mask.mean() >= .29:
        return "partial_edge"
    if posts.any() and span >= .40:
        return "corner"
    # 将两根边线投影到共同的列上，剔除同一条边被分成多段的情况。
    minimum = min(35, max(16, width*(.33 if similar else .23)))
    slopes = dy[beams]/dx[beams]
    left, right = np.minimum(x,u)[beams], np.maximum(x,u)[beams]
    offsets = y[beams]-x[beams]*slopes
    for a, c, k, t in zip(left, right, slopes, offsets):
        parallel = abs(slopes-k) < .14
        lo, hi = np.maximum(a, left), np.minimum(c, right)
        gap = abs(offsets-t+(slopes-k)*(lo+hi)/2)
        if np.any(parallel & (hi-lo >= minimum) & (gap >= 5)):
            return "seams"
        # 桥柱会截断木板缝。密集短线应分布在至少三个不同的高度。
        if parallel.sum() >= 5 and np.unique(np.rint((offsets[parallel]+slopes[parallel]*width/2)/7)).size >= 3:
            return "planks"
    return ""


def _dock_visible(
    h: np.ndarray,
    s: np.ndarray,
    v: np.ndarray,
    b_ch: np.ndarray,
    g_ch: np.ndarray,
    r_ch: np.ndarray,
    gray: np.ndarray,
    right: bool,
    *,
    sand_ref_bgr: np.ndarray | None = None,
) -> DockEvidence | None:
    """在方向对齐画面里优先返回行进方向前侧的平台或成排浮筒。"""
    # 扩展近岸青蓝海水色相至 111（覆盖夜间浮筒下方 H≈106 浅水），同时保留高饱和门槛排斥夜空/灰岩/月光
    sea = (h >= 85) & (h <= 111) & (s >= 115) & (v >= 45) & ((b_ch - r_ch) >= 18) & ((g_ch - r_ch) >= 10)
    sea_shadow = (h >= 84) & (h <= 114) & (s >= 85) & (v >= 32) & ((b_ch - r_ch) >= 16)
    warm_wood = (
        (h < 26)
        & (s >= 55)
        & (s < 180)
        & (v >= 55)
        & (v < 208)
        & ((r_ch - b_ch) >= 18)
        & ((r_ch - g_ch) >= 6)
    )
    night_wood = (
        (v >= 46)
        & (v <= 158)
        & (s >= 14)
        & (s < 105)
        & ((r_ch - b_ch) >= -10)
        & ((r_ch - g_ch) >= -8)
        & ((b_ch - g_ch) <= 22)
    )
    # 月光冷调高架木平台边梁（需同时具备显著建筑边缘纹理，严格排斥平缓礁石与月光）
    cool_fascia = (
        (v >= 72)
        & (v <= 185)
        & (s >= 28)
        & (s <= 115)
        & (r_ch >= 78)
        & (np.abs(g_ch - r_ch) <= 18)
        & (b_ch >= r_ch)
    )

    wood_u8 = (warm_wood | night_wood).astype(np.uint8)
    _mask_hud(wood_u8, right, mask_quest=False, mask_player=False)
    wood_b = wood_u8.astype(bool)

    fascia_u8 = (warm_wood | night_wood | cool_fascia).astype(np.uint8)
    _mask_hud(fascia_u8, right, mask_quest=False, mask_player=False)

    best = None
    edges_all = cv2.Canny(gray, 20, 55)

    def platform_ahead(x, y, w, z):
        # 横向坐标已经按行进方向统一为向右。远处平台常只露出画面中央的一截横梁，
        # 原来的宽松中心范围会让同一座桥在左右两个方向都触发折返。
        center = x+w*.5
        if y >= 48 or y+z > 85 or abs(center-240) > 60:
            return bool(center >= 210 or x+w >= 285)
        # 斜看急弯时，远处桥头会投影到另一侧。用两侧水带落差判断岸线延伸方向。
        band = sea_shadow[113:194]
        bend = band[:, 100:197].mean() - band[:, 283:380].mean()
        if abs(bend) >= .60:
            return bool(bend > 0)
        # 在顶部图标下方检查横梁向哪侧延伸。木色太少且方向不明时等轮廓移出中央。
        top = max(34, y-15)
        beam = wood_b[top:max(top+12, y+z+12)]
        extent = beam[:, 283:380].mean() - beam[:, 100:197].mean()
        if abs(extent) >= .08:
            return bool(extent > 0)
        if abs(bend) >= .25 and abs(extent) >= .03 and bend*extent > 0:
            return bool(bend > 0)
        return bool(center > 270)

    def platform(branch, mask, x, y, w, z):
        # 两种平台判据都可能命中海上通知。两条路径共用遮挡和结构检查。
        if (x < 24 or x+w > 456) and 52 <= y <= 105 and z <= 34:
            if sea[y-22:y-6, x:x+w].mean() > .65:
                return None
        top, bottom = max(0, y-18), min(300, y+z+12)
        roi = np.s_[top:bottom, max(0,x-10):x+w+10]
        edge = float(edges_all[roi].mean()/255.)
        if branch == "cool_fascia" and edge < .085:
            return None
        wood = mask[roi]
        dist = None
        if sand_ref_bgr is not None and np.count_nonzero(wood) >= 40:
            tint = np.array([np.median(c[roi][wood > 0]) for c in (b_ch, g_ch, r_ch)])
            dist = float(np.linalg.norm(tint/max(1., tint.sum()) - sand_ref_bgr/max(1., sand_ref_bgr.sum())))
        similar = dist is not None and dist <= .065
        # 同一平台在两个巡逻方向上使用一致的原画面像素顺序。
        clipped = (x == 0 or x+w == 480) and edge >= .18
        shape = (_platform_shape(gray[roi], wood, similar, clipped) if right else
                 _platform_shape(cv2.flip(gray[roi], 1), cv2.flip(wood, 1), similar, clipped))
        if not shape:
            return None
        box = (int(x if right else 480-x-w), int(y), int(w), int(z))
        return DockEvidence(branch, box, shape, edge, dist, platform_ahead(x, y, w, z))

    # 1) 木平台边缘紧邻下方海水，或高架桥柱平台下方 38px 处为阴影水带
    upper = cv2.blur(wood_u8.astype(np.float32), (9, 14))
    lower_near = cv2.blur(sea.astype(np.float32), (9, 14))
    lower_stilt = cv2.blur(sea_shadow.astype(np.float32), (11, 20))
    border_near = ((upper[22:159] > .56) & (lower_near[41:178] > .44)).astype(np.uint8)
    border_stilt = ((upper[22:125] > .54) & (lower_stilt[60:163] > .42)).astype(np.uint8)
    border = border_near.copy()
    border[: border_stilt.shape[0]] |= border_stilt
    border[86:, 203:277] = 0
    border = cv2.morphologyEx(border, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for x, y, w, z, area in cv2.connectedComponentsWithStats(border)[2][1:]:
        if 40 <= w <= 315 and z < 1.65 * w and area >= 4 * w:
            y_img = y + 22
            kind = "border_near" if border_near[y:y+z,x:x+w].any() else "border_stilt"
            hit = platform(kind, wood_u8, x, y_img, w, z)
            if hit:
                if hit.ahead:
                    return hit
                best = hit

    # 2) 冷光平台可能被间隔排列的立柱分割。
    upper_f = cv2.blur(fascia_u8.astype(np.float32), (9, 14))
    bf = ((upper_f[16:120] > .56) & (lower_stilt[54:158] > .48)).astype(np.uint8)
    bf[75:, 203:277] = 0
    bf = cv2.morphologyEx(bf, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 竖直桥柱会每隔 35~55px 切开冷光横梁，横向闭合以连接被桥柱打断的同一条木平台边沿
    bf = cv2.morphologyEx(bf, cv2.MORPH_CLOSE, np.ones((3, 21), np.uint8))
    for x, y, w, z, area in cv2.connectedComponentsWithStats(bf)[2][1:]:
        if 55 <= w <= 340 and z < 1.5 * w and area >= 4 * w:
            hit = platform("cool_fascia", fascia_u8, x, y+16, w, z)
            if hit:
                if hit.ahead:
                    return hit
                best = hit

    # 3) 侧面成排蓝色浮筒（上下分别贴近木平台与海水）
    blocks = (
        (h >= 102) & (h <= 123) & (v >= 18) & (v < 166) & (s >= 108) & (s <= 240)
    ).astype(np.uint8)
    blocks[:32] = blocks[260:] = 0
    blocks[115:210, 203:277] = 0
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    found = []
    for x, y, w, z, area in cv2.connectedComponentsWithStats(blocks)[2][1:]:
        if not (15 <= w <= 95 and 9 <= z <= 48 and 0.90 <= w / z <= 4.2 and area > .30 * w * z):
            continue
        if wood_b[max(0, y - 20) : y, x : x + w].mean() < .20:
            continue
        # 拐角湿沙上的泡沫常有蓝色侧邻，但下方很快转为陆地。每个浮筒
        # 都须有连续水面承托，避免单个浪花和远处无关色块拼成一对。
        water = sea[y+z+3:y+z+30, max(0,x-18):x+w+18]
        if not water.size or water.mean() < .30:
            continue
        cx, cy = x + w / 2, y + z / 2
        for a, b, cw, ch in found:
            u, t = a+cw/2, b+ch/2
            if not (22 <= abs(cx-u) <= 125 and abs(cy-t) <= .65*abs(cx-u)+8
                    and max(w,cw) <= 2.5*min(w,cw) and max(z,ch) <= 2*min(z,ch)):
                continue
            left, top = min(a,x), min(b,y)
            width, height = max(a+cw,x+w)-left, max(b+ch,y+z)-top
            edge = float(edges_all[top:top+height, left:left+width].mean()/255.)
            box = (int(left if right else 480-left-width), int(top), int(width), int(height))
            hit = DockEvidence("pontoon", box, "pair", edge, None, bool(max(cx,u) >= 215))
            if hit.ahead:
                return hit
            best = hit
        found.append((x,y,w,z))
    return best


def _detect_on_deck(
    gray: np.ndarray,
    h: np.ndarray,
    s: np.ndarray,
    v: np.ndarray,
    b_ch: np.ndarray,
    g_ch: np.ndarray,
    r_ch: np.ndarray,
    sand: float,
    grass: float,
    right: bool,
) -> tuple[bool, int]:
    """检测角色是否已走上木栈桥/浮码头桥面（仅在脚下无沙地 sand<0.15 时启用），并返回脱桥方向 (-1左/+1右)。"""
    # 踩在沙滩上 (sand>=0.15) 时绝不可触发 on_deck，彻底防止白天橙色沙滩上的白色浪纹误判为木桥面折返。
    if sand >= 0.15 or grass >= 0.08:
        return False, 0
    sea = (h >= 85) & (h <= 111) & (s >= 115) & (v >= 45) & ((b_ch - r_ch) >= 18) & ((g_ch - r_ch) >= 10)
    if float(sea[45:260, :].mean()) < 0.10:
        return False, 0

    warm_wood = (
        (h < 26)
        & (s >= 55)
        & (s < 180)
        & (v >= 55)
        & (v < 208)
        & ((r_ch - b_ch) >= 18)
        & ((r_ch - g_ch) >= 6)
    )
    night_wood = (
        (v >= 46)
        & (v <= 158)
        & (s >= 14)
        & (s < 105)
        & ((r_ch - b_ch) >= -10)
        & ((r_ch - g_ch) >= -8)
        & ((b_ch - g_ch) <= 22)
    )
    deck_wood = (warm_wood | night_wood).astype(np.uint8)
    _mask_hud(deck_wood, right, mask_quest=False, mask_player=True)
    deck_wood[:110, :] = 0
    deck_ratio = float(deck_wood[135:290, 20:460].mean())
    if deck_ratio < 0.09:
        return False, 0

    # 1) 平行木板缝（按垂直投影去重，彻底排除单条弯曲海岸线误判）
    edges_d = cv2.Canny(gray, 16, 42)
    emask = edges_d & cv2.erode(cv2.dilate(deck_wood, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(emask, 1, np.pi / 180, 22, minLineLength=34, maxLineGap=6)
    seams = _distinct_parallel_seams(lines)
    if seams < 3:
        return False, 0

    # 2) 嵌入木桥面的暖黄圆形地灯辅助确认（当仅露出桥角 3 条板缝时）
    embedded_lamps = 0
    if seams == 3:
        dl = ((r_ch > 205) & (g_ch > 175) & ((r_ch - b_ch) > 26) & (r_ch >= g_ch)).astype(np.uint8)
        dl[:115] = dl[292:] = 0
        _mask_hud(dl, right, mask_quest=True, mask_player=True)
        _, _, st_l, _ = cv2.connectedComponentsWithStats(dl)
        for x, y, w, hh, area in st_l[1:]:
            if 5 <= area <= 130 and 3 <= w <= 22 and 2 <= hh <= 16:
                ring = deck_wood[max(0, y - 12) : min(300, y + hh + 12), max(0, x - 12) : min(480, x + w + 12)]
                if ring.size and float(ring.mean()) >= 0.45:
                    embedded_lamps += 1
        if embedded_lamps < 1:
            return False, 0

    # 计算木桥面重心所在侧，沿桥面内侧退离水边返回沙滩
    _, xs = np.where(deck_wood[135:290, :] > 0)
    exit_dir = 0
    if len(xs):
        exit_dir = 1 if float(xs.mean()) >= 240.0 else -1
        if not right:
            exit_dir = -exit_dir
    return True, exit_dir


def inspect_pier(image: np.ndarray, right: bool, *, tracking: bool = False) -> PierView:
    """把行进方向统一到右侧。同时识别木坡道、桥柱平台、浮码头、蓝栏杆与桥面滞留。"""
    im = cv2.resize(image, (480, 300), interpolation=cv2.INTER_AREA)
    if not right:
        im = cv2.flip(im, 1)
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    b_ch = im[:, :, 0].astype(np.int16)
    g_ch = im[:, :, 1].astype(np.int16)
    r_ch = im[:, :, 2].astype(np.int16)
    ground = np.s_[207:278, 94:386]
    # 夜里沙地呈低饱和紫色，草地则会偏青；不要把草地当成栈桥出口的水带。
    night_sand = (h >= 132) & (h < 171) & (s >= 34) & (s < 110) & (v >= 32) & (v < 102)
    day_sand = ((h <= 19) | (h >= 173)) & (s > 60) & (v > 65)
    sand = float(np.mean((day_sand | night_sand)[ground]))
    grass = float(np.mean(((h > 30) & (h < 86) & (s > 66) & (g_ch > b_ch + 8))[ground]))
    sea_mask = (
        (h >= 88)
        & (h <= 121)
        & (s > 70)
        & (v >= 42)
        & (v < 238)
        & (b_ch - r_ch >= 24)
        & (g_ch - r_ch >= 18)
        & ((v >= 85) | (s >= 165))
    ).astype(np.uint8)
    sea_mask[:45, :] = sea_mask[176:, :] = 0
    sea_mask[:102, :115] = 0
    sea_mask[120:, 207:273] = 0
    sea = float(cv2.morphologyEx(sea_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).mean())

    exit_side = _front_rail_exit(b_ch, g_ch, r_ch, h, s, right) if grass < .12 and sand >= .22 else 0
    if not right:
        exit_side = -exit_side

    on_deck, deck_exit = _detect_on_deck(gray, h, s, v, b_ch, g_ch, r_ch, sand, grass, right)

    # 木码头与桥柱只存在于非草地海岸（或角色已踩上木桥面时同样必须放行识别）
    if grass < .18 and (sand >= .14 or on_deck):
        sand_mask_g = (day_sand | night_sand)[ground]
        sand_ref = np.median(im[ground][sand_mask_g], axis=0).astype(np.float32) if np.count_nonzero(sand_mask_g) >= 80 else None
        evidence = _dock_visible(h, s, v, b_ch, g_ch, r_ch, gray, right, sand_ref_bgr=sand_ref)
    else:
        evidence = None
    dock = evidence is not None
    dock_ahead = dock and evidence.ahead

    empty = PierView(0., 0., sand, grass, False, sea, exit_side, dock, dock_ahead, on_deck, deck_exit, evidence)
    if sand >= .24 and grass < .12 and (tracking or sea > .009):
        lit = _lit_ramp(b_ch, g_ch, r_ch, h)
        if lit is not None:
            angle, bottom = lit
            return PierView(
                angle if right else -angle,
                bottom,
                sand,
                grass,
                True,
                sea,
                exit_side,
                dock,
                dock_ahead,
                on_deck,
                deck_exit,
                evidence,
            )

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
    edges = cv2.Canny(gray, 12 if night else 25, 33 if night else 62)
    mask = edges & cv2.erode(cv2.dilate(wood, np.ones((3, 3), np.uint8)), np.ones((4, 4), np.uint8))
    mask[:68, :] = 0
    mask[:, :44] = mask[:, 437:] = 0
    mask[115:210, 203:277] = 0
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, 22, minLineLength=33, maxLineGap=5)
    if lines is None:
        return empty
    candidates = []
    for x, y, u, z in lines.reshape(-1, 4):
        if u - x < 32 or abs(int(z - y)) > .9 * (u - x) or (x + u) / 2 < 240:
            continue
        candidates.append((float(np.degrees(np.arctan2(float(z - y), float(u - x)))), (y + z) / 2., x, u))
    if len(candidates) < 4:
        return empty
    # 多根近似平行的板缝分布在不同高度，防止同一条高亮边缘重复投票。
    angles, centers, starts, ends = np.asarray(candidates).T
    mode = max(angles, key=lambda a: np.count_nonzero(abs(angles - a) < 6))
    good = abs(angles - mode) < 7
    levels = centers[good]
    if len(levels) < 4 or np.ptp(levels) < 34 or len(np.unique(np.rint(levels / 10))) < 3:
        return empty
    required = 5 if night else 4
    slopes = np.tan(np.deg2rad(angles))
    for col in range(260, 437, 10):
        crosses = good & (starts <= col) & (ends >= col)
        if np.count_nonzero(crosses) < required:
            continue
        rows = np.sort((centers + slopes * (col - (starts + ends) / 2))[crosses])
        if rows[0] > 156 or np.ptp(rows) < (58 if night else 34):
            continue
        seams = [rows[0]]
        for row in rows[1:]:
            if row - seams[-1] >= 7:
                seams.append(row)
        gaps = np.diff(seams)
        top, bottom = max(0, int(rows[0])), min(300, int(rows[-1]) + 1)
        if not night and wood[top:bottom].mean() > .66:
            continue
        if len(seams) < required:
            continue
        groups = np.lib.stride_tricks.sliding_window_view(gaps, required - 1)
        if np.any(groups.max(axis=1) <= np.minimum(38, groups.min(axis=1) * 2.5)):
            break
    else:
        return empty
    # 密集沙粒和碎浪的散点也会被霍夫变换串成板缝。复核通过该列的连续边缘。
    angle = float(np.median(angles[good]))
    left = max(0, col-65)
    patch = gray[max(0, top-8):bottom+8, left:col+66]
    lines = cv2.createLineSegmentDetector().detect(patch)[0]
    if lines is None:
        return empty
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    slope = np.tan(np.deg2rad(angle))
    valid = (abs(x2-x1) >= 23) & (abs(y2-y1-slope*(x2-x1)) <= .16*abs(x2-x1))
    if valid.sum() < 2 or np.ptp((y1-slope*x1)[valid]) < 12:
        return empty
    angle *= 1 if right else -1
    return PierView(
        angle,
        float(np.max(levels) / 300),
        sand,
        grass,
        True,
        sea,
        exit_side,
        dock,
        dock_ahead,
        on_deck,
        deck_exit,
        evidence,
    )
