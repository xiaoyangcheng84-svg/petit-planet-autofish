"""中央平台专用顺时针巡钓。仅观察持竿画面，不依赖地图定位。"""
from __future__ import annotations

import logging
import math
from pathlib import Path
import time

import cv2
import numpy as np

from petit_fish.vision.fishing_hud import Hud, classify_hud
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.vision.dusk import olive_surface
from petit_fish.vision.pond import extra_water, sunlit_water
from petit_fish.vision.roi import imwrite_unicode
from petit_fish.core.types import FishTargetFilter, FishingMode
from .river import ShoreMotion, shore_tilt
from .platform_edge import corner_heading, flower_corner_detail, flower_corner_heading, paving, post_side

log = logging.getLogger("petit_fish.farm")


class _RecheckHud(Exception):
    """交回钓鱼管线处理卷轮、迟到的咬钩或结算动画，保留当前岸段。"""


class _ChannelLost(ValueError):
    """原地找水失败，可在松开按键后重看一次。"""


class _BankBlocked(ValueError):
    """确认静止或暂时看不清铺装，先释放按键，等待后复核。"""


def _night_bank(hsv):
    """深青池边的暗草和蓝色铺装都会被白天的宽色域误收。先确认本地水色。"""
    if hsv.shape[:2] != (200, 320):
        return None
    pool = cv2.inRange(hsv, (80, 145, 23), (103, 255, 145))
    if cv2.countNonZero(pool[35:95, 68:252]) < .30*60*184:
        return None
    grass = cv2.inRange(hsv, (45, 105, 35), (71, 255, 145))
    if cv2.countNonZero(grass[100:170, 30:280]) < .13*70*250:
        return None
    # 白天阴影下的深水也能通过夜色检查。左后是亮平台，右侧有从前方
    # 连到脚后的整片绿水时，交回日间分割复核，避免把下一岸的水当草。
    platform = cv2.inRange(hsv[132:167, 39:132], (0, 0, 118), (179, 75, 255))
    if cv2.countNonZero(platform) > .55*platform.size:
        channel = cv2.inRange(hsv[78:162, 190:265], (56, 84, 53), (97, 168, 179))
        if np.count_nonzero((channel > 0).mean(axis=0) > .85) >= 58:
            return None
    return pool, grass


def _farm_water(hsv):
    night = _night_bank(hsv)
    if night is not None:
        return night[0]
    water = cv2.inRange(hsv, (73, 108, 23), (113, 255, 169)) | extra_water(hsv)
    dusk = olive_surface(hsv)
    # 白天瀑布下游的水面偏绿，仍有蓝分量。排除黄绿草地和高亮花丛。
    green = sunlit_water(hsv) | cv2.inRange(hsv, (67, 85, 50), (82, 215, 178))
    kernel = np.ones((5, 5), np.uint8)
    water |= cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel)
    # 阴影中的草地色相可达 58，与水面重叠，但成片草地饱和度明显更高。
    # 只在有浅绿水样本时扩展相连水域，避免把孤立的浅色铺装并入水面。
    seed = cv2.inRange(hsv, (57, 48, 63), (80, 144, 185))
    if cv2.countNonZero(seed) < 500:
        return water | dusk
    pale = cv2.inRange(hsv, (51, 45, 58), (80, 144, 189))
    pale = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, kernel)
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(pale)
    support = np.bincount(labels[seed > 0], minlength=len(stats))
    connected = (support >= 500) & (support >= .15*stats[:, cv2.CC_STAT_AREA])
    connected[0] = False
    water[connected[labels]] = 255
    lawn = cv2.inRange(hsv, (25, 149, 48), (62, 255, 255))
    water[cv2.blur(lawn, (7, 7)) >= 140] = 0
    return water | dusk


def _shore_masks(hsv):
    """仅给 320×200 巡岸视图复核光影，不改变鱼影检测和局部隔堤的水色范围。"""
    wet = _farm_water(hsv)
    pool = hsv[60:90:3, 65:249:4]
    # 昼夜交替时，灰绿河水变暗后有可能整片脱离绿色掩码。
    # 先看两侧前方是否都有灰绿色水样，再要求下方有亮雪岸，仅恢复脚前的连通区域。
    if cv2.countNonZero(wet[60:90, 65:249]) < .35*30*184:
        grey = cv2.inRange(pool, (54, 44, 32), (82, 115, 65))
        if min(np.mean(side > 0) for side in (grey[:, :16], grey[:, -16:])) < .65:
            return wet, None
        value = float(np.median(pool[:, :, 2][grey > 0]))
        bank = cv2.inRange(hsv, (102, 34, round(value*1.6)), (122, 108, 255))
        if cv2.countNonZero(bank[120:164, 64:256]) < .32*44*192:
            return wet, None
        front = cv2.inRange(hsv[:134], (52, 42, round(value*.68)), (85, 131, round(value*1.36)))
        front = cv2.morphologyEx(front, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        _, labels = cv2.connectedComponents(front)
        left = np.bincount(labels[60:90, 65:125].ravel())[1:]
        right = np.bincount(labels[60:90, 189:249].ravel())[1:]
        for i, (a, b) in enumerate(zip(left, right), 1):
            if min(a, b) > .48*30*60:
                wet[:134][labels == i] = 255
                return wet, bank
        return wet, None

    # 雪地投影变暗会与青蓝池水重叠，落日下的黄绿色草岸也易并入橄榄色水面。
    # 用前方占多数的水色作参照，只有两侧都能看到连续的近岸才剔除亮岸。
    blue = cv2.inRange(pool, (81, 142, 35), (101, 255, 145))
    olive = cv2.inRange(pool, (25, 118, 30), (38, 183, 95))
    blue_ratio = cv2.countNonZero(blue) / blue.size
    if blue_ratio > .65:
        light = int(np.median(pool[:, :, 2][blue > 0])*1.62)
        bank = cv2.inRange(hsv, (102, 38, max(95, light)), (120, 179, 255))
        if min(cv2.countNonZero(bank[139:166, x:x+60]) for x in (58, 202)) >= .58*27*60:
            bank = cv2.morphologyEx(bank, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            wet[bank > 0] = 0
            return wet, bank
    elif cv2.countNonZero(olive) > .65*olive.size:
        hue, sat, value = np.median(pool[olive > 0], axis=0)
        bank = cv2.inRange(hsv, (round(hue+9), 68, round(value*1.22)),
                           (54, int(sat-14), 210))
        if min(cv2.countNonZero(bank[139:166, x:x+60]) for x in (58, 202)) < .58*27*60:
            return wet, None
        bank = cv2.morphologyEx(bank, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        wet[bank > 0] = 0
        return wet, bank
    # 傍晚或雪夜的暗红棕地砖平台没有宽雪带，蓝白雪沿和砖缝易被宽蓝域误判为水。
    # 仅在前景有青色水域、中景存在成片雪沿且下方有暗地砖时剔除雪沿及紧贴岸边的阴影石沿。
    if blue_ratio >= .25:
        med_v = float(np.median(pool[:, :, 2][blue > 0]))
        med_h = float(np.median(pool[:, :, 0][blue > 0]))
        if med_h <= 98 and med_v <= 105:
            light = int(med_v*1.62)
            bank = cv2.inRange(hsv, (102, 38, max(95, light)), (120, 179, 255))
            brick = cv2.inRange(hsv, (100, 15, 20), (179, 110, 98))
            if cv2.countNonZero(bank[35:175, :]) >= 1800 and cv2.countNonZero(brick[125:195, 25:295]) >= .18*70*270:
                snow_strip = cv2.morphologyEx(bank, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                wet[snow_strip > 0] = 0
                curb_shadow = cv2.inRange(hsv, (103, 95, 23), (120, 185, max(95, light)))
                near_land = cv2.dilate(snow_strip | brick, np.ones((11, 11), np.uint8))
                wet[(curb_shadow > 0) & (near_land > 0)] = 0
                return wet, snow_strip
    # 雪景/做客庭院的蓝光雪角或蓝砖平台在偏青绿池水（H<=98）旁会明显更蓝且更亮；
    # 宽雪岸与暗砖分支都漏掉时，按相对前方池水的色相/亮度差剥离蓝地。
    if blue_ratio >= .50:
        med_h = float(np.median(pool[:, :, 0][blue > 0]))
        med_v = float(np.median(pool[:, :, 2][blue > 0]))
        if med_h <= 98 and med_v <= 110:
            hi_h = max(104, int(round(med_h + 10)))
            hi_v = max(96, int(round(med_v + 16)))
            pool_h_p90 = float(np.percentile(pool[:, :, 0][blue > 0], 90))
            if pool_h_p90 <= hi_h - 4:
                blue_land = cv2.inRange(hsv, (hi_h, 25, hi_v), (126, 255, 255))
                blue_land = cv2.morphologyEx(blue_land, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                if cv2.countNonZero(blue_land[120:190, 20:160]) >= 350:
                    wet = wet.copy()
                    wet[blue_land > 0] = 0
                    return wet, blue_land
    return wet, None


def _tilted_straight_edge(wet):
    """近岸水边左右两段同向大幅斜降且共线时属于斜看直岸，不应判为向右折的拐角。"""
    clean = cv2.morphologyEx(wet, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    y = np.where(clean[:175] > 0, np.arange(175)[:, None], 0).max(axis=0)
    x = np.arange(320)
    valid = (y > 38) & (y < 171) & (x > 25) & (x < 295) & (abs(x - 160) > 22)
    left = valid & (x < 138)
    right = valid & (x > 182)
    if left.sum() < 30 or right.sum() < 30:
        return False
    xl, yl = x[left], y[left]
    xr, yr = x[right], y[right]
    dxl, dxr = xl[:, None] - xl, xr[:, None] - xr
    fl, fr = dxl > 20, dxr > 20
    if fl.sum() < 80 or fr.sum() < 80:
        return False
    sl = float(np.median((yl[:, None] - yl)[fl] / dxl[fl]))
    sr = float(np.median((yr[:, None] - yr)[fr] / dxr[fr]))
    xs, ys = x[valid], y[valid]
    dx = xs[:, None] - xs
    far = dx > 42
    if far.sum() < 150:
        return False
    slope = float(np.median((ys[:, None] - ys)[far] / dx[far]))
    base = ys - slope * xs
    inlier = float((abs(base - np.median(base)) < 6).mean())
    angle = float(-np.degrees(np.arctan(slope / .75)))
    return bool(sl >= .22 and sr >= .22 and abs(sl - sr) <= .30 and inlier >= .72 and abs(angle) >= 20)


def grass_bank_angle(image):
    """只拟合近岸水面下紧贴草地的交界，避开瀑布的白边及远岸。"""
    hsv = cv2.cvtColor(cv2.resize(image, (320, 200)), cv2.COLOR_BGR2HSV)
    night = _night_bank(hsv)
    if night is not None:
        wet, grass = night
    else:
        grass = cv2.inRange(hsv, (23, 78, 65), (56, 255, 255)) | cv2.inRange(
            hsv, (56, 149, 48), (62, 255, 255))
        wet = _farm_water(hsv)
    if cv2.countNonZero(grass[112:170, 52:268]) < 650:
        return None
    grass[wet > 0] = 0
    # 允许草沿少量锯齿，但交界上下必须各有一段连续水面和草地。
    tops = cv2.blur(wet, (5, 9)) > 165
    bases = cv2.blur(grass, (5, 9)) > 165
    seam = tops[60:166] & bases[71:177]
    x = np.flatnonzero(seam.any(axis=0))
    x = x[(x > 28) & (x < 292) & (abs(x-160) > 21)]
    if x.size < 35:
        return None
    y = 170 - np.argmax(seam[::-1, x], axis=0)
    dx = x[:, None] - x
    far = dx > 20
    if far.sum() < 100:
        return None
    slope = np.median((y[:, None] - y)[far]/dx[far])
    base = y - slope*(x-160)
    center = np.median(base)
    if not (72 < center < 139 and np.mean(abs(base-center) < 4) >= .73):
        return None
    return float(-np.degrees(np.arctan(slope/.75)))


def _bank_view_detail(image, *, stalled=False):
    """检测面前的水和右后方的连续水域，并返回触发来源用于日志排障。"""
    small = cv2.resize(image, (320, 200), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    wet = _shore_masks(hsv)[0]
    water = wet > 0
    # 横堤会在中央遮住部分水面，分别看角色左右两侧。
    sides = water[35:128, np.r_[68:128, 192:252]]
    front = sides.mean()
    rows = np.where(sides, np.arange(35, 128)[:, None], 0).max(axis=0)
    edge = float(np.percentile(rows, 75))/200 if front > .045 else 0.
    right = water[137:162, 176:286].mean(axis=0)
    # 只看有连续水色的列，允许深绿草地上有一小块蓝花或阴影。
    left = water[137:162, 36:135].mean(axis=0)
    behind = (left > .55).mean()
    lawn = cv2.inRange(hsv[137:162, 36:135], (25, 149, 48), (62, 255, 255))
    dry_left = behind < .10 or (behind < .20 and cv2.countNonZero(lawn) > .60*lawn.size)
    # 仅在横移受阻时容许鱼竿、角色遮住少量右侧水面，左后方仍必须是陆地。
    near_cols, total_cols = (9, 56) if stalled else (12, 69)
    corner = (dry_left and (right[:46] > .60).sum() >= near_cols
              and (right > .55).sum() >= total_cols and water[93:134, 212:277].mean() > .46)
    source = "geometry" if corner else ""
    if not corner and front > .40 and edge >= .56:
        night = _night_bank(hsv)
        if night is not None and corner_heading(*night) is not None:
            return True, edge, float(front), "night_corner"
        heading, flower_src = flower_corner_detail(hsv, water, stalled=stalled)
        if heading is not None:
            if flower_src in ("right_snow_flower", "flower_blended") and _tilted_straight_edge(wet):
                return False, edge, float(front), ""
            return True, edge, float(front), flower_src
    # 镜头斜对木桩或隔堤时，普通直岸也会让右后方全是水。先沿草岸回正。
    if corner and water[35:110, 68:128].mean() < .33:
        if _oblique_bank(image):
            return False, edge, float(front), ""
        angle = grass_bank_angle(image)
        if (angle is not None and abs(angle) >= 25) or (
                water[35:110, 68:128].mean() < .12 and np.mean(olive_surface(hsv) > 0) > .12):
            return False, edge, float(front), ""
    if corner and _tilted_straight_edge(wet):
        return False, edge, float(front), ""
    return bool(corner), edge, float(front), source


def bank_view(image, *, stalled=False):
    """检测面前的水和右后方的连续水域，避开人物、右下角工具栏及横堤。"""
    return _bank_view_detail(image, stalled=stalled)[:3]


def _channel_visible(edge, front):
    # 仅有远处的一小块池水，或人物和工具栏的蓝色碎片，不足以指导行走。
    return front >= .09 and edge >= .28


def _on_patrol_strip(image):
    line = paving(image, spanning=True)
    return bool(line and abs(line[0]) < 7 and .59 <= line[1] <= .72)


def _inland_strip(image, view):
    """白线在脚前且线外有水。水线本身会被另一侧的水帘或草丛扰动。"""
    corner, edge, front = view
    if corner or not (.29 <= edge <= .54 and front >= .16):
        return None
    line = paving(image, spanning=True)
    if line is None:
        return None
    angle, row = line
    if abs(angle) > 18 or row >= .60 or not .025 <= row-edge <= .20:
        return None
    return angle, float(row)


def on_divider_lip(image):
    """隔堤就在脚边，两侧水面都延伸到了角色身后。单侧有水的真拐角不触发。"""
    hsv = cv2.cvtColor(cv2.resize(image, (320, 200)), cv2.COLOR_BGR2HSV)
    wet = _farm_water(hsv) > 0
    if min(wet[129:138, 47:98].mean(), wet[129:138, 222:273].mean()) < .65:
        return False
    strip = hsv[64:122, 94:226]
    wall = ((strip[:, :, 2] > 179) & (strip[:, :, 1] < 146)).mean(axis=0)
    return bool((wall > .75).sum() >= 11)


def divider_side(image):
    """隔堤接近或刚移过人物时，返回要斜看墙根的方向。要求堤的两侧都有水。"""
    small = cv2.resize(image, (320,200),interpolation=cv2.INTER_LINEAR)
    full = cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    hsv = full[57:95]
    wet = _farm_water(hsv) > 0
    wall = ((hsv[:,:,2] > 185) & (hsv[:,:,1] < 146)).mean(axis=0)
    for side in (-1, 1):
        step = -side
        front, strip = wet[:, ::step], wall[::step]
        if ((strip[91:131] > .62).sum() >= 10 and front[:,131:145].mean() > .5
                and front[:,44:75].mean() > .40 and front[:,184:232].mean() > .40):
            return side
    return post_side(full)


def side_channel(image):
    """人物朝向鱼塘但镜头沿岸时，优先寻找左右任一侧的大片水面。"""
    small = cv2.resize(image, (320, 200), interpolation=cv2.INTER_LINEAR)
    wet = _farm_water(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    wet = cv2.morphologyEx(wet, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    left, middle, right = (wet[60:131, x:x+52].mean() for x in (9, 134, 259))
    if middle < .10 and max(left, right) > .12 and min(left, right) < .055:
        return 1 if right > left else -1
    return 0


def _oblique_bank(image):
    """木桩前镜头几乎顺着岸走时，横穿画面的隔堤不能拿来定向。"""
    hsv = cv2.cvtColor(cv2.resize(image, (320, 200)), cv2.COLOR_BGR2HSV)
    night = _night_bank(hsv)
    if night is None:
        wet = cv2.inRange(hsv, (80, 140, 23), (103, 255, 145))
        grass = cv2.inRange(hsv, (45, 105, 35), (71, 255, 145))
    else:
        wet, grass = night
    for sign in (1, -1):
        land = grass[60:140, ::sign][:, 30:125]
        near = wet[120:167, ::sign][:, 212:276]
        if (np.mean(land > 0) > .55 and np.mean(near > 0) > .42
                and np.mean(wet[45:108, ::sign][:, 54:121] > 0) < .10):
            return sign
        # 近乎纵向的铺装能穿过木桩旁的遮挡。对面必须是陆地，水道必须在同一侧。
        if (np.mean(wet[45:110, ::sign][:, 196:290] > 0) > .55
                and np.mean(wet[45:110, ::sign][:, 30:124] > 0) < .12
                and np.mean(land > 0) > .32):
            line = paving(image)
            if line and abs(line[0]) >= 60:
                return sign
    return 0


def bank_angle(image):
    """斜对水面起步时，利用水域近边缘回正。用左右分段中位数避开角色、隔堤。"""
    small = cv2.resize(image, (320, 200), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    wet = _farm_water(hsv)
    wet = cv2.morphologyEx(wet, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    y = np.where(wet[:171] > 0, np.arange(171)[:, None], 0).max(axis=0)
    x = np.arange(320)
    valid = (y > 40) & (y < 168) & (x > 34) & (x < 286) & (abs(x-160) > 32)
    if valid.sum() < 54:
        return None
    xs, ys = x[valid], y[valid]
    dx = xs[:, None]-xs
    far = dx > 42
    if far.sum() < 150:
        return None
    slope = np.median((ys[:, None]-ys)[far]/dx[far])
    base = ys-slope*xs
    if (abs(base-np.median(base)) < 4).mean() < .68:
        return None
    return float(-np.degrees(np.arctan(slope/.75)))


class FarmPatrol(ShoreMotion):
    _RETREAT_LIMIT = .64
    _CORNER_DX = 90*20

    def __init__(self, ctx):
        self.ctx = ctx
        self.high_bank = self.pending_jump = self.resume_walk = False
        self.aim_turn = self.attempts = self.corners = 0
        self.elapsed = self.lost = self.far = 0.
        self.last_check = 0.
        self.at_corner = 0
        self.reason = ""
        self.trial = self.lap_complete = False
        self.signature = None
        self.sample_at = self.last_recovery = 0.
        self.retries = 0
        self.trial_times = []
        self.turn_dx = None
        self.moving_since = None
        self.locked_at = None
        self.catches_at_lock = 0
        self.avoid = []
        self.corner_misses = 0
        self.next_check = 0.
        self.peek_after = {-1: 0., 1: 0.}
        self.peek_side = 0
        self.retreat_left = self._RETREAT_LIMIT
        self.progress_samples = self.bypasses = 0
        self.clearance_until = 0.
        self.grass_check_at = 0.
        self.channel_rechecks = 0
        self.rest_rounds = 0
        self.blocked_reviews = 0
        self.waiting_for_bank = False
        self.try_side_step = False
        self.corner_stalled = False

    def _wait_hud(self, hud):
        """收竿动画较长时也交给沿海的新鱼图鉴处理器，已结算的鱼不重复计数。"""
        ctx = self.ctx
        deadline = time.perf_counter()+3.
        ready = 0
        while time.perf_counter() < deadline and ctx.wait_interruptible(.09):
            frame = ctx.grab_frame()
            if frame is None:
                raise _RecheckHud
            current = classify_hud(frame)
            if current in (Hud.REEL, Hud.CAST):
                raise _RecheckHud
            ready = ready+1 if current == hud else 0
            if ready >= 2:
                ctx.recent_reel_lost_hud_at = 0.
                return frame
            if current == Hud.UNKNOWN:
                summary = getattr(ctx, "friend_summary", None)
                if summary is not None and summary.handle(ctx, frame) is True:
                    raise _RecheckHud
                stamp = ctx.recent_reel_lost_hud_at
                if stamp:
                    deadline = max(deadline, stamp+ctx.new_fish_dialog._POST_REEL_WINDOW_SEC)
                if ctx.new_fish_dialog.handle(ctx, frame, count_catch=ctx.stats.catches == self.catches_at_lock):
                    deadline = time.perf_counter()+3.
        raise _RecheckHud

    def select_target(self, result, frame, previous=None):
        if not result.hit:
            return
        now = time.perf_counter()
        self.avoid = [(pt, end) for pt, end in self.avoid if end > now]
        candidates = result.detail["candidates"]
        if self.ctx.config.mode == FishingMode.FARM:
            # 站在当前岸段能抛到才停步。斜前方的远鱼留到横移靠近后再锁。
            candidates = [c for c in candidates if math.hypot(
                .8*(c.center[0]-frame.width/2)/frame.height, .65-c.center[1]/frame.height
            ) <= .44]
        dense = len(candidates) >= 4
        def rank(candidate):
            # 二次确认跟住同一目标，初次选择优先直前方、较少转镜即可够到的鱼。
            x, y = candidate.center
            prior = math.dist(candidate.center, previous)/frame.width if previous else 1.
            gold = candidate.is_gold and self.ctx.config.fish_shadow.filter_mode != FishTargetFilter.ALL
            cost = abs(x/frame.width-.5) + .65*abs(y/frame.height-.36)
            if dense:
                # 先挑可以分辨出鱼身的目标，降低镜头拉近后钩落在两鱼之间的概率。
                cost += .08*(candidate.label == "shoal") + .10*(y < frame.height*.24)
            same = prior <= (.045 if dense else .08)
            return (not same, prior if same else 0., not gold, cost)
        skip_radius = frame.width*(.032 if dense else .065)
        best = None
        for candidate in sorted(candidates, key=rank):
            if any(math.dist(candidate.center, pt) <= skip_radius for pt, _ in self.avoid):
                continue
            if (self.ctx.config.mode == FishingMode.FARM and not candidate.is_gold
                    and candidate.label == "fish_shadow"):
                # 木桩和平台角的投影也会通过全图暗斑检测。要能在原位跟到鱼身才停步。
                body = follow_shadow(frame, candidate.center, river=True, farm=True)
                if body is None or math.dist(body, candidate.center) > .045*frame.width:
                    continue
            best = candidate
            break
        if best is None:
            result.hit = False
            return
        result.box, result.score = best.box, best.confidence
        result.detail.update(best=best, is_gold=best.is_gold)

    def _lock(self):
        ctx = self.ctx
        self.locked_at = ctx.target_fish.center
        self.signature = None
        self.catches_at_lock = ctx.stats.catches
        # 落差只影响当前偏低的目标，复用高岸抛竿，避免额外往岸外走。
        self.high_bank = self.locked_at[1] > .51*ctx.last_frame.height
        ctx.stats.spots_visited += 1
        ctx.publish_state()
        self.resume_walk = True
        return True

    def _ready(self):
        frame = self.ctx.grab_frame()
        if frame is None or classify_hud(frame) != Hud.READY:
            raise _RecheckHud
        return frame

    def _rotate(self, degrees, *, temporary=False):
        # 当前游戏灵敏度实测约 20 鼠标单位/度。分帧转向，随后用直岸纠偏。
        ctx = self.ctx
        self.signature = None
        remaining = round(degrees*20)
        cap = ctx.config.navigation.max_turn_dx_per_step
        while remaining:
            if ctx.is_stopped() or ctx.engine.is_paused:
                raise ValueError("已中断转向。")
            self._ready()
            if ctx.is_stopped() or ctx.engine.is_paused:
                raise ValueError("已中断转向。")
            dx = max(-cap, min(cap, remaining))
            ctx.input.move_relative(dx, 0)
            if temporary:
                self.aim_turn += dx
            ctx.character_facing = "unknown"
            remaining -= dx
            if not ctx.wait_interruptible(.055 if remaining else .21):
                raise ValueError("已中断转向。")

    def _align(self):
        ctx = self.ctx
        frame = self._ready()
        side = _oblique_bank(frame.image)
        if side:
            if not ctx.wait_interruptible(.09):
                raise _RecheckHud
            frame = self._ready()
            if side == _oblique_bank(frame.image):
                log.info("中央渔场 · 水道偏在%s侧，停步转镜复查", "右" if side > 0 else "左")
                line = paving(frame.image)
                self._rotate((65 if line and abs(line[0]) >= 60 else 38)*side)
                frame = self._ready()
                if _oblique_bank(frame.image):
                    raise _ChannelLost("转镜后仍只看见侧面水道，已停步。")
        if bank_view(frame.image)[0]:
            return frame
        # 铺装稳定时，优先使用脚下的长直线。墙根、远岸和瀑布不参与定向。
        line = paving(frame.image, spanning=True)
        if line and line[1] is not None and .49 < line[1] < .83 and bank_view(frame.image)[2] > .16:
            if abs(line[0]) > 3.5:
                correction = line[0] if abs(line[0]) <= 18 else math.copysign(18., line[0])
                log.info("中央渔场 · 沿平台铺装回正 %+.1f°", correction)
                self._rotate(correction)
                frame = self._ready()
            return frame
        # 木桩旁的瀑布和脚边草岸斜率相反，优先用脚下这一边定向。
        angle = grass_bank_angle(frame.image)
        if angle is not None:
            if abs(angle) > 3.:
                log.info("中央渔场 · 沿近岸草边回正 %.1f°", -angle)
                self._rotate(float(np.clip(-angle, -48, 48)))
                frame = self._ready()
            return frame
        side = side_channel(frame.image)
        if side and bank_view(frame.image)[2] < .21:
            log.info("中央渔场 · 水道在%s侧，自动转向", "右" if side > 0 else "左")
            self._rotate(64*side)
            frame = self._ready()
        angle = bank_angle(frame.image)
        if angle is None and not bank_view(frame.image)[0]:
            angle = shore_tilt(frame, ctx.config.fish_shadow)
        if angle is not None and 2.4 < abs(angle) <= 55:
            log.info("中央渔场 · 直岸回正 %.1f°", -angle)
            self._rotate(-angle)
            frame = self._ready()
        return frame

    def _step(self, key, seconds):
        ctx = self.ctx
        self.signature = None
        if ctx.is_stopped() or ctx.engine.is_paused:
            raise ValueError("移动已中断。")
        if not ctx.coastline_navigator._hold_keys([key], seconds, with_sprint=False):
            raise ValueError("移动已中断。")
        ctx.character_facing = "unknown"
        if not ctx.wait_interruptible(.14):
            raise ValueError("移动已中断。")

    def _find_channel(self):
        """水道离开视野时原地找回，未确认前禁止继续往平台内走。"""
        previous = 0
        for heading in (32, 67, -32, -67, 0):
            self._rotate(heading - previous)
            previous = heading
            frame = self._ready()
            _, edge, front = bank_view(frame.image)
            if front >= .13 and edge >= .32:
                # 水花和角色的短暂遮挡会让单帧误判。复核后再回正，回正后也要看得见水道。
                if not self.ctx.wait_interruptible(.08):
                    raise _RecheckHud
                _, edge, front = bank_view(self._ready().image)
                if not _channel_visible(edge, front):
                    continue
                frame = self._align()
                _, edge, front = bank_view(frame.image)
                if not _channel_visible(edge, front):
                    raise _ChannelLost("回正后未确认水道，已停步。")
                self.signature = None
                self.lost = self.far = 0.
                log.info("中央渔场 · 原地找回水道，转镜 %+d°", heading)
                return frame
        raise _ChannelLost("原地转镜复查后仍未看到水道，已停步。")

    def _back_off(self, frame, steps):
        """一次受阻只允许有限退距，绕行、钓鱼和再次撞墙都不能重置额度。"""
        key = self.ctx.config.navigation.move_back_key
        for _ in range(steps):
            corner, edge, front = bank_view(frame.image)
            if corner or front < .09 or edge < .56 or self.retreat_left < .07:
                break
            if not on_divider_lip(frame.image) and edge < .60:
                break
            seconds = min(.22, self.retreat_left)
            self.retreat_left -= seconds
            self._step(key, seconds)
            frame = self._ready()
        return frame

    def _regain_strip(self, frame):
        """停步复核，分段走回白线。只有白线向脚下移动才继续，不以水纹变化判定位移。"""
        cfg = self.ctx.config.navigation
        first = _inland_strip(frame.image, bank_view(frame.image))
        if first is None or self.turn_dx not in (None, self._CORNER_DX):
            return frame
        if not self.ctx.wait_interruptible(.16):
            raise _RecheckHud
        frame = self._ready()
        line = _inland_strip(frame.image, bank_view(frame.image))
        if line is None:
            return frame
        if abs(line[1]-first[1]) > .036 or abs(line[0]-first[0]) > 5:
            raise _BankBlocked("白线还在移动，等待视角稳定")
        if abs(line[0]) > 4.:
            self._rotate(line[0])
            frame = self._ready()
            if _on_patrol_strip(frame.image) and _channel_visible(*bank_view(frame.image)[1:]):
                return frame
            line = _inland_strip(frame.image, bank_view(frame.image))
            if line is None or abs(line[0]) > 6:
                raise _BankBlocked("回正后重新确认白线")
        if self.try_side_step and self.turn_dx is None:
            self.try_side_step = False
            # 正面被花坛角挡住时从来路侧换一个落脚点。不能无限向左累积位移。
            self._step(cfg.move_left_key, .18)
            if not self.ctx.wait_interruptible(.22):
                raise _RecheckHud
            frame = self._ready()
            line = _inland_strip(frame.image, bank_view(frame.image))
            if line is None or abs(line[0]) > 6:
                raise _BankBlocked("侧移后重新确认岸边")
        start = row = line[1]
        log.info("中央渔场 · 偏向平台内侧，白线 %.1f%%，先走回巡岸位置", row*100)
        for _ in range(4):
            self._step(cfg.move_forward_key, min(.22, max(.08, (.645-row)*1.65)))
            # 高延迟下松键后画面可能尚未更新。重看一次再决定是否要继续按键。
            for delay in (.12, .32):
                if not self.ctx.wait_interruptible(delay):
                    raise _RecheckHud
                frame = self._ready()
                corner, edge, front = bank_view(frame.image)
                if corner:
                    return frame
                if not _channel_visible(edge, front):
                    raise _ChannelLost("返回白线时水道被遮挡")
                line = paving(frame.image, spanning=True)
                if line and abs(line[0]) <= 7 and line[1] >= row+.008:
                    break
            else:
                self.try_side_step = self.rest_rounds in (0, 2)
                raise _BankBlocked("靠岸后白线未向脚下移动")
            row = float(line[1])
            if row >= .60:
                self.signature = None
                self.far = self.lost = self.at_corner = 0
                if row-start >= .025:
                    self.retries = self.bypasses = self.progress_samples = 0
                    self.last_recovery = self.elapsed
                    # 后退额度仍须由后续横移的真实地形变化恢复。
                self.clearance_until = self.elapsed+.35
                log.info("中央渔场 · 已回到巡岸位置，白线 %.1f%%，水线 %.1f%%", row*100, edge*100)
                return frame
        raise _BankBlocked("靠岸步数已用完，等待复查铺装")

    def _pass_obstacle(self, frame, steps, duration):
        """绕障横移前后都看水道，看到转角即停。横移期间不往前贴回隔堤。"""
        self.far = 0.
        self.clearance_until = self.elapsed + .65
        self.peek_after = {-1: self.clearance_until, 1: self.clearance_until}
        for n in range(steps+1):
            corner, edge, front = bank_view(frame.image, stalled=True)
            if corner:
                break
            if not _channel_visible(edge, front):
                return self._find_channel()
            if n < steps:
                self._step(self.ctx.config.navigation.move_right_key, duration)
                frame = self._ready()
        return self._regain_strip(frame)

    def _review_blockage(self, frame):
        """绕障用尽后停在原地。回摆中的单帧可能遮挡下一岸，用稳定画面复核。"""
        seen = 0
        for attempt in range(3):
            if attempt:
                if not self.ctx.wait_interruptible(.14):
                    raise _RecheckHud
                frame = self._ready()
            corner, edge, front = bank_view(frame.image, stalled=True)
            if (self.turn_dx is None and corner and _channel_visible(edge, front)
                    and not on_divider_lip(frame.image)):
                seen += 1
                if seen >= 2:
                    # 已回到原朝向，从零开始扫角。不要再按一次横移键。
                    self.turn_dx = self.corner_misses = 0
                    self.blocked_reviews = 0
                    log.info("中央渔场 · 停步复核确认转角，原地扫鱼后进入下一岸")
                    return frame
        self.blocked_reviews += 1
        if self.blocked_reviews in (1, 4) or (self.blocked_reviews - 1) % 10 == 0:
            archiver = getattr(self.ctx, "archiver", None)
            if archiver is not None and isinstance(frame.image, np.ndarray):
                try:
                    archiver.archive_error("FarmBankBlocked", frame.image)
                except Exception:
                    pass
        raise _BankBlocked(f"两次绕障后地形仍未移动，停步复核未确认转角（{seen}/3 帧，"
                         f"前方水面 {front:.0%}）")

    def _bypass(self, frame):
        """连续受阻时先沿来路离开凹口，再从平台内侧绕行。按画面分段移动。"""
        ctx = self.ctx
        cfg = ctx.config.navigation
        self.far = self.lost = 0.
        self.last_recovery = self.elapsed
        self.retries = self.at_corner = self.progress_samples = 0
        self.signature = None
        self.peek_after = {-1: self.elapsed+.75, 1: self.elapsed+.75}
        self.next_check = self.elapsed+.75
        corner, edge, front = bank_view(frame.image)
        if corner:
            return frame
        if not _channel_visible(edge, front):
            return self._find_channel()
        # 反复受阻时先看右侧，不能把被墙角/角色挡住的下一岸一直当作隔堤。
        if self.turn_dx is None and not on_divider_lip(frame.image):
            # 首次沿用 32°/48°/20° 探测；连续停步复核失败后轮换角度，避免永远卡在单一 20° 视角。
            if self.bypasses >= 2 and self.blocked_reviews >= 1:
                angle = (32, 48, 20)[(self.blocked_reviews - 1) % 3]
            else:
                angle = (32, 48, 20)[min(self.bypasses, 2)]
            self._rotate(angle)
            probe = self._ready()
            right, _, water = bank_view(probe.image, stalled=True)
            if right and water >= .14 and not on_divider_lip(probe.image):
                if not ctx.wait_interruptible(.09):
                    raise _RecheckHud
                confirm = self._ready()
                right, _, water = bank_view(confirm.image, stalled=True)
                if right and water >= .14 and not on_divider_lip(confirm.image):
                    log.info("中央渔场 · 右侧复核确认岸角，继续转向下一岸")
                    self.turn_dx = angle*20
                    self.corner_misses = 0
                    self.blocked_reviews = 0
                    return confirm
            self._rotate(-angle)
            frame = self._ready()
        if self.bypasses >= 2:
            return self._review_blockage(frame)
        corner, edge, front = bank_view(frame.image)
        if corner:
            return frame
        if not _channel_visible(edge, front):
            return self._find_channel()
        self.bypasses += 1
        log.info("中央渔场 · 连续受阻，沿原岸短移绕障")
        ctx.stats.unstuck_recoveries += 1
        if self.bypasses == 1:
            self._step(cfg.move_left_key, .30)
            frame = self._ready()
        return self._pass_obstacle(self._back_off(frame, 2), 3, .30)

    def _approach(self, frame, *, stuck=False):
        ctx = self.ctx
        cfg = ctx.config.navigation
        if self.turn_dx in (None, self._CORNER_DX) and self.off_strip(frame):
            return self._regain_strip(frame)
        lip = on_divider_lip(frame.image)
        if stuck or (lip and not self.bypasses and self.elapsed >= self.clearance_until):
            if self.retries >= 2 or self.bypasses:
                return self._bypass(frame)
            self.retries += 1
            self.progress_samples = 0
            self.signature = None
            self.last_recovery = self.elapsed
            ctx.stats.unstuck_recoveries += 1
            corner, edge, water = bank_view(frame.image)
            if corner:
                return frame
            if not _channel_visible(edge, water):
                return self._find_channel()
            line = paving(frame.image, spanning=True) if stuck and not lip and .44 <= edge < .60 else None
            if line and .64 <= line[1] <= .79 and abs(line[0]) < 8 and self.retreat_left >= .15:
                # 木桩旁水线可能只有半屏。旧逻辑不退步就再次按右，仍会撞在同一根桩上。
                self.retreat_left -= .15
                log.info("中央渔场 · 铺装旁受阻，向平台内侧让开木桩")
                self._step(cfg.move_back_key, .15)
                return self._pass_obstacle(self._ready(), 3, .24)
            if lip or edge >= .55:
                log.info("中央渔场 · 退回平台绕过隔堤，第 %d 次", self.retries)
                if self.retries > 1:
                    # 先沿原路退开墙角，解除贴墙后再向平台内侧走。
                    self._step(cfg.move_left_key, .20)
                    frame = self._ready()
                return self._pass_obstacle(self._back_off(frame, 2 if lip else 1), 2, .36)
            log.info("中央渔场 · 内侧受阻，向左退开后重新靠岸")
            self._step(cfg.move_left_key, .32)
            frame = self._ready()
        for _ in range(3):
            corner, edge, front = bank_view(frame.image)
            if corner:
                break
            if not _channel_visible(edge, front):
                return self._find_channel()
            # 保持在平台上。水线已经接近抛竿范围时不因几像素的波动向前挪。
            if edge >= .50 or (not stuck and (self.elapsed < self.clearance_until or
                                             (edge >= .42 and _on_patrol_strip(frame.image)))):
                break
            self._step(cfg.move_forward_key, min(.25, .055+(.50-edge)*.94))
            frame = self._ready()
            corner, new_edge, front = bank_view(frame.image)
            if corner:
                return frame
            if not _channel_visible(new_edge, front):
                return self._find_channel()
            if new_edge <= edge+.015:
                if not stuck:
                    return self._approach(frame, stuck=True)
                break
        self.signature = None
        self.far = 0.
        return frame

    def _stationary(self, image, elapsed):
        if self.signature is not None and elapsed-self.sample_at < .62:
            return False
        nav = self.ctx.coastline_navigator
        current = nav._scene_signature(image)
        prior, self.signature = self.signature, current
        self.sample_at = elapsed
        if prior is None:
            return False
        diff = cv2.absdiff(prior, current)
        # 只累计正常向右横移时的地形变化。转镜、绕障步和钓鱼会先清掉比对基准。
        # 排除任务栏和人物区域，水纹晃动及少数游鱼不能单独补回后退额度。
        diff[:19, :34] = 0
        diff[23:65, 55:93] = 0
        changed = np.mean(diff >= 18)
        if changed >= .055 and diff.mean() > 5:
            self.progress_samples += 1
            if self.progress_samples >= 2 and elapsed-self.last_recovery >= 2.5:
                self.retries = self.bypasses = 0
                self.rest_rounds = 0
                self.blocked_reviews = 0
                self.try_side_step = False
                self.retreat_left = self._RETREAT_LIMIT
            return False
        self.progress_samples = 0
        return changed < .025 and (diff.mean() < 3.8 or nav._scene_similarity(prior, current) > .97)

    def off_strip(self, frame):
        return _inland_strip(frame.image, bank_view(frame.image)) is not None

    def watch(self, frame, dt):
        corner, edge, front = bank_view(frame.image)
        if not corner and _oblique_bank(frame.image):
            self.at_corner = 0
            self.reason = "align"
            return True
        elapsed = self.elapsed + dt
        step = max(0., min(.25, elapsed-self.last_check))
        self.last_check = elapsed
        self.at_corner = self.at_corner+1 if corner else 0
        visible = _channel_visible(edge, front)
        self.lost = self.lost+step if not visible else 0.
        self.far = self.far+step if visible and edge < .475 else 0.
        # 首岸允许任意位置起步。转过角后短暂防重入，不在岸角补走剩余步数。
        can_turn = not self.corners or elapsed >= 2.5
        if self.at_corner >= 2 and can_turn:
            self.reason = "corner"
        elif not visible:
            if self.lost > .55:
                self.reason = "lost"
            return bool(self.reason)
        elif _inland_strip(frame.image, (corner, edge, front)):
            self.reason = "strip"
        elif (not corner and not self.retries and not self.bypasses and elapsed >= self.clearance_until
              and edge >= .63 and on_divider_lip(frame.image)):
            self.reason = "stuck"
        elif not corner and self._stationary(frame.image, elapsed):
            self.reason = ("check_corner" if can_turn and front >= .10 and
                           bank_view(frame.image, stalled=True)[0] and not on_divider_lip(frame.image)
                           else "stuck")
        elif (self.far > .38 and not corner and elapsed >= self.clearance_until
              and (edge < .42 or not _on_patrol_strip(frame.image))):
            self.reason = "near"
        elif not corner and (side := divider_side(frame.image)) and elapsed >= self.peek_after[side]:
            self.reason = "peek"
            self.peek_side = side
            self.peek_after[side] = elapsed+1.6
        if not self.reason and not corner and elapsed >= self.grass_check_at:
            self.grass_check_at = elapsed + .38
            line = paving(frame.image, spanning=True)
            angle = line[0] if line and line[1] is not None else grass_bank_angle(frame.image)
            if angle is not None and abs(angle) >= 7:
                self.reason = "align"
            elif angle is None and elapsed >= self.next_check and edge >= .49:
                self.next_check = elapsed+1.25
                angle = bank_angle(frame.image)
                if angle is not None and (5.5 if edge < .63 else 10.) < abs(angle) < 24:
                    self.reason = "align"
        return bool(self.reason)

    def _peek(self):
        """在隔堤来去两侧分别探看，镜头的临时偏移与瞄准位移一起归还。"""
        nav = self.ctx.coastline_navigator
        side = self.peek_side
        log.info("中央渔场 · 向%s侧探看隔堤鱼影", "右" if side > 0 else "左")
        for delta in (10, 8):
            self._rotate(side*delta, temporary=True)
            if nav.patrol_step_until_fish(.95, 0., farm=self, stationary=True):
                return self._lock()
            if delta == 10:
                frame = self._ready()
                # 第一次侧看后柱子仍在该侧才继续，避免越过墙根或误扫下一岸。
                if divider_side(frame.image) != side or bank_view(frame.image)[0]:
                    break
        self._restore_view()
        if not self.ctx.wait_interruptible(.13):
            raise _RecheckHud
        return False

    def _save_turn_debug(self, image, source):
        try:
            archiver = getattr(self.ctx, "archiver", None)
            log_dir = getattr(archiver, "log_dir", None)
            if not isinstance(log_dir, Path) or not isinstance(image, np.ndarray):
                return
            folder = log_dir / "turn_debug"
            folder.mkdir(parents=True, exist_ok=True)
            tag = (source or "unknown").replace(":", "_")
            path = folder / f"turn_{self.corners+1}_{tag}_{time.time_ns()}.png"
            imwrite_unicode(path, image)
            files = sorted(folder.glob("turn_*.png"), key=lambda p: p.stat().st_mtime)
            for old in files[:-40]:
                old.unlink(missing_ok=True)
        except Exception:
            pass

    def _turn_corner(self, scan=True):
        ctx = self.ctx
        if self.turn_dx is None:
            self.turn_dx = 0
            self.corner_misses = 0
            stalled = self.corner_stalled
            self.corner_stalled = False
            frame = self._ready()
            source = ""
            if isinstance(frame.image, np.ndarray):
                source = _bank_view_detail(frame.image, stalled=stalled)[3]
                hsv = cv2.cvtColor(cv2.resize(frame.image, (320, 200)), cv2.COLOR_BGR2HSV)
                night = _night_bank(hsv)
                heading = corner_heading(*night) if night else None
                if heading is None:
                    heading = flower_corner_heading(hsv, _shore_masks(hsv)[0] > 0, stalled=stalled)
                if heading is not None:
                    self.turn_dx = round(20*heading)
                    log.info("中央渔场 · 已斜入拐角 %.1f°，只转剩余角度", heading)
                self._save_turn_debug(frame.image, f"{'stalled_' if stalled else ''}{source or 'none'}")
            ctx.publish_preview(frame, [], stage="FarmTurn")
            log.info("中央渔场 · 第 %d 个拐角，本段横移 %.2f 秒（触发=%s）",
                     self.corners+1, self.elapsed, f"{'stalled:' if stalled else ''}{source or 'none'}")
        # 离开原岸前、经过弯心时和转到下一岸后都检查鱼影。钓完从停下的角度续转。
        total = self._CORNER_DX
        if self.turn_dx >= total:
            # 上次已转完，可能在确认新岸站位时中断。先完成靠岸。
            scan = False
        while True:
            if ctx.is_stopped() or ctx.engine.is_paused:
                return False
            if scan and self.corner_misses < 2 and ctx.coastline_navigator.patrol_step_until_fish(.95, 0., farm=self, stationary=True):
                return self._lock()
            if self.turn_dx >= total:
                break
            target = min(total, self.turn_dx+total//4)
            while self.turn_dx < target:
                self._ready()
                if ctx.is_stopped() or ctx.engine.is_paused:
                    return False
                cap = ctx.config.navigation.max_turn_dx_per_step
                speed = .42+.58*math.sin(math.pi*self.turn_dx/total)
                dx = min(target-self.turn_dx, max(1, round(cap*speed)))
                ctx.input.move_relative(dx, 0)
                self.turn_dx += dx
                ctx.character_facing = "unknown"
                if not ctx.wait_interruptible(.08 if self.turn_dx == target else .032):
                    return False
            self.avoid.clear()
            self.corner_misses = 0
        # 镜头停稳后再确认水道。过渡帧丢失时保留已经转过的角度，避免重复右转。
        frame = self._align()
        for _ in range(2):
            if _channel_visible(*bank_view(frame.image)[1:]):
                break
            if not ctx.wait_interruptible(.12):
                return False
            frame = self._ready()
        frame = self._approach(frame)
        if not _channel_visible(*bank_view(frame.image)[1:]):
            raise _ChannelLost("转向后未找到下一段水道，已停步。")
        self.turn_dx = None
        self.corners += 1
        self.rest_rounds = 0
        self.blocked_reviews = 0
        self.try_side_step = False
        self.channel_rechecks = 0
        if self.trial:
            self.trial_times.append(self.elapsed)
        self.elapsed = self.last_check = self.far = self.lost = 0.
        self.at_corner = 0
        self.signature = None
        self.next_check = .75
        self.peek_after = {-1: 0., 1: 0.}
        self.retries = self.bypasses = self.progress_samples = self.last_recovery = 0
        self.retreat_left = self._RETREAT_LIMIT
        self.grass_check_at = self.clearance_until = 0.
        ctx.stats.waypoints_reached += 1
        return False

    def _rest_at_bank(self, reason):
        """交回主流程以处理弹窗、暂停和限时。复查成功前不恢复移动或锁鱼。"""
        ctx = self.ctx
        ctx.input.release_all()
        ctx.patrol_lock = ctx.target_fish = None
        self.signature = None
        self.lost = self.far = self.at_corner = self.progress_samples = 0
        self.waiting_for_bank = True
        delays = (2, 5, 15, 45)
        self.rest_rounds = min(self.rest_rounds+1, len(delays))
        delay = delays[self.rest_rounds-1]
        ctx.stats.current_waypoint = "中央渔场 · 等待复核岸线"
        ctx.publish_state()
        log.info("中央渔场 · %s，已松键，%d 秒后复查岸线", reason, delay)
        if ctx.config.max_duration_min:
            delay = min(delay, max(0., ctx.config.max_duration_min*60-ctx.stats.elapsed_seconds))
        return ctx.wait_interruptible(delay)

    def _resume_bank(self):
        frame = self._ready()
        if not _channel_visible(*bank_view(frame.image)[1:]):
            if self.rest_rounds < 4:
                raise _ChannelLost("等待水道重新出现")
            # 长时间未恢复才原地转镜。找不到时回到原视角，期间不走动。
            self._find_channel()
        if not self.ctx.wait_interruptible(.18):
            raise _RecheckHud
        frame = self._ready()
        if not _channel_visible(*bank_view(frame.image)[1:]):
            raise _ChannelLost("水道尚未稳定")
        if not self.off_strip(frame):
            self.try_side_step = False
        self.waiting_for_bank = False
        self.clearance_until = self.elapsed+.35
        log.info("中央渔场 · 已连续确认水道，重新校准站位")

    def seek(self):
        ctx = self.ctx
        nav = ctx.coastline_navigator
        nav.direction = "clockwise"
        ctx.patrol_lock = ctx.target_fish = None
        try:
            if self.waiting_for_bank:
                self._resume_bank()
            restoring = bool(self.aim_turn)
            self._restore_view()
            if restoring and not ctx.wait_interruptible(.16):
                return False
            resumed = self.resume_walk
            if self.resume_walk:
                if ctx.stats.catches == self.catches_at_lock:
                    # 密集鱼塘中只跳过本次没钓到的位置，旁边的鱼仍能立刻被选中。
                    self.avoid.append((self.locked_at, time.perf_counter()+2.2))
                    if self.turn_dx is not None:
                        self.corner_misses += 1
                else:
                    self.corner_misses = 0
                self.resume_walk = self.high_bank = False
            start_corner = False
            if self.turn_dx is None:
                # 抛竿后先检查站位，避免在花坛边反复锁定同一批够不到的鱼。
                frame = self._ready() if resumed else None
                if frame is None or not _channel_visible(*bank_view(frame.image)[1:]):
                    frame = self._approach(self._align())
                elif _oblique_bank(frame.image):
                    frame = self._regain_strip(self._align())
                else:
                    frame = self._regain_strip(frame)
                # 正好从拐角开始时，原地复核后先扫鱼，避免横移到另一岸才转镜。
                if (not self.corners or self.elapsed >= 2.5) and bank_view(frame.image)[0]:
                    if not ctx.wait_interruptible(.08):
                        return False
                    start_corner = bank_view(self._ready().image)[0]
            while not ctx.is_stopped() and not ctx.engine.is_paused:
                if ctx.config.max_duration_min and ctx.stats.elapsed_seconds >= ctx.config.max_duration_min*60:
                    ctx.engine.stop()
                    break
                ctx.stats.current_waypoint = f"中央渔场 · 已过 {self.corners} 角"
                ctx.publish_state()
                self.reason = ""
                scan = not (self.trial and (ctx.stats.catches >= 2 or self.attempts >= 5))
                if self.turn_dx is not None or start_corner:
                    start_corner = False
                    if self._turn_corner(scan):
                        return True
                    continue
                duration = 3.8
                if self.trial and self.corners >= 4:
                    # 对边长度相近，用第三段减去第一段估计试跑余程，不影响常规巡钓。
                    remaining = max(.35, self.trial_times[2]-self.trial_times[0])
                    duration = min(duration, remaining-self.elapsed)
                    if duration <= 0:
                        ctx.publish_preview(self._ready(), [], stage="FarmEnd")
                        self.lap_complete = True
                        log.info("中央渔场试跑已过四角，回到初始岸段。")
                        ctx.engine.stop()
                        break
                self.moving_since = None
                self.walk_time = 0.
                found = nav.patrol_step_until_fish(duration, 0., farm=self, scan=scan)
                self.elapsed += self.walk_time
                if self.walk_time >= 1. and self.reason != "lost":
                    self.channel_rechecks = 0
                if ctx.engine.is_paused or ctx.is_stopped():
                    break
                if found:
                    return self._lock()
                if not ctx.wait_interruptible(.09):
                    break
                if self.reason == "check_corner":
                    probe = self._ready()
                    corner, _, front = bank_view(probe.image, stalled=True)
                    self.corner_stalled = bool(corner and front >= .10 and not on_divider_lip(probe.image))
                    self.reason = "corner" if self.corner_stalled else "stuck"
                if self.reason == "corner" and self.trial and self.corners >= 4:
                    self.elapsed = 19.
                elif self.reason == "corner":
                    if self._turn_corner(scan):
                        return True
                elif self.reason == "lost":
                    # 经过柱子、瀑布时先停在原地复核，不立即大角度转镜。
                    for _ in range(3):
                        if _channel_visible(*bank_view(self._ready().image)[1:]):
                            self.signature = None
                            self.lost = self.far = 0.
                            break
                        if not ctx.wait_interruptible(.10):
                            raise _RecheckHud
                    else:
                        self._find_channel()
                elif self.reason == "strip":
                    self._regain_strip(self._ready())
                elif self.reason in ("near", "stuck"):
                    frame = self._align()
                    if bank_view(frame.image)[0]:
                        self.at_corner = 1
                        self.signature = None
                    else:
                        self._approach(frame, stuck=self.reason == "stuck")
                elif self.reason == "align":
                    self._align()
                    self.signature = None
                elif self.reason == "peek" and scan:
                    if self._peek():
                        return True
        except _RecheckHud:
            # 返回成功进入 ResumeFishing，而非触发寻路失败或停止整个会话。
            ctx.input.release_all()
            self.signature = None
            ctx.stats.current_state = "WAIT_HUD"
            ctx.publish_state()
            return ctx.wait_interruptible(.10)
        except ValueError as exc:
            if not ctx.is_stopped() and not ctx.engine.is_paused:
                if isinstance(exc, _ChannelLost) and not self.channel_rechecks and not self.waiting_for_bank:
                    self.channel_rechecks = 1
                    self.signature = None
                    ctx.input.release_all()
                    log.info("中央渔场 · 暂未确认水道，松键等待画面稳定后再复查一次")
                    return ctx.wait_interruptible(.45)
                if not self.trial and isinstance(exc, (_BankBlocked, _ChannelLost)):
                    return self._rest_at_bank(exc)
                log.error("中央渔场停止，%s", exc)
                ctx.engine.stop()
        finally:
            ctx.input.release_all()
        return False
