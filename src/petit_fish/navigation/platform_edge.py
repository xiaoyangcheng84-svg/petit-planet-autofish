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


def flower_corner_heading(hsv, water, *, stalled=False):
    return flower_corner_detail(hsv, water, stalled=stalled)[0]


def flower_corner_detail(hsv, water, *, stalled=False):
    """先沿岸线估计入弯角，草地与水色混在一起时再核对弯心标记。"""
    # 跳过顶栏和左侧任务区。花瓣在白天积雪反光下会偏橙色。
    band = hsv[16:65, 90:230]
    petals = cv2.inRange(band, (0, 87, 118), (14, 255, 255))
    petals |= cv2.inRange(band, (170, 90, 105), (179, 255, 255))
    # 保留原始色域的独立轮廓，避免阴影把花和旁边的土墙连成一片。
    heading, src = _flower_from_mask(hsv, water, petals, dim=False)
    if heading is not None:
        return heading, src
    # 强光让绿色池水超过日照水色的亮度上限。只在正中有亮红花候选、
    # 前方仍是绿色水道时，单独复核该花的茎叶和两条相交岸线。
    if cv2.countNonZero(petals[:, 40:100]) >= 38:
        green = cv2.inRange(hsv[61:90, 66:254], (56, 85, 162), (84, 190, 225))
        if cv2.countNonZero(green) > .52*green.size:
            bright = cv2.inRange(hsv, (55, 80, 155), (85, 154, 223))
            bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            heading, src = _flower_from_mask(hsv, water | (bright > 0), petals, dim=False, strict=True)
            if heading is not None:
                return heading, src
    # 只看角色前方水面的光照。夜间蓝光会让红花变暗、偏紫，茎叶偏青。
    pool = water[58:92, 66:254]
    if np.count_nonzero(pool & (hsv[58:92, 66:254, 2] < 125)) > .42*pool.size:
        petals |= cv2.inRange(band, (0, 70, 44), (13, 255, 145))
        petals |= cv2.inRange(band, (150, 58, 44), (179, 255, 178))
        # 夜间雪地反光下的紫红花瓣，保留较亮的花心，避开低色相的蓝色雪影。
        petals |= cv2.inRange(band, (138, 70, 100), (160, 255, 235))
        heading, src = _flower_from_mask(hsv, water, petals, dim=True)
        if heading is not None:
            return heading, src
        # 缩小后的紫红花簇会被细小雪隙分开。仅闭合弯心小范围内的横向断裂。
        if cv2.countNonZero(petals[:, 50:90]) >= 45:
            joined = np.zeros_like(petals)
            joined[:, 50:90] = cv2.morphologyEx(petals[:, 50:90], cv2.MORPH_CLOSE,
                                                np.ones((3, 5), np.uint8))
            if cv2.countNonZero(joined) > cv2.countNonZero(petals[:, 50:90]):
                heading, src = _flower_from_mask(hsv, water, joined, dim=True)
                if heading is not None:
                    return heading, src
        heading = _right_snow_flower(hsv, water, stalled=stalled)
        if heading is not None:
            return heading, "right_snow_flower"
    # 雪夜光影切换只补右侧花。行进中仅看接近弯心的范围，受阻停步时再允许靠右花兜底。
    x_end = 310 if stalled else 255
    purple = cv2.inRange(hsv[21:62, 190:x_end], (138, 60, 27), (179, 255, 255))
    if cv2.countNonZero(purple) >= 32 and pool.mean() >= .65:
        blue = cv2.inRange(hsv[58:92, 66:254], (81, 145, 35), (102, 255, 140))
        if cv2.countNonZero(blue) > .57*blue.size:
            value = np.median(hsv[60:90, 65:248, 2])
            if 35 <= value < 64 or 106 < value <= 140:
                adjusted = hsv.copy()
                adjusted[:, :, 2] = cv2.convertScaleAbs(hsv[:, :, 2], alpha=80/value)
                heading = _right_snow_flower(adjusted, water, stalled=stalled)
                if heading is not None:
                    return heading, "right_snow_flower"
    return None, ""


def _right_snow_flower(hsv, water, *, stalled=False):
    """尚未转镜时，行进中只接受接近弯心的雪夜花标；受阻停在角边时才放宽到最右侧兜底。"""
    x_start, x_end = 190, (310 if stalled else 255)
    band = hsv[21:62, x_start:x_end]
    petals = cv2.inRange(band, (138, 60, 50), (179, 255, 235))
    if cv2.countNonZero(petals) < 32:
        return None
    # 蓝色雪岸也可能被通用水色掩膜选中，单独检查左右两侧，避免在直岸提前转。
    snow = cv2.inRange(hsv[94:157, 45:130], (99, 45, 98), (125, 255, 255))
    channel = cv2.inRange(hsv[80:162, 180:242], (74, 120, 25), (102, 255, 145))
    if water[60:87, 60:130].mean() < .65 or np.mean(snow > 0) < (.55 if stalled else .60):
        return None
    if np.mean(channel > 0) < (.70 if stalled else .76) or np.mean(channel[-30:, :23] > 0) < (.65 if stalled else .72):
        return None
    petals = cv2.morphologyEx(petals, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(petals)[2][1:].tolist():
        if not (8 <= w <= 34 and 5 <= h <= 21 and .7*h < w < 3*h and area >= max(32, .24*w*h)):
            continue
        cx, bottom = x_start+x+w//2, 21+y+h
        if not stalled and cx > 238:
            continue
        stem = hsv[bottom:bottom+8, cx-w//2:cx+w//2+1]
        leaves = cv2.inRange(stem, (35, 48, 16), (106, 255, 114))
        if cv2.countNonZero(leaves) < 7 or np.count_nonzero(leaves.any(axis=1)) < 3:
            continue
        bank = hsv[bottom-8:bottom+2, max(0, cx-w//2-7):cx+w//2+8]
        bright = cv2.inRange(bank, (93, 30, 147), (126, 255, 255))
        snow_ratio = np.mean(bright > 0)
        below = water[bottom+23:bottom+47]
        water_ratio = below[:, max(0, cx-12):cx+12].mean()
        if stalled:
            if snow_ratio >= .2 and water_ratio >= .48:
                return 0.0
            # 受阻确认时容许斜岸遮挡花下方右半边，防止花种偏右导致完全不转角。
            if snow_ratio >= .16 and water_ratio >= .38 and below[:, max(0, cx-20):cx+4].mean() >= .60:
                return 0.0
        elif snow_ratio >= .24 and water_ratio >= .54:
            return 0.0
    return None


def _flower_from_mask(hsv, water, petals, *, dim, strict=False):
    if cv2.countNonZero(petals) < 20:
        return None, ""
    petals = cv2.morphologyEx(petals, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(petals)[2][1:].tolist():
        if not (7 <= w <= 40 and 5 <= h <= 25 and .65*h < w < 3*h and area >= max(20, .24*w*h)):
            continue
        cx, bottom = 90+x+w//2, 16+y+h
        if not 125 <= cx <= 195 or bottom > 58:
            continue
        # 花下有深色茎叶，再往下是水。排除橙土墙、任务图标和脚边花坛。
        stem = hsv[bottom-2:bottom+9, cx-w//2:cx+w//2+1]
        leaves = cv2.inRange(stem, (33, 55, 28), (88, 255, 167))
        if dim:
            leaves |= cv2.inRange(stem, (34, 48, 16), (96, 255, 114))
        if cv2.countNonZero(leaves) < .055*leaves.size or water[bottom+23:bottom+47, cx-16:cx+16].mean() < .54:
            continue
        # 绿背景本身也会落入叶色范围。夜间扩色和同色补判都要看到
        # 花瓣下连续几行茎叶与两旁背景有明暗或饱和度差异。
        sides = np.r_[cx-w:cx-w//2, cx+w//2+1:cx+w+1]
        background = np.median(hsv[bottom:bottom+7, sides, 1:], axis=1)
        diff = np.abs(stem[2:9, :, 1:] - background[:, None])
        distinct = (leaves[2:9] > 0) & ((diff[:, :, 0] >= 22) | (diff[:, :, 1] >= 10))
        has_stem = distinct.sum() >= 7 and np.count_nonzero(distinct.any(axis=1)) >= 3
        if (dim or strict) and not has_stem:
            continue
        # 夜间绿色浅水可能暗到低于巡岸阈值。仅复核花标时局部补回，不改巡岸水图。
        wet = water
        if dim:
            wet = water | (cv2.inRange(hsv, (56, 90, 36), (84, 185, 78)) > 0)
        ground = cv2.inRange(hsv, (0, 0, 44 if dim else 74), (179, 84, 255))
        ground |= cv2.inRange(hsv, (23, 80, 48), (56, 255, 255))
        ground |= cv2.inRange(hsv, (56, 149, 40), (65, 255, 255))
        ground[wet] = 0
        heading = corner_heading(wet.astype(np.uint8)*255, ground, center_x=cx)
        if heading is not None:
            return heading, "flower"
        # 仅对接近弯心、形状完整的一丛花启用补判。普通红点不能单独触发。
        if not strict and has_stem and abs(cx-160) <= 20 and 23 <= bottom <= 49 and w >= 9 and h >= 6 and area >= 38:
            heading = _blended_corner(hsv, water, cx, bottom)
            if heading is not None:
                return heading, "flower_blended"
    return None, ""


def _blended_corner(hsv, water, cx, bottom):
    """绿草被当成水时，只在花标附近重新划分近岸，不改通用水域掩码。"""
    # 花应扎在对岸，脚边两侧却都被判为水。排除水中浮漂、单侧水道和横堤。
    if (water[bottom:bottom+10, cx-18:cx+18].mean() > .50
            or min(water[60:97, x:x+55].mean() for x in (60, 205)) < .55
            or water[132:159, 234:289].mean() < .42
            or water[137:162, 36:135].mean() < .22):
        return None
    # 脚下草色与前方水色可能落入同一个阈值区间。用局部色差找回两条岸线。
    near = np.median(hsv[150:169, 98:130], axis=(0, 1))
    far = np.median(hsv[68:89, 75:130], axis=(0, 1))
    if not (45 <= near[0] <= 120 and 48 <= far[0] <= 105):
        return None
    # 夜间白线、雪地和阴影的亮度差异大，优先比较色相和饱和度。
    scale = np.array([3., 1., 0.])
    delta = (near-far)*scale
    if np.linalg.norm(delta) >= 8:
        # 投影到这两块样本的色差方向，用中点划分。直岸仍须拒绝。
        score = cv2.transform(hsv.astype(np.float32), (delta*scale).reshape(1, 3))
        land = score > np.dot((near+far)*.5, delta*scale)
        return corner_heading((water & ~land).astype(np.uint8)*255, land.astype(np.uint8)*255,
                              center_x=cx)
    # H/S 无法区分草地和水时，若明度仍有明确台阶，必须看到相交岸线。
    # 单纯把花种在同色直岸上，不能因镜头经过正中就触发转角。
    if abs(near[2]-far[2]) >= 4:
        v = cv2.medianBlur(hsv[:, :, 2], 5)
        split = .5*(near[2]+far[2])
        land = (v > split) if near[2] > far[2] else (v < split)
        return corner_heading((water & ~land).astype(np.uint8)*255, land.astype(np.uint8)*255,
                              center_x=cx)
    # 颜色几乎相同，无可靠斜率时，严格要求花接近弯心、两侧水色一直延伸到脚后。
    # 不虚构已转角度，沿用正常转角的连续确认与转向流程。
    if (abs(cx-160) <= 14 and near[0] <= 82 and abs(near[2]-far[2]) <= 14
            and min(water[108:157, x:x+53].mean() for x in (62, 205)) >= .86):
        return 0.
    return None


def corner_heading(wet, grass, *, center_x=160):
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
    slope, base = np.polyfit(left-center_x, rows[left], 1)
    if not (-.85 < slope < -.085 and 88 < base < 136):
        return None
    if np.mean(abs(rows[left]-base-slope*(left-center_x)) < 4) < .78:
        return None
    # 下一岸向右下延伸，必须和来路构成同一个角，排除斜直岸与孤立草块。
    start, end = np.median(rows[right[:9]]), np.median(rows[right[-9:]])
    if not (base-6 <= start <= base+27 and end-start >= 9 and end >= base+20):
        return None
    return math.degrees(math.atan(-slope/.75))
