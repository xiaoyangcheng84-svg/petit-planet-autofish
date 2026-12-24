"""黄昏平静浅水及鱼影的颜色特征。寻鱼和长按抛竿共用同一组判据。"""
import cv2
import numpy as np

from petit_fish.core.types import PixelRect


def brown_water(hsv: np.ndarray) -> np.ndarray:
    # 暗红近海的色相会跨过 0。只接纳偏暗且饱和度较低的相邻颜色。
    return ((cv2.inRange(hsv, (4, 38, 47), (20, 132, 150))
             | cv2.inRange(hsv, (0, 26, 41), (4, 105, 110))
             | cv2.inRange(hsv, (175, 26, 41), (179, 105, 110))) > 0)


def _olive_body(hsv):
    # 朝向夕阳时鱼身变成偏棕的暗灰色，背光时仍是低饱和青黑色。
    return (cv2.inRange(hsv, (62, 20, 14), (129, 141, 66))
            | cv2.inRange(hsv, (0, 9, 14), (21, 112, 65))
            | cv2.inRange(hsv, (153, 9, 14), (179, 112, 65)))


def _olive_water(hsv):
    return cv2.inRange(hsv, (20, 84, 25), (46, 183, 103))


def olive_surface(hsv):
    """在亮草岸下识别连片暗橄榄色池水。岸影可随水面延伸，黄草和红土不作种子。"""
    seed = cv2.inRange(hsv, (25, 94, 28), (43, 179, 95))
    if cv2.countNonZero(seed) < max(65, .016*seed.size):
        return np.zeros_like(seed)
    if min(seed.shape) >= 140:
        # 面向大海时，下方的黄绿浅滩也可能符合颜色。上方须有同一水道延伸过来。
        top = seed[:len(seed)//2]
        if cv2.countNonZero(top) < .03*top.size:
            return np.zeros_like(seed)
    water = _olive_water(hsv)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # 仅填补水中被鱼身截断的部分。不要沿着同色调的墙体、岸边扩张。
    near = cv2.dilate(water, np.ones((21, 21), np.uint8))
    wet = water | (_olive_body(hsv) & near)
    wet = cv2.morphologyEx(wet, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    wet = cv2.morphologyEx(wet, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(wet)
    support = np.bincount(labels[seed > 0], minlength=len(stats))
    valid = ((support >= max(45, .004*seed.size))
             & (support > .17*stats[:, 4]) & (stats[:, 2] >= 12) & (stats[:, 3] >= 10))
    valid[0] = False
    if min(seed.shape) >= 140:
        valid &= stats[:, 1] < .46*len(seed)
    return valid[labels].astype(np.uint8)*255


def bank_bodies(hsv, *, walking=False):
    """夕阳下贴亮岸的暗褐鱼。先验证两侧连续橄榄水、岸的亮边和独立鱼身。"""
    sample = cv2.inRange(hsv[::4, ::4], (24, 116, 36), (41, 185, 100))
    if cv2.countNonZero(sample) < .045*sample.size:
        return
    water = _olive_water(hsv)
    body = cv2.inRange(hsv, (0, 13, 20), (23, 109, 67))
    # 先闭合小鱼被岸边高光截断的尾鳍，再用原像素测色。
    k = np.ones((3, 3), np.uint8)
    core = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, k)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    pad = 6 if walking else 8
    for j, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
        if not (min(w, h) >= 5 and (7 if walking else 8) <= max(w,h) <= min(90, 3.6*min(w,h))
                and 29 <= n <= 3200 and .28*w*h <= n < .83*w*h
                and min(x, y, core.shape[1]-x-w, core.shape[0]-y-h) >= pad):
            continue
        roi = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
        patch = hsv[roi]
        selected = (labels[roi] == j) & (body[roi] > 0)
        pixels = patch[selected]
        if len(pixels) < .80*n or pixels[:, 2].std() > 8:
            continue
        rim = np.ones(selected.shape, bool)
        rim[pad:-pad, pad:-pad] = False
        wet = rim & (water[roi] > 0)
        if not .53 <= wet.sum()/rim.sum() < .84:
            continue
        sides = (wet[:pad], wet[:, -pad:], wet[-pad:], wet[:, :pad])
        if not any(sides[t].mean() > .77 and sides[t-1].mean() > .77 for t in range(4)):
            continue
        bright = rim & (patch[:, :, 2] > 115)
        # 细窄的过渡色可把亮岸和鱼隔开约两个像素。
        if bright.sum() < .12*rim.sum() or not np.any(
                cv2.dilate(selected.astype(np.uint8), np.ones((7,7),np.uint8)) & bright):
            continue
        bh, bs, bv = np.median(patch[wet], axis=0)
        ch, cs, cv = np.median(pixels, axis=0)
        if (25 <= bh <= 40 and bs >= 125 and bs-cs >= 56 and bh-ch >= 9
                and bv-cv >= max(11, .18*bv) and patch[wet, 2].std() < 10):
            yield PixelRect(x, y, w, h)


def sunset_bodies(hsv, *, pond, walking=False, tracking=False):
    """以鱼身外圈的水色复核轮廓。海水和鱼身可能等亮，河鱼则应明显暗于池底。"""
    water = _olive_water(hsv) if pond else brown_water(hsv).astype(np.uint8)
    if cv2.countNonZero(water) < .035*water.size:
        return
    core = _olive_body(hsv) if pond else cv2.inRange(hsv, (83, 38, 18), (118, 155, 106))
    body = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    span = 7 if tracking else 5
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((span, span), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(body)
    pad = 6 if walking else 8
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not ((34 if walking else 60) <= area <= (7600 if tracking else 4300)
                and min(w, h) >= (4 if walking else 6)
                and (10 if walking else 14) <= max(w, h) <= (140 if tracking else 106)
                and max(w, h) <= 4.5*min(w, h) and .21*w*h <= area < .88*w*h):
            continue
        if min(x, y, body.shape[0]-y-h, body.shape[1]-x-w) < pad:
            continue
        roi = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
        rim = water[roi] > 0
        rim[pad:-pad,pad:-pad] = False
        if rim.sum() < (.53 if tracking else .74)*(rim.size-w*h):
            continue
        if not tracking and min(rim[:pad].mean(), rim[-pad:].mean(),
                                rim[:, :pad].mean(), rim[:, -pad:].mean()) < .48:
            continue
        patch = hsv[roi]
        # 闭运算补上的亮圈和浮漂不参与测光。
        pixels = patch[(labels[roi] == k) & (core[roi] > 0)]
        if len(pixels) < .52*area:
            continue
        bh, bs, bv = np.median(patch[rim], axis=0)
        ch, cs, cv = np.median(pixels, axis=0)
        if pixels[:, 2].std() > (21 if tracking else 13) or patch[rim, 2].std() > 17:
            continue
        if pond:
            if bs-cs < 27 or bv-cv < max(9, .18*bv) or abs(ch-bh) < 8:
                continue
        elif not (bh <= 18 or bh >= 175) or cv > bv+10 or cv < bv-48:
            continue
        yield PixelRect(x, y, w, h)


def cool_water(hsv: np.ndarray) -> np.ndarray:
    # 日落转夜间的灰绿水色，饱和度不足以通过蓝色远海判据。
    return cv2.inRange(hsv, (78, 24, 38), (101, 149, 162)) > 0


def blue_body(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (97, 72, 19), (126, 203, 113)) > 0


def dusk_body(hsv: np.ndarray) -> np.ndarray:
    # 晚霞下鱼身仍是冷色，但饱和度很低，局部会偏紫。只在已确认的水域内使用。
    return cv2.inRange(hsv, (88, 17, 19), (148, 139, 102)) > 0


def side_shadow(image: np.ndarray, water: np.ndarray, offset: PixelRect) -> PixelRect | None:
    """仅在已确认水域的下缘寻找侧方近鱼，避开角色、脚下倒影和右下角工具栏。"""
    fh, fw = image.shape[:2]
    y0, y1 = round(.47*fh), round(.76*fh)
    for x0, x1 in ((0, round(.43*fw)), (round(.57*fw), fw)):
        tile = image[y0:y1, x0:x1]
        hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
        for b in sunset_bodies(hsv, pond=False):
            if not .52*fh <= y0+b.center[1] <= .71*fh:
                continue
            # 侧下方只有紧贴已确认海面的鱼影可以触发转向。
            x, y = x0+b.x-offset.x, y0+b.y-offset.y
            if x < 0 or x+b.w > water.shape[1] or y < 15 or y > water.shape[0]+5:
                continue
            if (water[y-15:y, x:x+b.w] > 0).mean() >= .75:
                return PixelRect(x0+b.x, y0+b.y, b.w, b.h)
        v = hsv[:, :, 2]
        # 颜色测量用更大的邻域，避免近鱼本身压低背景值。
        bg = cv2.blur(v, (77, 71))
        mask = (blue_body(hsv) | dusk_body(hsv)) & (cv2.subtract(bg, v) >= 8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for k, (x,y,w,h,area) in enumerate(stats[1:], 1):
            if not (95 <= area <= 3400 and 10 <= min(w,h) and 20 <= max(w,h) <= 97
                    and .23*w*h <= area <= .81*w*h and max(w,h) <= 4.3*min(w,h)):
                continue
            if (x < 9 or y < 9 or x+w+9 >= tile.shape[1] or y+h+9 >= tile.shape[0]
                    or not .52*fh <= y0+y+h/2 <= .71*fh):
                continue
            # 目标上方必须连接到之前确认过的水面。桥柱和近岸石缝不能单靠色差触发。
            a = max(0, x0+x-offset.x-10)
            b = min(water.shape[1], x0+x+w-offset.x+10)
            t = max(0, y0+y-offset.y-25)
            z = min(water.shape[0], y0+y+h-offset.y)
            if b-a < w*.42 or z <= t or np.mean(water[t:z,a:b]) < 150:
                continue
            patch = hsv[y-9:y+h+9, x-9:x+w+9]
            rim = np.ones(patch.shape[:2], bool)
            rim[9:9+h,9:9+w] = False
            if np.mean((cool_water(patch) | brown_water(patch))[rim]) < .61:
                continue
            body = hsv[y:y+h,x:x+w][labels[y:y+h,x:x+w] == k]
            ch, _, cv = np.median(body, axis=0)
            bh, _, bv = np.median(patch[rim], axis=0)
            # 亮暗斑驳的草地阴影也会有蓝色核心，近鱼外围应是相对平滑的水面。
            if ch-bh < 7 or bv-cv < 11 or np.std(body[:, 2]) > 11 or np.std(patch[rim, 2]) > 12:
                continue
            return PixelRect(int(x+x0), int(y+y0), int(w), int(h))
    return None


def calm_shallows(hsv: np.ndarray, std: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """没有明显波峰时，验证连到画面边缘、由远及近逐渐变暗的平滑水带。"""
    h, w = std.shape
    empty = np.zeros((h, w), np.uint8)
    tone = (brown_water(hsv) | cool_water(hsv)) & visible
    if np.count_nonzero(tone) < .055*h*w:
        return empty, empty
    smooth = tone & (std < 2.6)
    clean = cv2.morphologyEx(smooth.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    accepted = np.zeros(n, np.uint8)
    v = hsv[:, :, 2]
    for i, (x, y, cw, ch, area) in enumerate(stats[1:], 1):
        if area < .05*h*w or cw < .14*w or ch < .19*h or y > .49*h:
            continue
        if x > .04*w and x+cw < .96*w and y > .08*h:
            continue
        yy, xx = np.nonzero(labels[y:y+ch, x:x+cw] == i)
        values = v[y+yy, x+xx]
        # 任务栏可能只留下一条细窄的上沿，按有效水像素取上下四分位。
        q1, q3 = np.percentile(yy, (25, 75))
        if q3-q1 < .12*h:
            continue
        upper = values[yy <= q1]
        lower = values[yy >= q3]
        # 大块平涂沙地和木板不能仅凭颜色通过。要求有实测的水深渐变。
        if (np.median(upper) >= np.median(lower) + 7
                and np.median(std[y+yy, x+xx]) < 1.25 and np.median(values) < 108):
            accepted[i] = 255
    pure = accepted[labels]
    if not np.any(pure):
        return empty, empty
    # 浅水可透出绿色海床。只补回紧贴已确认水域的低饱和过渡带与冷色鱼身。
    near = cv2.dilate(pure, np.ones((65, 81), np.uint8)) > 0
    bed = cv2.inRange(hsv, (0, 8, 37), (83, 112, 129)) > 0
    extension = near & visible & (tone | (bed & (std < 5.5)) | dusk_body(hsv) | blue_body(hsv))
    water = cv2.morphologyEx(pure | (extension.astype(np.uint8)*255), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 15)))
    water[~visible] = 0
    return water, pure
