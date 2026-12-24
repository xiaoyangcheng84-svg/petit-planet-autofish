"""低画质雪天的单帧色差补检。只输出鱼身框或像素，不选择跟踪目标。"""
from __future__ import annotations

import cv2
import numpy as np

from petit_fish.core.types import PixelRect


def _sea_signal(bgr):
    # 雪天有些鱼比深蓝海水还亮，G 与 R 的差比明暗更容易分开鱼和水。
    return bgr[:, :, 1].astype(np.float32) - 1.5*bgr[:, :, 2].astype(np.float32)


def _blue_sea(hsv):
    return cv2.inRange(hsv, (102, 160, 50), (115, 210, 130))


def snow_float_windows(bgr, gray):
    """仅在雪海色的水面，用亮圈定位可能断开的漂芯。坐标按 800 高归一化。"""
    sample = cv2.cvtColor(bgr[::4, ::4], cv2.COLOR_BGR2HSV)
    sea = cv2.inRange(sample, (103, 172, 55), (110, 210, 120))
    if cv2.countNonZero(sea) < .12*sea.size:
        return
    # 膨胀只用于缩小模板搜索范围，不能把虚线圈作为咬钩或松竿的依据。
    arcs = cv2.dilate(cv2.inRange(gray, 145, 255), np.ones((15, 15), np.uint8))
    for contour in cv2.findContours(arcs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (100 <= w <= 235 and 70 <= h <= 172 and 1.1*h <= w <= 1.85*h
                and .58*w*h <= cv2.contourArea(contour) <= .91*w*h):
            continue
        local = sea[y//4:(y+h)//4, x//4:(x+w)//4]
        if cv2.countNonZero(local) < .55*local.size:
            continue
        # 图标位于圈心稍上方。仍须在原灰度图上独立匹配浮漂模板。
        yield PixelRect(x+w//4, y+h//10, w//2, 2*h//3)


def snow_edge_core(hsv):
    """已锁定的雪海鱼贴到浅水边时，按两侧水色分离鱼身和浪带。"""
    deep = cv2.inRange(hsv, (104, 170, 54), (110, 201, 99))
    edge = cv2.inRange(hsv, (105, 202, 99), (112, 225, 148))
    if cv2.countNonZero(deep) < .18*deep.size or cv2.countNonZero(edge) < .015*edge.size:
        return None
    core = cv2.inRange(hsv, (100, 187, 106), (105, 205, 152))
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    mask = np.zeros_like(core)
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (not 160 <= area <= 4200 or min(w, h) < 10 or max(w, h) > min(110, 4*min(w, h))
                or not .30*w*h < area < .85*w*h or min(x, y, core.shape[1]-x-w, len(core)-y-h) < 2):
            continue
        region = np.s_[max(0, y-13):y+h+13, max(0, x-13):x+w+13]
        body = labels[region] == k
        rim = ~body
        # 转镜过半，鱼已离开浪带，亮浅滩却还在局部窗口里。
        deep_ratio = (deep[region][rim] > 0).mean()
        if deep_ratio < .48 or (deep_ratio < .80 and (edge[region][rim] > 0).mean() < .05):
            continue
        hue, sat, _ = np.median(hsv[region][body], axis=0)
        if hue <= 104 and 190 <= sat <= 202:
            mask[region][body] = 255
    return mask if cv2.countNonZero(mask) else None


def snow_ground(hsv):
    """低画质下的蓝白积雪。调用方再检查面积和相邻水域。"""
    return cv2.inRange(hsv, (103, 40, 202), (118, 179, 255))


def exposed_river_body(hsv, box, top):
    """仅保留人物遮罩上方仍连成一片的鱼身。输入框已通过四周河水和色差检查。"""
    height = top - box.y
    if not max(10, .34*box.h) <= height < box.h:
        return None
    mask = cv2.inRange(hsv[box.y:top, box.x:box.x2], (100, 196, 40), (108, 226, 100))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    if stats:
        x, y, w, h, count = max(stats, key=lambda row: row[-1])
        if min(w, h) >= 7 and count >= max(55, .26*w*h) and h >= .7*height:
            return PixelRect(box.x+x, box.y+y, w, h)
    return None


def snow_bodies(bgr, hsv, *, river=False):
    """返回相对搜索区的鱼身框。岸线、人物和射程由调用方按模式复核。"""
    sample = hsv[::4, ::4]
    if river:
        # 仅限连片冷青池水，按水面亮度等比例还原雪岸与鱼身，仍须通过原积雪门限。
        seed = cv2.inRange(sample, (97, 158, 55), (103, 194, 170))
        if cv2.countNonZero(seed) > .115*seed.size:
            levels = sample[:, :, 2][seed > 0]
            level = float(np.median(levels))
            if (81 <= level <= 99 or 125 <= level <= 148) and np.std(levels) < 21:
                bgr = cv2.convertScaleAbs(bgr, alpha=112./level)
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                sample = hsv[::4, ::4]
        snow = snow_ground(sample)
        if cv2.countNonZero(snow) < .04*snow.size:
            return
        water = cv2.inRange(hsv, (78, 120, 60), (105, 195, 145)) > 0
        mask = cv2.inRange(hsv, (100, 196, 40), (108, 226, 100))
    else:
        sea = _blue_sea(sample)
        if cv2.countNonZero(sea) < .12*sea.size:
            return
        water = _blue_sea(hsv) > 0
        signal = _sea_signal(bgr)
        contrast = signal - cv2.blur(np.clip(signal, 0, 65), (81, 81))
        mask = cv2.inRange(hsv, (99, 191, 48), (106, 255, 140))
        mask[contrast <= 5] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    pad = 8
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if min(x, y, mask.shape[1]-x-w, mask.shape[0]-y-h) < pad:
            continue
        if (min(w, h) < 6 or not 14 <= max(w, h) <= min(115, 4.5*min(w, h))
                or area < 85 or not .22*w*h < area < .86*w*h):
            continue
        region = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
        rim = np.ones_like(water[region])
        rim[pad:-pad, pad:-pad] = False
        if water[region][rim].mean() < (.70 if river else .80):
            continue
        core = labels[region] == k
        patch = hsv[region]
        dh, ds, dv = np.median(patch[core], axis=0) - np.median(patch[rim], axis=0)
        if river:
            if ds < 18 or dh < 2 or dv > -4:
                continue
        else:
            local = signal[region]
            # 沙草交界的波纹亮度可与鱼身相似，周围饱和度变化却更大。
            if (ds < 5 or dh > 0 or patch[:, :, 2][rim].std() > 11 or patch[:, :, 1][rim].std() > 10
                    or np.median(local[core])-np.median(local[rim]) < 6):
                continue
        yield PixelRect(x, y, w, h)


def snow_sea_core(hsv: np.ndarray) -> np.ndarray | None:
    """提取深蓝海水中偏青的鱼身。没有色差证据时让原有识别流程继续。"""
    sample = hsv[::3, ::3]
    water = _blue_sea(sample)
    if cv2.countNonZero(water) < .38*water.size:
        return None
    signal = _sea_signal(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    base = np.median(signal[::3, ::3][water > 0])
    hue, sat, _ = np.median(sample[water > 0], axis=0)
    if not (102 <= hue <= 110 and 156 <= sat <= 205 and 10 <= base <= 35):
        return None
    core = cv2.inRange(hsv, (99, max(189, int(sat)+3), 45), (106, 255, 155))
    core[signal < base+5] = 0
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 只跨过白圈、雪花或漂芯的遮挡，不能跨过两条鱼之间的开阔水面。
    glare = cv2.inRange(hsv, (0, 0, 156), (179, 132, 255))
    bridge = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    joined = core | (bridge & glare)
    # 放大的漂芯内部也有暗纹。只在漂芯框内跨过更宽的间隙，避免沿整条亮圈拼接。
    large_bridge = None
    for x, y, w, h, area in cv2.connectedComponentsWithStats(glare)[2][1:].tolist():
        if 10 <= w <= 44 and 16 <= h <= 60 and .42*h <= w <= 1.1*h and area >= .10*w*h:
            if large_bridge is None:
                large_bridge = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
            joined[y:y+h, x:x+w] |= large_bridge[y:y+h, x:x+w]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    mask = np.zeros_like(joined)
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (not 48 <= area <= 10600 or min(w, h) < 5 or max(w, h) > min(160, 5*min(w, h))
                or not .18*w*h < area < .92*w*h or min(x, y, hsv.shape[1]-x-w, len(hsv)-y-h) < 2):
            continue
        roi = np.s_[y:y+h, x:x+w]
        body = (labels[roi] == k) & (core[roi] > 0)
        # 漂芯遮去接近一半时，剩余的可见部分必须有更明显的色差。
        count = body.sum()
        if count < max(45, .50*area) or np.median(signal[roi][body]) < base+(10 if count < .60*area else 6):
            continue
        # 浅滩浪带同样偏青。要求鱼身周围有深水，白圈和漂芯不参与测光。
        if np.median(hsv[roi][:, :, 0][body]) >= hue:
            continue
        surround = np.s_[max(0, y-12):y+h+12, max(0, x-12):x+w+12]
        rim = (glare[surround] == 0) & (labels[surround] != k)
        if np.count_nonzero(rim) < 100 or (_blue_sea(hsv[surround])[rim] > 0).mean() < .66:
            continue
        mask[roi][labels[roi] == k] = 255
    return mask if cv2.countNonZero(mask) else None
