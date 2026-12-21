"""白天青蓝海面的鱼身和浅滩。寻鱼与转镜跟踪共用相同的颜色范围。"""
from __future__ import annotations

import cv2
import numpy as np

from petit_fish.core.types import FishShadowCandidate, PixelRect


def daylight_water(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (81, 135, 118), (106, 255, 232))


def dark_body(hsv: np.ndarray, water_v: int) -> np.ndarray:
    # 阳光下的浅滩暗纹通常只比海面暗 20~40，鱼身明显更深。
    return cv2.inRange(hsv, (81, 110, 26), (111, 255, min(136, round(.72*water_v))))


def day_bodies(hsv: np.ndarray, water: np.ndarray, offset: PixelRect, water_v: int):
    """从未腐蚀的原图补回被浪线截断的鱼身。附近必须有已确认的连片海水。"""
    mask = dark_body(hsv, water_v)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not (120 <= area <= 4400 and min(w, h) >= 7 and 15 <= max(w, h) <= 110
                and max(w, h) <= 4*min(w, h) and .24*w*h <= area <= .87*w*h):
            continue
        pad = 10
        if min(x, y, mask.shape[1]-x-w, mask.shape[0]-y-h) < pad:
            continue
        region = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
        inside = labels[region] == k
        rim = ~inside
        if np.mean(water[region][rim] > 0) < .28:
            continue
        patch = hsv[region]
        sea = daylight_water(patch) > 0
        # 海水须从不止一个方向包围目标，排除青色岸影、石块和草地。
        if (sea[rim].mean() < .64 or min(sea[:, :pad].mean(), sea[:, -pad:].mean()) < .35):
            continue
        body = patch[inside & (mask[region] > 0)]
        if len(body) < .72*area or np.median(body[:, 1]) < 125:
            continue
        if np.median(patch[:, :, 2][rim & sea]) - np.median(body[:, 2]) < 45:
            continue
        box = PixelRect(offset.x+x, offset.y+y, w, h)
        yield FishShadowCandidate(box, .96, False, area/mask.size)


def day_tracking_core(hsv: np.ndarray) -> np.ndarray | None:
    """近岸不能用普通亮度差续锁浅滩。返回空掩膜表示在日间浅滩上丢失了目标。"""
    sea = daylight_water(hsv) > 0
    coverage = sea.mean()
    if coverage < .20:
        return None
    sat, val = np.median(hsv[:, :, 1:][sea], axis=0)
    if val < 132 or sat >= 228:
        return None
    # 转镜推近后水底也会变暗，保留每块鱼身最深的部分。开阔海面仍可跟踪弱对比鱼影。
    core = (dark_body(hsv, int(val)) > 0) & (hsv[:, :, 2] <= .67*val)
    if coverage >= .80 and np.count_nonzero(core) < 40:
        return None
    return core
