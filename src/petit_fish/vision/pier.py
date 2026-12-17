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


def inspect_pier(image: np.ndarray, right: bool) -> PierView:
    """把行进方向统一到右侧。近岸单条浪线、木箱边缘不能作为坡道。"""
    im = cv2.resize(image, (480, 300), interpolation=cv2.INTER_AREA)
    if not right:
        im = cv2.flip(im, 1)
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    b_ch = im[:, :, 0].astype(np.int16)
    g_ch = im[:, :, 1].astype(np.int16)
    r_ch = im[:, :, 2].astype(np.int16)
    ground = np.s_[207:278, 94:386]
    sand = float(np.mean(((h <= 19) | (h >= 173))[ground] & (s[ground] > 60) & (v[ground] > 65)))
    grass = float(np.mean((h[ground] > 30) & (h[ground] < 81) & (s[ground] > 66) & ((b_ch[ground] - r_ch[ground]) < 0)))
    # 检查桥下阴影中的窄水带（兼容白天青蓝与黄昏/夜晚海色），避免背对海面时把同一座桥重新识别为前方路障。
    sea_mask = (
        (
            (h >= 80)
            & (h <= 128)
            & (s > 52)
            & (v > 36)
            & (v < 238)
            & ((b_ch - r_ch) >= 18)
        )
        | (
            (h >= 58)
            & (h <= 86)
            & (s >= 65)
            & (v >= 78)
            & (v <= 238)
            & ((g_ch - r_ch) >= 40)
            & ((b_ch - r_ch) >= 12)
        )
    ).astype(np.uint8)
    sea_mask[:45, :] = sea_mask[176:, :] = 0
    sea_mask[:102, :115] = 0
    sea_mask[120:, 207:273] = 0
    sea = float(cv2.morphologyEx(sea_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).mean())
    empty = PierView(0., 0., sand, grass, False, sea)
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
    if np.mean(wood[78:265, 255:435]) < .065:
        return empty
    edges = cv2.Canny(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 25, 62)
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
        candidates.append((float(np.degrees(np.arctan2(float(z-y), float(u-x)))), (y+z)/2.))
    if len(candidates) < 4:
        return empty
    # 多根近似平行的板缝分布在不同高度，防止同一条高亮边缘重复投票。
    angles, centers = np.asarray(candidates).T
    mode = max(angles, key=lambda a: np.count_nonzero(abs(angles-a) < 6))
    good = abs(angles-mode) < 7
    levels = centers[good]
    if len(levels) < 4 or np.ptp(levels) < 34 or len(np.unique(np.rint(levels/10))) < 3:
        return empty
    angle = float(np.median(angles[good])) * (1 if right else -1)
    return PierView(angle, float(np.max(levels)/300), sand, grass, True, sea)
