"""实机海面分割、局部亮度校正、黑鱼影与鱼群检测、可选 YOLO ONNX。"""

from __future__ import annotations

from dataclasses import dataclass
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
from petit_fish.vision.recognizers import ONNXYOLODetector, build_hsv_mask
from petit_fish.vision.roi import crop_normalized

logger = logging.getLogger("petit_fish.vision.fish")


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
    empty = np.zeros((h, w), dtype=np.uint8)
    _, S, V = cv2.split(hsv)

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mean_gx = cv2.blur(gx, (25, 13))
    mean_gy = cv2.blur(gy, (25, 13))
    aniso = mean_gy / (mean_gx + 2.5)

    seed = (
        (aniso >= 1.75)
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

    seed_clean = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    seed_clean = cv2.morphologyEx(seed_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 13)))

    roi_area = float(max(1, h * w))
    seed_ratio = cv2.countNonZero(seed_clean) / roi_area
    cols_hit = np.count_nonzero(seed_clean.any(axis=0)) / float(max(1, w))
    if seed_ratio < 0.038 or cols_hit < 0.30:
        return empty, empty

    water_cand = (
        (S >= 28)
        & (S <= 116)
        & (V >= 66)
        & (V <= 224)
        & (local_std >= 1.0)
        & (local_std <= 18.5)
        & (aniso >= 1.12)
    ).astype(np.uint8) * 255
    water_cand = cv2.bitwise_or(water_cand, seed_clean)
    if ui_x2 > 0 and ui_y2 > 0:
        water_cand[:ui_y2, :ui_x2] = 0
    if px2 > px1 and py2 > py1:
        water_cand[py1:py2, px1:px2] = 0

    num, labels, _, _ = cv2.connectedComponentsWithStats(water_cand)
    grown = np.zeros_like(water_cand)
    for j in range(1, num):
        comp = labels == j
        if int(np.count_nonzero(comp & (seed_clean > 0))) >= 70:
            grown[comp] = 255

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


def segment_smooth_water(
    crop: np.ndarray,
    config: FishShadowConfig,
    full_frame_size: tuple[int, int],
    offset: PixelRect,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (filled_water_mask, pure_sea_mask)。

    - pure_sea_mask：严格平滑、无白反光、无草地的纯海水像素（用于估计真实海面中位亮度 med_v）；
    - filled_water_mask：将浮在海面内的月光反光、金边光环和鱼影空洞填平后的完整水域掩码。
    - 采用两阶段策略：优先匹配白天标准青蓝海面；未命中时自动切换至全天候（黄昏/夕阳/阴天/夜晚/HDR/护眼暖屏）
      自适应水体检测，利用 B-R 物理不变量稳定区分海水与各时段草地/沙滩/木桥/白雪。
    """
    h, w = crop.shape[:2]
    empty = np.zeros((h, w), dtype=np.uint8)
    if h < 20 or w < 20:
        return empty, empty

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m1 = cv2.boxFilter(gray, cv2.CV_32F, (11, 11))
    m2 = cv2.boxFilter(gray * gray, cv2.CV_32F, (11, 11))
    local_std = np.sqrt(np.maximum(0.0, m2 - m1 * m1))

    lo_h, lo_s, lo_v = config.water_hsv.lower
    hi_h, hi_s, hi_v = config.water_hsv.upper

    B_ch = crop[:, :, 0].astype(np.int16)
    G_ch = crop[:, :, 1].astype(np.int16)
    R_ch = crop[:, :, 2].astype(np.int16)
    b_minus_r = B_ch - R_ch
    g_minus_r = G_ch - R_ch
    b_minus_g = B_ch - G_ch

    # 阶段 1：标准青蓝海面（兼顾近岸浅青绿海水 B-G≈+3~+5，避免原 B-G>=6 误切白天浅海）
    cool_day = (b_minus_r >= 24) & (g_minus_r >= 20) & (b_minus_g >= -8)
    lo_v_eff = max(lo_v, 70)
    hi_v_eff = max(min(hi_v, 225), 195)
    base_sea = (
        (H >= max(lo_h, 84))
        & (H <= min(hi_h, 116))
        & (S >= max(min(lo_s, 130), 115))
        & (V >= lo_v_eff)
        & (V <= hi_v_eff)
        & cool_day
        & (local_std <= min(config.water_max_texture_std, 5.4))
    )

    fw, fh = full_frame_size
    ui_x2 = max(0, min(w, int(fw * 0.24) - offset.x))
    ui_y2 = max(0, min(h, int(fh * 0.34) - offset.y))
    if ui_x2 > 0 and ui_y2 > 0:
        base_sea[:ui_y2, :ui_x2] = False

    min_seed_px = max(80, int(h * w * 0.04))
    adaptive_mode = False

    if int(np.count_nonzero(base_sea)) < min_seed_px:
        # 阶段 2：全天候自适应海面（黄昏暖金青、金色晚霞、阴天低饱和、夜晚深蓝/紫夜、护眼暖屏、HDR）
        # 分光路物理隔离：
        # - 凉色/夜晚/阴天海面(H∈[80,128])：允许低亮度(V>=36)与低饱和(S>=52)，要求 B-R>=18 且 B-G>=-12；
        # - 黄昏/夕阳/护眼暖屏海面(H∈[58,86])：日落高照度(V>=78)，要求 G-R>=40 且 B-R>=12；
        # - 极端金色晚霞海面(H∈[54,76])：要求 V>=85、G-R>=48 且 B-R>=0；
        # 以上同时严格排除各时段草地(B-R<=-3)、暗夜松树林(H≈70,V≈60,B-R≈13)、沙滩(B-R<=-18)、木桥与白雪。
        adaptive_mode = True
        gx_ad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy_ad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        aniso_ad = cv2.blur(gy_ad, (25, 13)) / (cv2.blur(gx_ad, (25, 13)) + 2.5)
        # 偏绿水体 (B-G<-4 或 H<86) 必须足够平滑或呈水平水波各向异性，彻底排除浅滩发光水草/草地团块 (lstd≈3.5+, aniso≈1.0)
        green_tex_ok = (local_std <= 2.3) | (aniso_ad >= 1.65)
        tex_ok = local_std <= max(6.2, min(config.water_max_texture_std * 1.12, 6.8))
        cool_night_overcast = (
            (H >= 80)
            & (H <= 128)
            & (S >= 52)
            & (V >= 36)
            & (V <= 238)
            & (b_minus_r >= 18)
            & (b_minus_g >= -12)
            & ((g_minus_r >= 14) | ((H >= 96) & (b_minus_g >= 8)))
            & tex_ok
            & (((H >= 86) & (b_minus_g >= -4)) | green_tex_ok)
        )
        warm_dusk = (
            (H >= 58)
            & (H <= 86)
            & (S >= 65)
            & (V >= 78)
            & (V <= 238)
            & (g_minus_r >= 40)
            & (b_minus_r >= 12)
            & green_tex_ok
        )
        golden_sunset = (
            (H >= 54)
            & (H <= 76)
            & (S >= 78)
            & (S <= 215)
            & (V >= 85)
            & (V <= 235)
            & (g_minus_r >= 48)
            & (b_minus_r >= 0)
            & green_tex_ok
        )
        base_sea = cool_night_overcast | warm_dusk | golden_sunset
        if ui_x2 > 0 and ui_y2 > 0:
            base_sea[:ui_y2, :ui_x2] = False
        if int(np.count_nonzero(base_sea)) < min_seed_px:
            # 阶段 3：粉红/暖橙晚霞海面（B-R 为负，依靠水平海波纹各向异性种子 + 低饱和区域生长）
            return _segment_sunset_rippled_sea(crop, hsv, gray, local_std, full_frame_size, offset, config)

    if not adaptive_mode:
        hist = cv2.calcHist([hsv], [0, 1], base_sea.astype(np.uint8), [18, 18], [82, 118, 112, 256])
        pi, pj = np.unravel_index(np.argmax(hist), hist.shape)
        h_sea = 82 + int(pi) * 2 + 1
        s_sea = 112 + int(pj) * 8 + 4
        h_tol, s_tol = 8, 36
        v_lo_cluster, v_hi_cluster = lo_v_eff, hi_v_eff
        std_cap = min(config.water_max_texture_std, 5.8)
        ch_guard = cool_day
    else:
        h_vals = H[base_sea]
        s_vals = S[base_sea]
        h_sea = int(np.median(h_vals))
        s_sea = int(np.median(s_vals))
        h_tol, s_tol = 10, 40
        v_lo_cluster = 34 if h_sea >= 80 else 74
        v_hi_cluster = 240
        std_cap = max(6.4, min(config.water_max_texture_std * 1.18, 7.0))
        if h_sea >= 86:
            ch_guard = (b_minus_r >= 14) & ((g_minus_r >= 10) | ((H >= 96) & (b_minus_g >= 6)))
        elif h_sea >= 80:
            ch_guard = (b_minus_r >= 14) & (g_minus_r >= 10) & (((b_minus_g >= -4) & (H >= 86)) | green_tex_ok)
        else:
            ch_guard = (b_minus_r >= -2) & (g_minus_r >= 36) & green_tex_ok

    pure_sea = (
        (np.abs(H.astype(np.int16) - h_sea) <= h_tol)
        & (np.abs(S.astype(np.int16) - s_sea) <= s_tol)
        & ch_guard
        & (local_std <= std_cap)
        & (V >= v_lo_cluster)
        & (V <= v_hi_cluster)
    ).astype(np.uint8) * 255

    if ui_x2 > 0 and ui_y2 > 0:
        pure_sea[:ui_y2, :ui_x2] = 0

    pure_sea = cv2.morphologyEx(pure_sea, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    # 将浮在纯海面附近的亮白月光反光与金边鱼光环并入海面闭运算（避免游在反光/金环里的鱼被踢出水面）
    glare_mask = ((V >= 175) & (S <= 155)).astype(np.uint8) * 255
    gold_glow = build_hsv_mask(crop, [config.gold_hsv])
    gx1 = max(0, int(fw * 0.44) - offset.x)
    gy1 = max(0, int(fh * 0.35) - offset.y)
    gx2 = min(w, int(fw * 0.56) - offset.x)
    gy2 = min(h, int(fh * 0.74) - offset.y)
    if gx2 > gx1 and gy2 > gy1:
        gold_glow[gy1:gy2, gx1:gx2] = 0
        glare_mask[gy1:gy2, gx1:gx2] = 0

    near_sea = cv2.dilate(pure_sea, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    sea_merged = cv2.bitwise_or(pure_sea, cv2.bitwise_and(cv2.bitwise_or(glare_mask, gold_glow), near_sea))
    sea_closed = cv2.morphologyEx(sea_merged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))

    # 外轮廓填洞法（RETR_EXTERNAL）：100% 填平任意大小鱼影内部洞，同时绝不向外扩张吞草地或蓝礁石
    wcnts, _ = cv2.findContours(sea_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = float(max(1, h * w))
    filled = np.zeros_like(pure_sea)
    for wc in wcnts:
        if cv2.contourArea(wc) / roi_area >= 0.08:
            cv2.drawContours(filled, [wc], -1, 255, -1)

    if len(config.exclude_player_box) == 4:
        pbox = NormalizedROI(*config.exclude_player_box).to_pixels(fw, fh)
        px1 = max(0, pbox.x - offset.x)
        py1 = max(0, pbox.y - offset.y)
        px2 = min(w, pbox.x2 - offset.x)
        py2 = min(h, pbox.y2 - offset.y)
        if px2 > px1 and py2 > py1:
            filled[py1:py2, px1:px2] = 0
            pure_sea[py1:py2, px1:px2] = 0

    return filled, pure_sea


class FishShadowDetector:
    """结合防反光主海色平滑分割与实心黑鱼影/金边双核验证的实机鱼影检测器。"""

    def __init__(self, config: FishShadowConfig, project_root: Path | None = None) -> None:
        self.config = config
        self._project_root = project_root
        self._onnx: ONNXYOLODetector | None = None
        self._last_frame: Frame | None = None
        self._last_coast: CoastlineObservation | None = None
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

    def extract_coastline(self, frame: Frame) -> CoastlineObservation:
        """从主视野提取海面分布与海岸线几何倾角（自动 960px 归一化），供海岸线寻路使用。"""
        if frame is self._last_frame and self._last_coast is not None and self._last_coast.has_water:
            return self._last_coast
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
            return CoastlineObservation(False, 0.0, (0.5, 0.5), 0.5, 0.0)

        water, _ = segment_smooth_water(crop, self.config, (work_frame.width, work_frame.height), offset)
        obs = self._coast_geometry(water, offset, work_frame)
        if obs.has_water and obs.water_ratio >= 0.06:
            return obs

        # 栈桥/码头遮挡远海或黄昏/夜晚偏色时，回退探测近岸浅水区（基于 B-R 物理不变量排除草地、木桥与红沙滩）
        nav_roi = NormalizedROI(0.04, 0.14, 0.92, 0.72)
        ncrop, noff = crop_normalized(work_frame, nav_roi)
        if ncrop.size == 0:
            return obs
        hsv = cv2.cvtColor(ncrop, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        B = ncrop[:, :, 0].astype(np.int16)
        G = ncrop[:, :, 1].astype(np.int16)
        R = ncrop[:, :, 2].astype(np.int16)
        gray = cv2.cvtColor(ncrop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        m1 = cv2.boxFilter(gray, cv2.CV_32F, (11, 11))
        m2 = cv2.boxFilter(gray * gray, cv2.CV_32F, (11, 11))
        lstd = np.sqrt(np.maximum(0.0, m2 - m1 * m1))
        ngx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        ngy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        naniso = cv2.blur(ngy, (25, 13)) / (cv2.blur(ngx, (25, 13)) + 2.5)
        ngreen_ok = (lstd <= 2.3) | (naniso >= 1.65)
        shallow = (
            (
                (H >= 80)
                & (H <= 128)
                & (S >= 52)
                & (V >= 36)
                & (V <= 238)
                & ((B - R) >= 18)
                & ((B - G) >= -14)
                & (((G - R) >= 14) | ((H >= 96) & ((B - G) >= 8)))
                & (lstd <= 12.5)
                & (((H >= 86) & ((B - G) >= -4)) | ngreen_ok)
            )
            | (
                (H >= 58)
                & (H <= 86)
                & (S >= 65)
                & (V >= 78)
                & (V <= 238)
                & ((G - R) >= 40)
                & ((B - R) >= 12)
                & ngreen_ok
            )
            | (
                (H >= 54)
                & (H <= 76)
                & (S >= 78)
                & (S <= 215)
                & (V >= 85)
                & (V <= 235)
                & ((G - R) >= 48)
                & ((B - R) >= 0)
                & ngreen_ok
            )
        ).astype(np.uint8) * 255
        ui_x2 = max(0, min(ncrop.shape[1], int(work_frame.width * 0.24) - noff.x))
        ui_y2 = max(0, min(ncrop.shape[0], int(work_frame.height * 0.34) - noff.y))
        if ui_x2 > 0 and ui_y2 > 0:
            shallow[:ui_y2, :ui_x2] = 0
        shallow = cv2.morphologyEx(shallow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        shallow = cv2.morphologyEx(shallow, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        if len(self.config.exclude_player_box) == 4:
            pbox = NormalizedROI(*self.config.exclude_player_box).to_pixels(work_frame.width, work_frame.height)
            px1, py1 = max(0, pbox.x - noff.x), max(0, pbox.y - noff.y)
            px2, py2 = min(ncrop.shape[1], pbox.x2 - noff.x), min(ncrop.shape[0], pbox.y2 - noff.y)
            if px2 > px1 and py2 > py1:
                shallow[py1:py2, px1:px2] = 0
        shallow_obs = self._coast_geometry(shallow, noff, work_frame)
        if shallow_obs.has_water:
            return shallow_obs
        # 若晚霞/日落导致冷色与暖青色浅水均未命中，则在扩大导航窗内执行一次水平波纹晚霞海面兜底
        sun_filled, _ = _segment_sunset_rippled_sea(
            ncrop, hsv, gray, lstd, (work_frame.width, work_frame.height), noff, self.config
        )
        sun_obs = self._coast_geometry(sun_filled, noff, work_frame)
        return sun_obs if sun_obs.has_water else obs

    @staticmethod
    def _coast_geometry(water: np.ndarray, offset: PixelRect, work_frame: Frame) -> CoastlineObservation:
        h, w = water.shape[:2]
        water_px = int(cv2.countNonZero(water))
        ratio = water_px / float(max(1, h * w))
        if ratio < 0.04:
            return CoastlineObservation(False, ratio, (0.5, 0.5), 0.5, 0.0, water_mask=water, roi_offset=offset)

        m = cv2.moments(water, binaryImage=True)
        cx_norm = (offset.x + (m["m10"] / max(1e-5, m["m00"]))) / float(max(1, work_frame.width))
        cy_norm = (offset.y + (m["m01"] / max(1e-5, m["m00"]))) / float(max(1, work_frame.height))

        xs_sample: list[float] = []
        ys_sample: list[float] = []
        step = max(4, w // 48)
        for col in range(0, w, step):
            # 玩家遮罩的底边不是海岸，拟合时排除人物所在的窄带。
            if .425 < (offset.x+col)/work_frame.width < .575:
                continue
            col_ys = np.nonzero(water[:, col])[0]
            if col_ys.size > 8:
                y_bot = int(col_ys.max())
                if y_bot < h - 4:
                    xs_sample.append(float(col))
                    ys_sample.append(float(y_bot))

        slope_deg = 0.0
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

        return CoastlineObservation(
            has_water=True,
            water_ratio=round(ratio, 4),
            water_center_norm=(round(cx_norm, 3), round(cy_norm, 3)),
            coast_y_center_norm=round(float(np.clip(coast_y_norm, 0.0, 1.0)), 3),
            coast_slope_deg=round(slope_deg, 2),
            water_mask=water,
            roi_offset=offset,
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
            s_lo = 142
        else:
            dh = np.abs(h.astype(np.int16) - med_h)
            hue_ok = np.minimum(dh, 180 - dh) <= 28
            s_lo = max(24, min(142, med_s - 45))
        dark = ((water > 0) & hue_ok & (s > s_lo)
                & (cv2.subtract(local_v, v) >= 7) & (cv2.subtract(bg, v) >= 10))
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
            # 排除全黑过场；夜间真实海面(med_v≈42~80)放行，树林阴影已由 B-R 通道不变量在海面分割期排除
            if med_v < 36:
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
            if is_warm_rippled_sea:
                eff_delta = np.maximum(eff_delta, 24).astype(np.uint8)
            abs_v_cap = cv2.subtract(local_v, eff_delta)
        else:
            is_warm_rippled_sea = False
            eff_delta = np.full_like(V, self.config.dark_contrast_delta, dtype=np.uint8)
            abs_v_cap = np.full_like(V, self.config.dark_v_max, dtype=np.uint8)

        ksize = max(75, (min(h, w) // 4) | 1)
        bg_v = cv2.GaussianBlur(v_work, (ksize, ksize), 0)
        contrast = cv2.subtract(bg_v, V)

        # 实心黑鱼影判据：相对局部暗 >= eff_delta、绝对亮度 <= local_v - eff_delta、色相/饱和度跟随当前时段海面（支持0/179环形晚霞色相）
        if 80 <= med_h <= 120 and med_s >= 120:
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
                if surround < 0.86:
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
            if is_warm_rippled_sea:
                eff_core_delta = max(eff_core_delta, 36.0)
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

        if inner_water is not None and local_v is not None and not is_warm_rippled_sea:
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
        return candidates, water_mask

    def detect(self, frame: Frame, *, max_y_ratio: float = 1.) -> RecognitionResult:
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

        water_mask: np.ndarray | None = None
        if self._onnx is not None:
            candidates = self._detect_with_onnx(crop, offset)
            algo = "FishShadow(ONNX)"
        else:
            candidates, water_mask = self._detect_with_cv(crop, offset, (work_frame.width, work_frame.height))
            if water_mask is not None:
                obs_cached = self._coast_geometry(water_mask, offset, work_frame)
                if obs_cached.has_water and obs_cached.water_ratio >= 0.06:
                    self._last_frame = frame
                    self._last_coast = obs_cached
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
