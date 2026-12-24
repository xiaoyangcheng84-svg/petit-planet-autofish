"""多模式视觉定位与朝向解算器（参考 BetterGI 小地图匹配 + 视觉里程计 + MaaPetit 3D 信标追踪）。"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import cv2
import numpy as np

from petit_fish.core.config import NavigationConfig, resolve_project_path
from petit_fish.core.types import Frame, OverlayBox, PixelRect, Pose2D
from petit_fish.vision.recognizers import build_hsv_mask
from petit_fish.vision.roi import crop_normalized, imread_unicode

logger = logging.getLogger("petit_fish.nav.localizer")


def wrap_angle_deg(angle: float) -> float:
    """将角度归一化至 [-180, 180)。"""
    return (angle + 180.0) % 360.0 - 180.0


def build_annular_mask(size: int, inner_ratio: float = 0.22, outer_ratio: float = 0.45) -> np.ndarray:
    """构建环形掩码：屏蔽小地图中心玩家箭头与外圈圆框，只保留纯地形纹理参与匹配。"""
    mask = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    r_out = max(4, int(round(size * outer_ratio)))
    r_in = max(2, int(round(size * inner_ratio)))
    cv2.circle(mask, (c, c), r_out, 255, -1)
    cv2.circle(mask, (c, c), r_in, 0, -1)
    return mask


class HeadingEstimator:
    """从小地图中心玩家方向箭头精确解算世界朝向角（东=0°, 南=+90°, 北=-90°）。"""

    def __init__(self, config: NavigationConfig) -> None:
        self.config = config
        self._last_yaw: float = -90.0

    def estimate(self, minimap_bgr: np.ndarray) -> tuple[float, float]:
        """返回 (yaw_deg, confidence)。"""
        h, w = minimap_bgr.shape[:2]
        if h < 24 or w < 24:
            return self._last_yaw, 0.0

        cx, cy = w // 2, h // 2
        r = max(12, int(min(h, w) * 0.24))
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        patch = minimap_bgr[y1:y2, x1:x2]
        ph, pw = patch.shape[:2]
        pcx, pcy = pw / 2.0, ph / 2.0

        # 圆形裁剪防止混入周围地形边缘
        circle = np.zeros((ph, pw), dtype=np.uint8)
        cv2.circle(circle, (int(pcx), int(pcy)), max(6, min(ph, pw) // 2 - 1), 255, -1)

        # 1. 首先定位紧贴小地图几何中心的唯一白色玩家箭头主体（自然地形中低饱和极亮白色极其稀少）
        body_mask = cv2.bitwise_and(build_hsv_mask(patch, [self.config.player_arrow_hsv]), circle)
        body_cnt = None
        if cv2.countNonZero(body_mask) >= 10:
            contours, _ = cv2.findContours(body_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                # 选择包含或最接近中心点 (pcx, pcy) 且面积合理的轮廓
                def _center_dist(cnt: np.ndarray) -> float:
                    m = cv2.moments(cnt)
                    if m["m00"] <= 1e-4:
                        return 1e9
                    return math.hypot(m["m10"] / m["m00"] - pcx, m["m01"] / m["m00"] - pcy)

                valid_cnts = [c for c in contours if cv2.contourArea(c) >= 12.0]
                if valid_cnts:
                    body_cnt = min(valid_cnts, key=_center_dist)
                    if _center_dist(body_cnt) > min(ph, pw) * 0.28:
                        body_cnt = None

        if body_cnt is not None:
            # 将箭头白色本体与紧贴其 6px 邻域内的尖端高亮色合并为完整箭头，避免尖端色覆盖削平白色轮廓尖端
            cnt_mask = np.zeros((ph, pw), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [body_cnt], -1, 255, -1)
            near_arrow = cv2.dilate(cnt_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            tip_raw = cv2.bitwise_and(build_hsv_mask(patch, [self.config.arrow_tip_hsv]), near_arrow)
            combined = cv2.bitwise_or(cnt_mask, tip_raw)

            comb_cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            full_cnt = max(comb_cnts, key=cv2.contourArea) if comb_cnts else body_cnt
            pts = full_cnt.reshape(-1, 2).astype(np.float32)

            # 几何判据：完整箭头轮廓上距小地图旋转中心最远的顶点即锐角箭头尖端
            dists_c = np.hypot(pts[:, 0] - pcx, pts[:, 1] - pcy)
            far_idx = int(np.argmax(dists_c))
            far_pt = pts[far_idx]

            # 若在最远尖端 8px 内存在高饱和尖端色点，则取该局部尖端质心进一步精化
            tip_zone = np.zeros((ph, pw), dtype=np.uint8)
            cv2.circle(tip_zone, (int(round(far_pt[0])), int(round(far_pt[1]))), 8, 255, -1)
            tip_local = cv2.bitwise_and(tip_raw, tip_zone)

            if cv2.countNonZero(tip_local) >= 4:
                mt = cv2.moments(tip_local, binaryImage=True)
                if mt["m00"] > 1e-4:
                    tx = mt["m10"] / mt["m00"]
                    ty = mt["m01"] / mt["m00"]
                    if math.hypot(tx - pcx, ty - pcy) >= 4.0:
                        yaw = wrap_angle_deg(math.degrees(math.atan2(ty - pcy, tx - pcx)))
                        self._last_yaw = yaw
                        return yaw, 0.96

            if dists_c[far_idx] >= 5.0:
                yaw = wrap_angle_deg(math.degrees(math.atan2(float(far_pt[1]) - pcy, float(far_pt[0]) - pcx)))
                self._last_yaw = yaw
                return yaw, 0.90

        return self._last_yaw, 0.0


class MapMatchLocalizer:
    """BGI 风格小地图→大地图实时模板定位器（局部窗口追踪 + 全图重定位）。"""

    def __init__(
        self,
        config: NavigationConfig,
        map_image: np.ndarray | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.config = config
        self._heading = HeadingEstimator(config)
        self._work_scale = 0.5  # 降采样 0.5x 加速 4 倍，同时保持 ±2px 世界定位精度
        self._world_map_bgr: np.ndarray | None = None
        self._world_map_small: np.ndarray | None = None
        self._last_pos: tuple[float, float] | None = None
        self._annular_cache: dict[int, np.ndarray] = {}

        if map_image is not None:
            self.set_map_image(map_image)
        elif config.map_image_path:
            p = resolve_project_path(config.map_image_path, project_root)
            if p.exists():
                loaded = imread_unicode(p)
                if loaded is not None:
                    self.set_map_image(loaded)

    @property
    def has_map(self) -> bool:
        return self._world_map_small is not None

    def set_map_image(self, bgr: np.ndarray) -> None:
        self._world_map_bgr = bgr.copy()
        h, w = bgr.shape[:2]
        sw = max(32, int(round(w * self._work_scale)))
        sh = max(32, int(round(h * self._work_scale)))
        self._world_map_small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        self._last_pos = None

    def reset_track(self) -> None:
        self._last_pos = None

    def _get_mask(self, size: int) -> np.ndarray:
        if size not in self._annular_cache:
            self._annular_cache[size] = build_annular_mask(size)
        return self._annular_cache[size]

    def _match_patch(
        self,
        tpl: np.ndarray,
        mask: np.ndarray,
        search_center_small: tuple[int, int] | None = None,
        search_radius_small: int = 90,
    ) -> tuple[float, float, float]:
        """返回 (world_x, world_y, confidence)。"""
        assert self._world_map_small is not None
        mh, mw = self._world_map_small.shape[:2]
        th, tw = tpl.shape[:2]
        if mh < th or mw < tw:
            return 0.0, 0.0, 0.0

        if search_center_small is not None:
            scx, scy = search_center_small
            x1 = max(0, scx - search_radius_small - tw // 2)
            y1 = max(0, scy - search_radius_small - th // 2)
            x2 = min(mw, scx + search_radius_small + tw // 2)
            y2 = min(mh, scy + search_radius_small + th // 2)
            if (x2 - x1) < tw or (y2 - y1) < th:
                x1, y1, x2, y2 = 0, 0, mw, mh
            region = self._world_map_small[y1:y2, x1:x2]
        else:
            x1, y1 = 0, 0
            region = self._world_map_small

        res = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        cx_small = x1 + max_loc[0] + tw / 2.0
        cy_small = y1 + max_loc[1] + th / 2.0
        wx = cx_small / self._work_scale
        wy = cy_small / self._work_scale
        return float(wx), float(wy), float(max_val)

    def localize(self, frame: Frame) -> tuple[Pose2D | None, list[OverlayBox]]:
        crop, offset = crop_normalized(frame, self.config.minimap_roi)
        if crop.size == 0:
            return None, []

        yaw_deg, yaw_conf = self._heading.estimate(crop)
        if not self.has_map:
            return None, [OverlayBox(offset, "Minimap (No WorldMap)", (0, 180, 255), 1)]

        # 居中取正方形小地图内容并缩放到匹配世界跨度
        ch, cw = crop.shape[:2]
        side = min(ch, cw)
        sy = (ch - side) // 2
        sx = (cw - side) // 2
        sq = crop[sy : sy + side, sx : sx + side]

        tpl_size = max(24, int(round(self.config.minimap_world_span * self._work_scale)))
        tpl = cv2.resize(sq, (tpl_size, tpl_size), interpolation=cv2.INTER_AREA)
        mask = self._get_mask(tpl_size)

        wx, wy, conf = 0.0, 0.0, 0.0
        if self._last_pos is not None:
            sc = (int(round(self._last_pos[0] * self._work_scale)), int(round(self._last_pos[1] * self._work_scale)))
            wx, wy, conf = self._match_patch(tpl, mask, search_center_small=sc, search_radius_small=85)

        if conf < 0.52:
            wx, wy, conf = self._match_patch(tpl, mask, search_center_small=None)

        if conf < 0.30:
            return None, [OverlayBox(offset, f"Loc Lost ({conf:.2f})", (40, 60, 255), 2)]

        self._last_pos = (wx, wy)
        pose = Pose2D(x=wx, y=wy, yaw_deg=yaw_deg, confidence=round(min(conf, max(0.5, yaw_conf)), 3), source="map_match")
        overlays = [
            OverlayBox(
                offset,
                f"Pos({wx:.0f},{wy:.0f}) Yaw {yaw_deg:.0f}deg [{conf:.2f}]",
                (70, 235, 160),
                2,
            )
        ]
        return pose, overlays


class MinimapOdometryLocalizer:
    """免大地图底图的视觉里程计定位器（基于小地图相位相关位移积分）。"""

    def __init__(self, config: NavigationConfig, origin: tuple[float, float] = (0.0, 0.0)) -> None:
        self.config = config
        self._heading = HeadingEstimator(config)
        self._x, self._y = origin
        self._prev_gray: np.ndarray | None = None
        self._hanning: np.ndarray | None = None

    def set_origin(self, x: float, y: float) -> None:
        self._x, self._y = x, y
        self._prev_gray = None

    def localize(self, frame: Frame) -> tuple[Pose2D | None, list[OverlayBox]]:
        crop, offset = crop_normalized(frame, self.config.minimap_roi)
        if crop.size == 0:
            return None, []

        yaw_deg, _ = self._heading.estimate(crop)
        ch, cw = crop.shape[:2]
        side = min(ch, cw)
        sq = crop[(ch - side) // 2 : (ch + side) // 2, (cw - side) // 2 : (cw + side) // 2]
        gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 屏蔽中心玩家箭头区域避免旋转影响相位相关
        c = side // 2
        cv2.circle(gray, (c, c), max(6, int(side * 0.22)), float(gray.mean()), -1)

        if self._hanning is None or self._hanning.shape != gray.shape:
            self._hanning = cv2.createHanningWindow((side, side), cv2.CV_32F)

        conf = 0.75
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            (shift_x, shift_y), response = cv2.phaseCorrelate(self._prev_gray, gray, window=self._hanning)
            scale = self.config.minimap_world_span / float(max(1, side))
            # 纹理向左移 -> 玩家向右移
            if response > 0.12 and math.hypot(shift_x, shift_y) < side * 0.35:
                self._x -= shift_x * scale
                self._y -= shift_y * scale
                conf = min(1.0, float(response) + 0.3)
        self._prev_gray = gray

        pose = Pose2D(x=self._x, y=self._y, yaw_deg=yaw_deg, confidence=round(conf, 3), source="odometry")
        overlays = [OverlayBox(offset, f"Odom({self._x:.0f},{self._y:.0f}) Yaw {yaw_deg:.0f}", (80, 210, 255), 2)]
        return pose, overlays


class BeaconTracker:
    """MaaPetit 风格 3D 导航信标视觉追踪器：识别视野中的导航信标光柱并返回转向偏航与接近度。"""

    def __init__(self, config: NavigationConfig) -> None:
        self.config = config

    def detect(self, frame: Frame) -> tuple[bool, float, float, list[OverlayBox]]:
        """返回 (found, yaw_error_deg, proximity_ratio, overlays)。"""
        crop, offset = crop_normalized(frame, self.config.beacon_roi)
        if crop.size == 0:
            return False, 0.0, 0.0, []

        mask = build_hsv_mask(crop, [self.config.beacon_hsv])
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, 0.0, 0.0, [OverlayBox(offset, "Beacon Search", (140, 180, 220), 1)]

        best = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(best))
        if area < 45.0:
            return False, 0.0, 0.0, [OverlayBox(offset, "Beacon Search", (140, 180, 220), 1)]

        bx, by, bw, bh = cv2.boundingRect(best)
        global_box = PixelRect(offset.x + bx, offset.y + by, bw, bh)
        # 水平偏离屏幕中心 -> 估算偏航角误差（假设水平视野 FOV ~ 72°）
        center_x = frame.width / 2.0
        norm_offset = (global_box.center[0] - center_x) / max(1.0, center_x)
        yaw_error_deg = norm_offset * 36.0
        proximity = min(1.0, (bw * bh) / float(max(1, offset.w * offset.h) * 0.12))

        overlays = [
            OverlayBox(global_box, f"BEACON err={yaw_error_deg:+.1f}deg prox={proximity:.2f}", (255, 225, 40), 2)
        ]
        return True, float(yaw_error_deg), float(proximity), overlays


class UnifiedLocalizer:
    """根据配置自动选择大地图定位或视觉里程计的统一封装。"""

    def __init__(
        self,
        config: NavigationConfig,
        map_image: np.ndarray | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.config = config
        self.map_localizer = MapMatchLocalizer(config, map_image=map_image, project_root=project_root)
        self.odom_localizer = MinimapOdometryLocalizer(config)
        self.beacon_tracker = BeaconTracker(config)

    def set_map_image(self, bgr: np.ndarray) -> None:
        self.map_localizer.set_map_image(bgr)

    def reset(self, origin: tuple[float, float] = (0.0, 0.0)) -> None:
        self.map_localizer.reset_track()
        self.odom_localizer.set_origin(*origin)

    def localize(self, frame: Frame) -> tuple[Pose2D | None, list[OverlayBox]]:
        backend = self.config.localizer_backend.lower()
        if backend == "odometry":
            return self.odom_localizer.localize(frame)
        if backend == "map_match":
            return self.map_localizer.localize(frame)
        # auto: 优先使用有底图的大地图匹配，无底图自动降级至视觉里程计
        if self.map_localizer.has_map:
            pose, overlays = self.map_localizer.localize(frame)
            if pose is not None:
                return pose, overlays
        return self.odom_localizer.localize(frame)
