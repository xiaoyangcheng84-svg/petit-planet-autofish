"""核心数据结构定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any

import numpy as np


class FishingMode(str, Enum):
    """钓鱼与寻路运行模式。"""

    FIXED = "fixed"
    HOOK_ONLY = "hook_only"
    PATROL = "patrol"
    FARM = "farm"
    LINE = "line"
    ROUTE = "route"
    NAV_ONLY = "nav_only"


POND_MODES = (FishingMode.FARM, FishingMode.LINE)


class FishTargetFilter(str, Enum):
    """鱼影筛选策略（参考 MaaPetit 策略设计）。"""

    ALL = "all"
    GOLD_FIRST = "gold_first"
    GOLD_ONLY = "gold_only"


class TensionZone(str, Enum):
    """红线张力分区状态。"""

    SAFE = "safe"
    WARNING = "warning"
    DANGER = "danger"


class ReelCommand(str, Enum):
    """收线控制器输出动作。"""

    HOLD = "hold"
    RELEASE = "release"
    TAP = "tap"


@dataclass(frozen=True)
class PixelRect:
    """像素坐标系下的矩形区域 (x, y, w, h)。"""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def clamp(self, width: int, height: int) -> PixelRect:
        x1 = max(0, min(self.x, width))
        y1 = max(0, min(self.y, height))
        x2 = max(x1, min(self.x2, width))
        y2 = max(y1, min(self.y2, height))
        return PixelRect(x1, y1, x2 - x1, y2 - y1)


@dataclass(frozen=True)
class NormalizedROI:
    """归一化 ROI [x, y, w, h]，取值范围 0.0~1.0，自动适配任意分辨率。"""

    x: float
    y: float
    w: float
    h: float

    def to_pixels(self, frame_w: int, frame_h: int) -> PixelRect:
        px = int(round(self.x * frame_w))
        py = int(round(self.y * frame_h))
        pw = max(1, int(round(self.w * frame_w)))
        ph = max(1, int(round(self.h * frame_h)))
        return PixelRect(px, py, pw, ph).clamp(frame_w, frame_h)

    @classmethod
    def from_pixels(cls, rect: PixelRect, frame_w: int, frame_h: int) -> NormalizedROI:
        fw = max(1, frame_w)
        fh = max(1, frame_h)
        return cls(
            x=round(max(0.0, min(1.0, rect.x / fw)), 5),
            y=round(max(0.0, min(1.0, rect.y / fh)), 5),
            w=round(max(0.001, min(1.0, rect.w / fw)), 5),
            h=round(max(0.001, min(1.0, rect.h / fh)), 5),
        )

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.w, self.h]


@dataclass
class Frame:
    """单帧图像封装（统一采用 OpenCV BGR 格式）。"""

    image: np.ndarray
    timestamp: float = field(default_factory=time.perf_counter)
    frame_id: int = 0
    source: str = "unknown"

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    def crop(self, rect: PixelRect) -> np.ndarray:
        clamped = rect.clamp(self.width, self.height)
        if clamped.w <= 0 or clamped.h <= 0:
            return np.empty((0, 0, 3), dtype=self.image.dtype)
        return self.image[clamped.y : clamped.y2, clamped.x : clamped.x2]

    def crop_norm(self, roi: NormalizedROI) -> tuple[np.ndarray, PixelRect]:
        rect = roi.to_pixels(self.width, self.height)
        return self.crop(rect), rect


@dataclass
class FishShadowCandidate:
    """识别到的单个鱼影目标。"""

    box: PixelRect
    confidence: float
    is_gold: bool = False
    area_ratio: float = 0.0
    label: str = "fish_shadow"

    @property
    def center(self) -> tuple[int, int]:
        return self.box.center


@dataclass
class OverlayBox:
    """用于在调试预览和悬浮层上绘制的标注框。"""

    rect: PixelRect
    label: str = ""
    color_bgr: tuple[int, int, int] = (0, 255, 0)
    thickness: int = 2


@dataclass
class RecognitionResult:
    """MAA 风格统一识别返回结果。"""

    hit: bool
    score: float = 0.0
    box: PixelRect | None = None
    algorithm: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    overlays: list[OverlayBox] = field(default_factory=list)


@dataclass
class TensionSample:
    """单帧红线张力采样结果。"""

    raw_ratio: float
    filtered_tension: float
    predicted_tension: float
    slope: float
    zone: TensionZone
    red_pixels: int
    box: PixelRect | None = None


@dataclass
class BiteSample:
    """单帧咬钩检测融合结果。"""

    triggered: bool
    confidence: float
    motion_score: float
    splash_score: float
    bobber_drop_score: float
    indicator_score: float
    bobber_center: tuple[int, int] | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Pose2D:
    """角色在世界地图坐标系下的实时位姿 (x, y, yaw_deg)。"""

    x: float
    y: float
    yaw_deg: float
    confidence: float = 1.0
    source: str = "minimap"


@dataclass
class FishingStats:
    """单次挂机会话统计数据。"""

    started_at: float = field(default_factory=time.time)
    casts: int = 0
    bites: int = 0
    catches: int = 0
    gold_catches: int = 0
    line_breaks: int = 0
    missed_bites: int = 0
    stamina_refills: int = 0
    errors: int = 0
    waypoints_reached: int = 0
    spots_visited: int = 0
    unstuck_recoveries: int = 0
    current_state: str = "IDLE"
    current_route: str = ""
    current_waypoint: str = ""
    player_pos: tuple[float, float] = (0.0, 0.0)
    player_yaw: float = 0.0
    last_tension: float = 0.0
    last_zone: str = TensionZone.SAFE.value

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.time() - self.started_at)

    @property
    def catches_per_hour(self) -> float:
        hours = self.elapsed_seconds / 3600.0
        if hours < 1e-6:
            return 0.0
        return self.catches / hours

    def snapshot(self) -> dict[str, Any]:
        return {
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "casts": self.casts,
            "bites": self.bites,
            "catches": self.catches,
            "gold_catches": self.gold_catches,
            "line_breaks": self.line_breaks,
            "missed_bites": self.missed_bites,
            "stamina_refills": self.stamina_refills,
            "errors": self.errors,
            "waypoints_reached": self.waypoints_reached,
            "spots_visited": self.spots_visited,
            "unstuck_recoveries": self.unstuck_recoveries,
            "catches_per_hour": round(self.catches_per_hour, 1),
            "current_state": self.current_state,
            "current_route": self.current_route,
            "current_waypoint": self.current_waypoint,
            "player_pos": (round(self.player_pos[0], 1), round(self.player_pos[1], 1)),
            "player_yaw": round(self.player_yaw, 1),
            "last_tension": round(self.last_tension, 3),
            "last_zone": self.last_zone,
        }
