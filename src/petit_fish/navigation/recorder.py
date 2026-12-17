"""BGI 风格实时路线录制器：边跑图边自动按距离采样小地图坐标，一键打标钓点并导出 JSON。"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable

from petit_fish.core.types import Pose2D
from petit_fish.navigation.localizer import UnifiedLocalizer
from petit_fish.navigation.schema import NavigationRoute, RouteInfo, Waypoint
from petit_fish.platform.capture import BaseCapture

logger = logging.getLogger("petit_fish.nav.recorder")


class RouteRecorder:
    """后台监测实时小地图位姿，自动录制移动轨迹路径点并支持手动标记钓点。"""

    def __init__(
        self,
        capture: BaseCapture,
        localizer: UnifiedLocalizer,
        sample_distance: float = 48.0,
        poll_interval_sec: float = 0.2,
        on_point_added: Callable[[Waypoint, Pose2D], None] | None = None,
    ) -> None:
        self._capture = capture
        self._localizer = localizer
        self._sample_distance = sample_distance
        self._poll_interval = poll_interval_sec
        self._on_point_added = on_point_added

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.points: list[Waypoint] = []
        self.last_pose: Pose2D | None = None

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, clear_existing: bool = True) -> None:
        if self.is_recording:
            return
        with self._lock:
            if clear_existing:
                self.points.clear()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="RouteRecorderThread", daemon=True)
        self._thread.start()
        logger.info("已开始录制自动寻路路线 (采样步距=%.0fpx)", self._sample_distance)

    def stop(self) -> list[Waypoint]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        with self._lock:
            logger.info("录制结束，共采集 %d 个路径点", len(self.points))
            return list(self.points)

    def mark_fish_spot(self, name: str = "", max_catches: int = 2) -> Waypoint | None:
        """在当前实时位姿打一个钓点标记（自动记录面向水面的 face_yaw）。"""
        with self._lock:
            pose = self.last_pose
            if pose is None:
                frame = self._capture.grab()
                if frame is not None:
                    pose, _ = self._localizer.localize(frame)
            if pose is None:
                return None
            wp = Waypoint(
                id=len(self.points) + 1,
                name=name or f"钓点-{len(self.points) + 1}",
                x=round(pose.x, 1),
                y=round(pose.y, 1),
                type="fish_spot",
                move_mode="run",
                action="fish",
                face_yaw=round(pose.yaw_deg, 1),
                max_catches=max_catches,
            )
            self.points.append(wp)
        if self._on_point_added:
            self._on_point_added(wp, pose)
        return wp

    def build_route(self, name: str, map_image: str = "assets/maps/sim_coast_map.png", loop: bool = True) -> NavigationRoute:
        with self._lock:
            pts = [wp.model_copy(update={"id": i + 1}) for i, wp in enumerate(self.points)]
        return NavigationRoute(
            name=name,
            info=RouteInfo(description="通过实时路线录制器生成的自动寻路路线", map_image=map_image, loop=loop),
            positions=pts,
        )

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            frame = self._capture.grab()
            if frame is not None:
                pose, _ = self._localizer.localize(frame)
                if pose is not None:
                    self.last_pose = pose
                    added: Waypoint | None = None
                    with self._lock:
                        if not self.points:
                            added = Waypoint(
                                id=1,
                                name="起点",
                                x=round(pose.x, 1),
                                y=round(pose.y, 1),
                                type="path",
                            )
                            self.points.append(added)
                        else:
                            prev = self.points[-1]
                            if math.hypot(pose.x - prev.x, pose.y - prev.y) >= self._sample_distance:
                                added = Waypoint(
                                    id=len(self.points) + 1,
                                    name=f"路点-{len(self.points) + 1}",
                                    x=round(pose.x, 1),
                                    y=round(pose.y, 1),
                                    type="path",
                                )
                                self.points.append(added)
                    if added is not None and self._on_point_added is not None:
                        self._on_point_added(added, pose)
            self._stop_event.wait(self._poll_interval)
