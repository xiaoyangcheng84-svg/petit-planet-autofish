"""结构化日志与 MAA 风格调试帧归档器。"""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from petit_fish.core.events import EventBus


class _EventBusLogHandler(logging.Handler):
    def __init__(self, event_bus: EventBus) -> None:
        super().__init__()
        self._event_bus = event_bus

    def emit(self, record: logging.LogRecord) -> None:
        self._event_bus.publish(
            "log",
            level=record.levelname,
            message=self.format(record),
            logger=record.name,
        )


def setup_logging(
    log_dir: Path,
    level: str = "INFO",
    event_bus: EventBus | None = None,
) -> logging.Logger:
    """初始化全局日志记录器（控制台 + 按天文件 + 可选 GUI 事件流）。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("petit_fish")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    for old in list(logger.handlers):
        try:
            old.close()
        except Exception:
            pass
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if sys.stderr is not None:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    log_file = log_dir / f"petit_fish_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if event_bus is not None:
        bus_handler = _EventBusLogHandler(event_bus)
        bus_handler.setFormatter(formatter)
        logger.addHandler(bus_handler)

    return logger


class DebugFrameArchiver:
    """保存异常帧与命中帧，便于像 MAA 一样离线复盘调参。"""

    def __init__(self, log_dir: Path, save_error: bool = True, save_hit: bool = False) -> None:
        self.error_dir = log_dir / "on_error"
        self.hit_dir = log_dir / "on_hit"
        self.snapshot_dir = log_dir / "snapshots"
        self.save_error = save_error
        self.save_hit = save_hit

    def _save(self, directory: Path, tag: str, image: np.ndarray, meta: dict[str, Any] | None = None) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:40]
        path = directory / f"{stamp}_{safe_tag}.png"
        # Windows 中文路径兼容：使用 imencode 写出
        ok, buf = cv2.imencode(".png", image)
        if ok:
            path.write_bytes(buf.tobytes())
        return path

    def archive_error(self, tag: str, image: np.ndarray) -> Path | None:
        if not self.save_error or image is None or image.size == 0:
            return None
        return self._save(self.error_dir, tag, image)

    def archive_hit(self, tag: str, image: np.ndarray) -> Path | None:
        if not self.save_hit or image is None or image.size == 0:
            return None
        return self._save(self.hit_dir, tag, image)

    def save_snapshot(self, tag: str, image: np.ndarray) -> Path:
        return self._save(self.snapshot_dir, tag, image)
