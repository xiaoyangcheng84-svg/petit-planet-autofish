"""结构化日志与 MAA 风格调试帧归档器。"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
import time
import threading
from collections import deque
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


def prune_logs_and_frames(
    log_dir: Path,
    *,
    max_error_files: int = 60,
    max_snapshot_files: int = 60,
    max_log_days: int = 7,
    max_archive_mb: int = 300,
    keep_log: Path | None = None,
) -> int:
    """自动清理旧日志与多余截屏，防止挂机长期运行占满磁盘。返回删除文件数。"""
    if not log_dir.exists():
        return 0
    removed = 0

    def _prune_png_dir(directory: Path, limit: int) -> None:
        nonlocal removed
        if limit <= 0 or not directory.exists():
            return
        files = sorted(
            (p for p in directory.glob("*.png") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        for old in files[: max(0, len(files) - limit)]:
            try:
                old.unlink()
                removed += 1
            except OSError:
                pass

    _prune_png_dir(log_dir / "on_error", max_error_files)
    _prune_png_dir(log_dir / "on_hit", max_error_files)
    _prune_png_dir(log_dir / "cook_debug", 12)
    _prune_png_dir(log_dir / "samples", 120)
    _prune_png_dir(log_dir / "pier_triggers", max_error_files)
    _prune_png_dir(log_dir / "snapshots", max_snapshot_files)

    if max_log_days > 0:
        cutoff = datetime.now() - timedelta(days=max_log_days)
        active = keep_log.resolve() if keep_log is not None else None
        for log_file in log_dir.glob("petit_fish_*.log"):
            if not log_file.is_file():
                continue
            if active is not None and log_file.resolve() == active:
                continue
            try:
                mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
                if mtime < cutoff:
                    log_file.unlink()
                    removed += 1
            except OSError:
                pass

    if max_archive_mb > 0:
        cap_bytes = max_archive_mb * 1024 * 1024
        all_files = [p for p in log_dir.rglob("*") if p.is_file()]
        total = 0
        for p in all_files:
            try:
                total += p.stat().st_size
            except OSError:
                pass
        if total > cap_bytes:
            # 优先删除最旧的 PNG 截屏，绝不误删当天运行日志
            pngs = sorted(
                (p for p in all_files if p.suffix.lower() == ".png"),
                key=lambda p: p.stat().st_mtime,
            )
            for old in pngs:
                if total <= cap_bytes:
                    break
                try:
                    sz = old.stat().st_size
                    old.unlink()
                    total -= sz
                    removed += 1
                except OSError:
                    pass

    return removed


def setup_logging(
    log_dir: Path,
    level: str = "INFO",
    event_bus: EventBus | None = None,
    *,
    auto_cleanup: bool = True,
    max_error_files: int = 60,
    max_snapshot_files: int = 60,
    max_log_days: int = 7,
    max_archive_mb: int = 300,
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
    if auto_cleanup:
        removed = prune_logs_and_frames(
            log_dir,
            max_error_files=max_error_files,
            max_snapshot_files=max_snapshot_files,
            max_log_days=max_log_days,
            max_archive_mb=max_archive_mb,
            keep_log=log_file,
        )
    else:
        removed = 0
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if event_bus is not None:
        bus_handler = _EventBusLogHandler(event_bus)
        bus_handler.setFormatter(formatter)
        logger.addHandler(bus_handler)

    if removed:
        logger.info("已自动清理 %d 个过期日志或历史截屏", removed)

    return logger


class DebugFrameArchiver:
    """保存异常帧与命中帧，便于像 MAA 一样离线复盘调参，并按上限自动清理旧图。"""

    def __init__(
        self,
        log_dir: Path,
        save_error: bool = True,
        save_hit: bool = False,
        *,
        auto_cleanup: bool = True,
        max_error_files: int = 60,
        max_snapshot_files: int = 60,
        max_archive_mb: int = 300,
    ) -> None:
        self.log_dir = log_dir
        self.error_dir = log_dir / "on_error"
        self.hit_dir = log_dir / "on_hit"
        self.snapshot_dir = log_dir / "snapshots"
        self.save_error = save_error
        self.save_hit = save_hit
        self.auto_cleanup = auto_cleanup
        self.max_error_files = max_error_files
        self.max_snapshot_files = max_snapshot_files
        self.max_archive_mb = max_archive_mb
        self._next_error: dict[str, float] = {}
        self._lock = threading.RLock()
        self._resume_sample = {}
        self._recent_frames = deque(maxlen=12)
        self._writer = None

    def _save(self, directory: Path, tag: str, image: np.ndarray) -> Path | None:
        # F8 手动抓图与工作线程可能同时清理同一目录。磁盘写入失败不能打断松键。
        with self._lock:
            try:
                return self._write(directory, tag, image)
            except (OSError, cv2.error) as exc:
                logging.getLogger("petit_fish.archive").warning("存档失败 %s %s", tag, exc)
                return None

    def _write(self, directory: Path, tag: str, image: np.ndarray) -> Path | None:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:40]
        path = directory / f"{stamp}_{safe_tag}.png"
        # Windows 中文路径兼容：使用 imencode 写出
        ok, buf = cv2.imencode(".png", image)
        if ok:
            path.write_bytes(buf.tobytes())
            if self.auto_cleanup:
                prune_logs_and_frames(
                    self.log_dir,
                    max_error_files=self.max_error_files,
                    max_snapshot_files=self.max_snapshot_files,
                    max_log_days=0,
                    max_archive_mb=self.max_archive_mb,
                )
        return path if ok else None

    def archive_error(self, tag: str, image: np.ndarray) -> Path | None:
        if not self.save_error or image is None or image.size == 0:
            return None
        now = time.monotonic()
        with self._lock:
            if now < self._next_error.get(tag, 0):
                return None
            if len(self._next_error) >= 128:
                del self._next_error[min(self._next_error, key=self._next_error.get)]
            self._next_error[tag] = now + 120.
        return self._save(self.error_dir, tag, image)

    def sample_due(self, tag):
        group = tag.split("_", 1)[0]
        return (time.monotonic() >= self._resume_sample.get(group, 0.)
                and not (self._writer and self._writer.is_alive()))

    def offer_sample(self, image, tag, interval=20.):
        """仅由主动开启采集的实机上下文调用。最多一个在途编码，不排队积压原图。"""
        now = time.monotonic()
        group = tag.split("_", 1)[0]
        if not self.sample_due(tag):
            return False
        self._resume_sample[group] = now + interval
        thumb = cv2.resize(image, (48, 27), interpolation=cv2.INTER_AREA)
        if any(prior == group and cv2.absdiff(old, thumb).mean() < 4 for prior, old in self._recent_frames):
            return False
        self._recent_frames.append((group, thumb))
        self._writer = threading.Thread(target=self._save, args=(self.log_dir/"samples", tag, image.copy()),
                                        name="FrameSample", daemon=True)
        self._writer.start()
        return True

    def finish_samples(self):
        if self._writer:
            self._writer.join(timeout=2.)

    def archive_pier(self, tag: str, image: np.ndarray) -> Path | None:
        """保存检测器实际用到的尺寸和原始方向，回放时无须再缩放。"""
        if not self.save_error or image is None or image.size == 0:
            return None
        sample = cv2.resize(image, (480, 300), interpolation=cv2.INTER_AREA)
        return self._save(self.log_dir / "pier_triggers", tag, sample)

    def archive_hit(self, tag: str, image: np.ndarray) -> Path | None:
        if not self.save_hit or image is None or image.size == 0:
            return None
        return self._save(self.hit_dir, tag, image)

    def save_snapshot(self, tag: str, image: np.ndarray) -> Path | None:
        return self._save(self.snapshot_dir, tag, image)
