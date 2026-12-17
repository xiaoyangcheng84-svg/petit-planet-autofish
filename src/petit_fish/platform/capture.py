"""多后端高帧率图像采集层（参考 BGI 截屏适配器架构）。

支持：
- PrintWindow (PW_RENDERFULLCONTENT)：支持 D3D 合成窗口且可一定程度抗遮挡
- BitBlt (ScreenDC)：延迟最低（<3ms），适用于窗口前置/无边框全屏
- AutoCapture：前台优先 BitBlt，后台仅使用 PrintWindow
- DXGI (可选 dxcam) / MSS (可选 mss)
- ReplayCapture：离线图片/目录/视频/内存帧源（仿真演练与离线回归测试）
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ctypes
import logging
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np
import win32con
import win32gui
import win32ui

from petit_fish.core.config import CaptureConfig
from petit_fish.core.types import Frame, PixelRect
from petit_fish.platform.window import WindowManager, get_window_rects

logger = logging.getLogger("petit_fish.capture")

_PW_RENDERFULLCONTENT = 0x00000002


def _is_frame_valid(img: np.ndarray | None) -> bool:
    """判定截图是否有效（非空且非纯黑画面）。"""
    if img is None or img.size == 0 or img.ndim != 3:
        return False
    # 采样检测，避免全图遍历耗时
    sample = img[::16, ::16]
    return bool(sample.max() > 4)


class BaseCapture(ABC):
    """统一画面采集抽象基类。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self._frame_id = 0

    def _next_frame_id(self) -> int:
        self._frame_id += 1
        return self._frame_id

    @abstractmethod
    def grab(self) -> Frame | None:
        """捕获一帧 BGR 图像。失败或无窗口时返回 None。"""

    def get_client_rect(self) -> PixelRect | None:
        return None

    def close(self) -> None:
        pass


class Win32WindowCapture(BaseCapture):
    """基于 Win32 GDI PrintWindow / BitBlt 的零泄漏客户区截图器。"""

    def __init__(
        self,
        window_manager: WindowManager,
        mode: str = "auto",
        explicit_hwnd: int | None = None,
    ) -> None:
        super().__init__(name=f"win32:{mode}")
        self._wm = window_manager
        self._mode = mode
        self._explicit_hwnd = explicit_hwnd
        self._resolved_mode: str | None = None if mode == "auto" else mode
        self._last_client_rect: PixelRect | None = None

    def set_hwnd(self, hwnd: int | None) -> None:
        self._explicit_hwnd = hwnd

    def _resolve_hwnd(self) -> int | None:
        if self._explicit_hwnd and win32gui.IsWindow(self._explicit_hwnd):
            return self._explicit_hwnd
        info = self._wm.find_game_window()
        return info.hwnd if info else None

    def get_client_rect(self) -> PixelRect | None:
        hwnd = self._resolve_hwnd()
        if not hwnd:
            return None
        try:
            client_rect, _ = get_window_rects(hwnd)
            self._last_client_rect = client_rect
            return client_rect
        except Exception:
            return self._last_client_rect

    def _grab_print_window(self, hwnd: int) -> np.ndarray | None:
        client_rect, window_rect = get_window_rects(hwnd)
        if client_rect.w <= 0 or client_rect.h <= 0 or window_rect.w <= 0 or window_rect.h <= 0:
            return None

        hwnd_dc = None
        mfc_dc = None
        save_dc = None
        bitmap = None
        try:
            hwnd_dc = win32gui.GetWindowDC(hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, window_rect.w, window_rect.h)
            save_dc.SelectObject(bitmap)

            ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), _PW_RENDERFULLCONTENT)
            if not ok:
                return None

            raw = bitmap.GetBitmapBits(True)
            img = np.frombuffer(raw, dtype=np.uint8).reshape((window_rect.h, window_rect.w, 4))
            bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

            # 精确裁剪掉标题栏与边框，仅保留客户区
            off_x = max(0, client_rect.x - window_rect.x)
            off_y = max(0, client_rect.y - window_rect.y)
            x2 = min(window_rect.w, off_x + client_rect.w)
            y2 = min(window_rect.h, off_y + client_rect.h)
            if x2 <= off_x or y2 <= off_y:
                return None
            self._last_client_rect = client_rect
            return np.ascontiguousarray(bgr[off_y:y2, off_x:x2])
        except Exception as exc:
            logger.debug("PrintWindow 截图失败: %s", exc)
            return None
        finally:
            if bitmap is not None:
                try:
                    win32gui.DeleteObject(bitmap.GetHandle())
                except Exception:
                    pass
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if hwnd_dc is not None:
                try:
                    win32gui.ReleaseDC(hwnd, hwnd_dc)
                except Exception:
                    pass

    def _grab_bitblt(self, hwnd: int) -> np.ndarray | None:
        client_rect, _ = get_window_rects(hwnd)
        if client_rect.w <= 0 or client_rect.h <= 0:
            return None

        desktop_dc = None
        mfc_dc = None
        save_dc = None
        bitmap = None
        try:
            desktop_dc = win32gui.GetWindowDC(0)
            mfc_dc = win32ui.CreateDCFromHandle(desktop_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, client_rect.w, client_rect.h)
            save_dc.SelectObject(bitmap)
            save_dc.BitBlt(
                (0, 0),
                (client_rect.w, client_rect.h),
                mfc_dc,
                (client_rect.x, client_rect.y),
                win32con.SRCCOPY,
            )
            raw = bitmap.GetBitmapBits(True)
            img = np.frombuffer(raw, dtype=np.uint8).reshape((client_rect.h, client_rect.w, 4))
            self._last_client_rect = client_rect
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        except Exception as exc:
            logger.debug("BitBlt 截图失败: %s", exc)
            return None
        finally:
            if bitmap is not None:
                try:
                    win32gui.DeleteObject(bitmap.GetHandle())
                except Exception:
                    pass
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if desktop_dc is not None:
                try:
                    win32gui.ReleaseDC(0, desktop_dc)
                except Exception:
                    pass

    def grab(self) -> Frame | None:
        hwnd = self._resolve_hwnd()
        if not hwnd or win32gui.IsIconic(hwnd):
            return None

        img: np.ndarray | None = None
        if self._mode == "auto" and self._wm.is_foreground(hwnd):
            # 前台优先低延时屏幕拷贝，切换窗口后不再抓取桌面。
            img = self._grab_bitblt(hwnd)
            if not self._wm.is_foreground(hwnd):
                return None
            if _is_frame_valid(img):
                self._resolved_mode = "bitblt"
            else:
                img = self._grab_print_window(hwnd)
                self._resolved_mode = "print_window"
        elif self._resolved_mode == "print_window" or self._mode == "auto":
            img = self._grab_print_window(hwnd)
            self._resolved_mode = "print_window"
        elif self._resolved_mode == "bitblt" and self._wm.is_foreground(hwnd):
            img = self._grab_bitblt(hwnd)
        else:
            return None

        if not _is_frame_valid(img):
            return None

        return Frame(
            image=img,
            timestamp=time.perf_counter(),
            frame_id=self._next_frame_id(),
            source=self._resolved_mode or self._mode,
        )


class OptionalDXGICapture(BaseCapture):
    """可选 DXGI (dxcam) 极速采集后端；未安装 dxcam 时由工厂自动回退 Win32。"""

    def __init__(self, window_manager: WindowManager, explicit_hwnd: int | None = None) -> None:
        super().__init__(name="dxgi")
        import dxcam  # type: ignore[import-not-found]

        self._wm = window_manager
        self._explicit_hwnd = explicit_hwnd
        self._cam = dxcam.create(output_color="BGR")

    def _resolve_rect(self) -> PixelRect | None:
        hwnd = self._explicit_hwnd
        if not hwnd:
            info = self._wm.find_game_window()
            hwnd = info.hwnd if info else None
        if not hwnd or win32gui.IsIconic(hwnd):
            return None
        client_rect, _ = get_window_rects(hwnd)
        return client_rect if client_rect.w > 0 and client_rect.h > 0 else None

    def get_client_rect(self) -> PixelRect | None:
        return self._resolve_rect()

    def grab(self) -> Frame | None:
        rect = self._resolve_rect()
        if rect is None:
            return None
        region = (rect.x, rect.y, rect.x2, rect.y2)
        img = self._cam.grab(region=region)
        if img is None:
            return None
        return Frame(image=np.ascontiguousarray(img), frame_id=self._next_frame_id(), source="dxgi")

    def close(self) -> None:
        try:
            del self._cam
        except Exception:
            pass


class ReplayCapture(BaseCapture):
    """离线图片/目录/视频/回调函数帧源，用于离线调试、Demo 仿真与单元测试。"""

    def __init__(
        self,
        source: Path | str | Callable[[], np.ndarray | None],
        loop: bool = True,
    ) -> None:
        super().__init__(name="replay")
        self._callback: Callable[[], np.ndarray | None] | None = None
        self._video: cv2.VideoCapture | None = None
        self._images: list[np.ndarray] = []
        self._idx = 0
        self._loop = loop
        self._last_shape: tuple[int, int] = (1280, 720)

        if callable(source):
            self._callback = source
            self.name = "simulator"
            return

        path = Path(source)
        if path.is_dir():
            files = sorted(
                p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
            )
            for f in files:
                data = np.fromfile(str(f), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is not None:
                    self._images.append(img)
        elif path.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}:
            self._video = cv2.VideoCapture(str(path))
        elif path.exists():
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                self._images.append(img)

    def get_client_rect(self) -> PixelRect | None:
        return PixelRect(0, 0, self._last_shape[0], self._last_shape[1])

    def grab(self) -> Frame | None:
        img: np.ndarray | None = None
        if self._callback is not None:
            img = self._callback()
        elif self._video is not None:
            ok, frame = self._video.read()
            if not ok and self._loop:
                self._video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._video.read()
            img = frame if ok else None
        elif self._images:
            if self._idx >= len(self._images):
                if not self._loop:
                    return None
                self._idx = 0
            img = self._images[self._idx].copy()
            self._idx += 1

        if img is None:
            return None
        self._last_shape = (int(img.shape[1]), int(img.shape[0]))
        return Frame(
            image=img,
            timestamp=time.perf_counter(),
            frame_id=self._next_frame_id(),
            source=self.name,
        )

    def close(self) -> None:
        if self._video is not None:
            self._video.release()
            self._video = None


def create_capture(
    config: CaptureConfig,
    window_manager: WindowManager,
    explicit_hwnd: int | None = None,
) -> BaseCapture:
    """根据配置构建合适的截屏后端。"""
    backend = config.backend.lower()
    if backend == "dxgi":
        try:
            return OptionalDXGICapture(window_manager, explicit_hwnd=explicit_hwnd)
        except Exception as exc:
            logger.warning("DXGI 后端不可用 (%s)，自动回退至 Win32 AutoCapture", exc)
            return Win32WindowCapture(window_manager, mode="auto", explicit_hwnd=explicit_hwnd)
    if backend in {"auto", "print_window", "bitblt"}:
        return Win32WindowCapture(window_manager, mode=backend, explicit_hwnd=explicit_hwnd)
    return Win32WindowCapture(window_manager, mode="auto", explicit_hwnd=explicit_hwnd)
