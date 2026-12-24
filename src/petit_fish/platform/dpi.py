"""Windows 高 DPI 感知初始化，保证截屏与输入坐标系 100% 物理像素对齐。"""

from __future__ import annotations

import ctypes
import sys

_DPI_INITIALIZED = False


def enable_dpi_awareness() -> bool:
    """启用 Per-Monitor V2 DPI 感知（仅在 Windows 下生效，幂等调用）。"""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED:
        return True
    if sys.platform != "win32":
        return False

    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (HANDLE)-4
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            _DPI_INITIALIZED = True
            return True
    except Exception:
        pass

    try:
        shcore = ctypes.windll.shcore
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        if shcore.SetProcessDpiAwareness(2) == 0:
            _DPI_INITIALIZED = True
            return True
    except Exception:
        pass

    try:
        ctypes.windll.user32.SetProcessDPIAware()
        _DPI_INITIALIZED = True
        return True
    except Exception:
        return False
