"""基于 Win32 RegisterHotKey 的全局热键监听（无需键盘钩子，无第三方依赖）。"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import threading
from typing import Callable

import win32con

from petit_fish.platform.input_ctrl import resolve_vk

logger = logging.getLogger("petit_fish.hotkeys")

_MOD_MAP = {
    "alt": win32con.MOD_ALT,
    "ctrl": win32con.MOD_CONTROL,
    "control": win32con.MOD_CONTROL,
    "shift": win32con.MOD_SHIFT,
    "win": win32con.MOD_WIN,
}
_MOD_NOREPEAT = 0x4000


def parse_hotkey(expr: str) -> tuple[int, int]:
    """解析类似 'F9' 或 'Ctrl+Shift+F10' 为 (modifiers, vk)。"""
    parts = [p.strip().lower() for p in expr.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"无效热键表达式: {expr}")
    mods = _MOD_NOREPEAT
    for p in parts[:-1]:
        if p not in _MOD_MAP:
            raise ValueError(f"不支持的修饰键: {p}")
        mods |= _MOD_MAP[p]
    vk = resolve_vk(parts[-1])
    return mods, vk


class GlobalHotkeyManager:
    """独立消息泵线程监听 Windows 全局热键。"""

    def __init__(self) -> None:
        self._bindings: dict[int, tuple[str, int, int, Callable[[], None]]] = {}
        self._next_id = 100
        self._stop_event = threading.Event()
        self._ready = threading.Event()
        self._registered: set[int] = set()
        self._thread: threading.Thread | None = None

    def register(self, key_expr: str, callback: Callable[[], None]) -> int:
        mods, vk = parse_hotkey(key_expr)
        hk_id = self._next_id
        self._next_id += 1
        self._bindings[hk_id] = (key_expr, mods, vk, callback)
        return hk_id

    def start(self) -> set[int]:
        if self._thread is not None and self._thread.is_alive():
            return self._registered.copy()
        self._stop_event.clear()
        self._ready.clear()
        self._registered.clear()
        self._thread = threading.Thread(target=self._loop, name="GlobalHotkeyThread", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=2.):
            self.stop()
            return set()
        return self._registered.copy()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _loop(self) -> None:
        user32 = ctypes.windll.user32
        msg = wintypes.MSG()
        try:
            for hk_id, (expr, mods, vk, _) in self._bindings.items():
                if user32.RegisterHotKey(None, hk_id, mods, vk):
                    self._registered.add(hk_id)
                    logger.info("全局热键已注册: %s", expr)
                else:
                    logger.warning("全局热键注册失败（可能被占用）: %s", expr)
            self._ready.set()
            while not self._stop_event.is_set():
                # PM_REMOVE = 0x0001
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0x0001):
                    if msg.message == win32con.WM_HOTKEY:
                        hk_id = int(msg.wParam)
                        item = self._bindings.get(hk_id)
                        if item is not None:
                            try:
                                item[3]()
                            except Exception as exc:
                                logger.exception("热键 %s 回调异常: %s", item[0], exc)
                self._stop_event.wait(0.03)
        finally:
            for hk_id in self._registered:
                user32.UnregisterHotKey(None, hk_id)
            self._ready.set()
