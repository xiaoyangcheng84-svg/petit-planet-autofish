"""游戏窗口发现、进程匹配、客户区矩形计算与前台激活。"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path

import win32api
import win32security
import win32con
import win32gui
import win32process

from petit_fish.core.config import WindowConfig
from petit_fish.core.types import PixelRect

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    pid: int
    process_name: str
    client_rect: PixelRect
    window_rect: PixelRect
    score: int = 0
    elevated: bool = False


def is_current_process_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def is_process_elevated(pid: int) -> bool:
    """读取进程令牌的提升状态。无查询权限时按高权限窗口处理。"""
    try:
        process = win32api.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        try:
            token = win32security.OpenProcessToken(process, win32con.TOKEN_QUERY)
            try:
                return bool(win32security.GetTokenInformation(token, win32security.TokenElevation))
            finally:
                token.Close()
        finally:
            process.Close()
    except (OSError, win32api.error):
        return True


def _query_process_name(pid: int) -> str:
    """仅用 Win32 API 获取进程可执行文件名（无需 psutil）。"""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf_size = ctypes.c_ulong(1024)
        buf = ctypes.create_unicode_buffer(1024)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_size)):
            return Path(buf.value).name
        return ""
    except Exception:
        return ""
    finally:
        kernel32.CloseHandle(handle)


def get_window_rects(hwnd: int) -> tuple[PixelRect, PixelRect]:
    """返回 (client_screen_rect, window_screen_rect)。"""
    wl, wt, wr, wb = win32gui.GetWindowRect(hwnd)
    window_rect = PixelRect(wl, wt, max(0, wr - wl), max(0, wb - wt))

    cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
    sx, sy = win32gui.ClientToScreen(hwnd, (cl, ct))
    client_rect = PixelRect(sx, sy, max(0, cr - cl), max(0, cb - ct))
    return client_rect, window_rect


class WindowManager:
    """游戏窗口定位与生命周期辅助。"""

    def __init__(self, config: WindowConfig) -> None:
        self.config = config
        self._cached_hwnd: int | None = None

    def _score_window(self, title: str, process_name: str, class_name: str) -> int:
        title_kws = [k.lower() for k in self.config.title_keywords if k]
        proc_kws = [p.lower() for p in self.config.process_names if p]
        class_kws = [c.lower() for c in self.config.class_names if c]
        excl_procs = {p.lower() for p in self.config.exclude_processes if p}

        title_l = title.strip().lower()
        proc_l = process_name.strip().lower()
        class_l = class_name.strip().lower()

        if proc_l and proc_l in excl_procs:
            return 0

        score = 0
        if proc_l and any(p == proc_l for p in proc_kws):
            score += 75
        elif proc_l and any(p in proc_l for p in proc_kws):
            score += 45

        if title_l and any(k == title_l for k in title_kws):
            score += 65
        elif title_l and any(k in title_l for k in title_kws):
            score += 30

        if class_l and any(c == class_l for c in class_kws):
            score += 35

        return score

    def enumerate_candidates(self) -> list[WindowInfo]:
        results: list[WindowInfo] = []

        def _enum_cb(hwnd: int, _: object) -> bool:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            class_name = win32gui.GetClassName(hwnd) or ""
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = _query_process_name(pid)

            score = self._score_window(title, proc_name, class_name)
            if score < 60:
                return True

            try:
                client_rect, window_rect = get_window_rects(hwnd)
            except Exception:
                return True

            if client_rect.w < 320 or client_rect.h < 200:
                return True

            results.append(
                WindowInfo(
                    hwnd=hwnd,
                    title=title,
                    class_name=class_name,
                    pid=pid,
                    process_name=proc_name,
                    client_rect=client_rect,
                    window_rect=window_rect,
                    score=score,
                    elevated=is_process_elevated(pid),
                )
            )
            return True

        win32gui.EnumWindows(_enum_cb, None)
        results.sort(key=lambda w: (w.score, w.client_rect.area), reverse=True)
        return results

    def find_game_window(self, force_refresh: bool = False) -> WindowInfo | None:
        if not force_refresh and self._cached_hwnd and win32gui.IsWindow(self._cached_hwnd):
            if win32gui.IsWindowVisible(self._cached_hwnd) and not win32gui.IsIconic(self._cached_hwnd):
                try:
                    client_rect, window_rect = get_window_rects(self._cached_hwnd)
                    if client_rect.w >= 320 and client_rect.h >= 200:
                        title = win32gui.GetWindowText(self._cached_hwnd) or ""
                        class_name = win32gui.GetClassName(self._cached_hwnd) or ""
                        _, pid = win32process.GetWindowThreadProcessId(self._cached_hwnd)
                        return WindowInfo(
                            hwnd=self._cached_hwnd,
                            title=title,
                            class_name=class_name,
                            pid=pid,
                            process_name=_query_process_name(pid),
                            client_rect=client_rect,
                            window_rect=window_rect,
                            score=100,
                            elevated=is_process_elevated(pid),
                        )
                except Exception:
                    pass

        candidates = self.enumerate_candidates()
        if not candidates:
            self._cached_hwnd = None
            return None
        self._cached_hwnd = candidates[0].hwnd
        return candidates[0]

    @staticmethod
    def is_foreground(hwnd: int) -> bool:
        try:
            return win32gui.GetForegroundWindow() == hwnd
        except Exception:
            return False

    @staticmethod
    def activate(hwnd: int) -> bool:
        try:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            fg = win32gui.GetForegroundWindow()
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            fg_tid = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(ctypes.windll.user32.AttachThreadInput(fg_tid, cur_tid, True))
            try:
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    ctypes.windll.user32.AttachThreadInput(fg_tid, cur_tid, False)
        except Exception:
            try:
                win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
            except Exception:
                return False
        # 前台切换是异步的。只等待目标窗口，不反复抢焦点。
        for _ in range(20):
            if WindowManager.is_foreground(hwnd):
                return True
            time.sleep(.025)
        return WindowManager.is_foreground(hwnd)

    @staticmethod
    def list_visible_windows() -> list[tuple[int, str, str]]:
        """供 GUI 窗口选择器列出全部可见窗口。"""
        items: list[tuple[int, str, str]] = []

        def _cb(hwnd: int, _: object) -> bool:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return True
            try:
                client_rect, _ = get_window_rects(hwnd)
                if client_rect.w < 200 or client_rect.h < 150:
                    return True
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                items.append((hwnd, title, _query_process_name(pid)))
            except Exception:
                pass
            return True

        win32gui.EnumWindows(_cb, None)
        return items
