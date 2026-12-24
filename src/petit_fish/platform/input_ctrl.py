"""双模式底层键鼠输入控制器（SendInput 硬件扫描码 + PostMessage 后台消息）。

工程安全特性：
- Windows x64 完整对齐的 INPUT 结构体（40 字节）
- 内置 _pressed_buttons / _pressed_keys 跟踪与 atexit 防卡键强制释放
- 支持人类化随机时间抖动与平滑光标移动
- 前台模式严格检查游戏窗口焦点，绝不误操作桌面或其他软件
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import atexit
import ctypes
from ctypes import wintypes
import logging
import random
import threading
import time
from typing import Callable
from weakref import WeakSet

import win32api
import win32con
import win32gui

from petit_fish.core.config import InputConfig
from petit_fish.core.types import PixelRect
from petit_fish.platform.window import WindowManager

logger = logging.getLogger("petit_fish.input")

# ── Win32 SendInput 结构体（严格按 x64/x86 内存对齐） ──
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


VK_MAP: dict[str, int] = {
    "space": win32con.VK_SPACE,
    "enter": win32con.VK_RETURN,
    "return": win32con.VK_RETURN,
    "esc": win32con.VK_ESCAPE,
    "escape": win32con.VK_ESCAPE,
    "tab": win32con.VK_TAB,
    "shift": win32con.VK_LSHIFT,
    "ctrl": win32con.VK_LCONTROL,
    "alt": win32con.VK_LMENU,
    "up": win32con.VK_UP,
    "down": win32con.VK_DOWN,
    "left": win32con.VK_LEFT,
    "right": win32con.VK_RIGHT,
    **{f"f{i}": getattr(win32con, f"VK_F{i}") for i in range(1, 13)},
    **{chr(c): c for c in range(ord("a"), ord("z") + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
}


def resolve_vk(key: str) -> int:
    k = key.strip().lower()
    if k in VK_MAP:
        vk = VK_MAP[k]
        # 字母虚拟键码为大写 ASCII
        if len(k) == 1 and "a" <= k <= "z":
            return ord(k.upper())
        return vk
    if len(k) == 1:
        return ord(k.upper())
    raise ValueError(f"不支持的按键名: {key}")


# 退出时只释放仍存活的会话。逐个注册绑定方法会永久保留历史会话和图像。
_controllers: WeakSet[BaseInputController] = WeakSet()
_controllers_lock = threading.Lock()


@atexit.register
def _release_controllers() -> None:
    with _controllers_lock:
        active = list(_controllers)
    for controller in active:
        controller.release_all()


class BaseInputController(ABC):
    """输入控制器统一接口（含状态追踪与防卡键保护）。"""

    def __init__(self, config: InputConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._pressed_mouse: set[str] = set()
        self._pressed_keys: set[str] = set()
        self.inhibited: Callable[[], bool] = lambda: False
        self._release_serial = 0
        with _controllers_lock:
            _controllers.add(self)

    def _jitter_sec(self) -> float:
        if not self.config.humanize:
            return 0.0
        lo, hi = self.config.jitter_ms
        return random.uniform(min(lo, hi), max(lo, hi)) / 1000.0

    @abstractmethod
    def move_client(self, cx: int, cy: int) -> None:
        """移动光标至游戏窗口客户区坐标 (cx, cy)。"""

    @abstractmethod
    def move_relative(self, dx: int, dy: int) -> None:
        """相对移动鼠标（用于 3D 镜头视角旋转）。"""

    @abstractmethod
    def mouse_down(self, button: str = "left", cx: int | None = None, cy: int | None = None,
                   *, guard: Callable[[], bool] | None = None) -> bool:
        pass

    @abstractmethod
    def mouse_up(self, button: str = "left", cx: int | None = None, cy: int | None = None) -> None:
        pass

    @abstractmethod
    def key_down(self, key: str) -> None:
        pass

    @abstractmethod
    def key_up(self, key: str) -> None:
        pass

    def wheel_client(self, cx: int, cy: int, delta: int) -> None:
        raise NotImplementedError("此输入方式不支持滚轮")

    def is_button_down(self, button: str = "left") -> bool:
        with self._lock:
            return button in self._pressed_mouse

    def click(self, button: str = "left", cx: int | None = None, cy: int | None = None, hold_ms: int = 45,
              *, guard: Callable[[], bool] | None = None) -> bool:
        """仅在按下、松开均完成时返回 True。复核与按下共享释放锁。"""
        serial = self._release_serial

        def valid() -> bool:
            return serial == self._release_serial and (guard is None or guard())

        if self.inhibited() or not valid():
            return False
        if cx is not None and cy is not None:
            self.move_client(cx, cy)
        if not self.mouse_down(button, cx, cy, guard=valid):
            return False
        try:
            time.sleep(max(0.015, hold_ms / 1000.0 + self._jitter_sec()))
        finally:
            self.mouse_up(button, cx, cy)
        return serial == self._release_serial and not self.is_button_down(button)

    def press_key(self, key: str, hold_ms: int = 55) -> None:
        self.key_down(key)
        try:
            time.sleep(max(0.015, hold_ms / 1000.0 + self._jitter_sec()))
        finally:
            self.key_up(key)

    def press_action(self, action_spec: str, hold_ms: int = 55, cx: int | None = None, cy: int | None = None) -> None:
        """统一解析 left / right / key:<name> 或直接键名（如 space/b）。"""
        spec = action_spec.strip().lower()
        if spec in {"left", "right"}:
            self.click(spec, cx=cx, cy=cy, hold_ms=hold_ms)
        elif spec.startswith("key:"):
            self.press_key(spec[4:], hold_ms=hold_ms)
        else:
            self.press_key(spec, hold_ms=hold_ms)

    def action_down(self, action_spec: str, cx: int | None = None, cy: int | None = None) -> None:
        spec = action_spec.strip().lower()
        if spec in {"left", "right"}:
            self.mouse_down(spec, cx=cx, cy=cy)
        elif spec.startswith("key:"):
            self.key_down(spec[4:])
        else:
            self.key_down(spec)

    def action_up(self, action_spec: str, cx: int | None = None, cy: int | None = None) -> None:
        spec = action_spec.strip().lower()
        if spec in {"left", "right"}:
            self.mouse_up(spec, cx=cx, cy=cy)
        elif spec.startswith("key:"):
            self.key_up(spec[4:])
        else:
            self.key_up(spec)

    def release_all(self) -> None:
        """强制释放全部已按下的鼠标键与键盘键，杜绝脚本退出或报错时卡键。"""
        with self._lock:
            self._release_serial += 1
            for btn in list(self._pressed_mouse):
                try:
                    self.mouse_up(btn)
                except Exception:
                    pass
            for key in list(self._pressed_keys):
                try:
                    self.key_up(key)
                except Exception:
                    pass
            self._pressed_mouse.clear()
            self._pressed_keys.clear()


class SendInputController(BaseInputController):
    """基于 Win32 SendInput 的真实硬件级前台键鼠输入控制器。"""

    def __init__(
        self,
        config: InputConfig,
        window_manager: WindowManager,
        client_rect_getter: Callable[[], PixelRect | None],
        explicit_hwnd: int | None = None,
    ) -> None:
        super().__init__(config)
        self._wm = window_manager
        self._get_client_rect = client_rect_getter
        self._explicit_hwnd = explicit_hwnd
        self._user32 = ctypes.windll.user32
        self._focused_once = False

    def press_key(self, key: str, hold_ms: int = 120) -> None:
        # Unity 逐帧采样。仅延长单次键盘快捷键，移动按住时长和红线鼠标点按各自独立。
        super().press_key(key, max(120, hold_ms))

    def focus_ready(self) -> bool:
        return self._ensure_focus()

    def target_is_foreground(self) -> bool:
        """敏感弹窗必须在前台，无论常规操作是否允许后台执行。"""
        hwnd = self._explicit_hwnd
        if not hwnd:
            info = self._wm.find_game_window()
            hwnd = info.hwnd if info else None
        return bool(hwnd and self._wm.is_foreground(hwnd))

    def _ensure_focus(self) -> bool:
        if self.inhibited():
            return False
        if not self._wm.config.require_foreground:
            return True
        hwnd = self._explicit_hwnd
        if not hwnd:
            info = self._wm.find_game_window()
            hwnd = info.hwnd if info else None
        if not hwnd:
            return False
        if self._wm.is_foreground(hwnd):
            self._focused_once = True
            return True
        if self._wm.config.auto_activate and not self._focused_once:
            self._focused_once = self._wm.activate(hwnd)
            return self._focused_once
        return False

    def _send(self, *inputs: INPUT) -> None:
        arr = (INPUT * len(inputs))(*inputs)
        sent = self._user32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(INPUT))
        if sent != len(inputs):
            raise RuntimeError("发送键鼠输入失败，请核对游戏前台状态及管理员权限")

    def wheel_client(self, cx: int, cy: int, delta: int) -> None:
        if not self._ensure_focus():
            return
        rect = self._get_client_rect()
        if not rect or not (0 <= cx < rect.w and 0 <= cy < rect.h):
            return
        self.move_client(cx, cy)
        with self._lock:
            if self._ensure_focus():
                packet = INPUT(type=INPUT_MOUSE)
                packet.union.mi = MOUSEINPUT(mouseData=int(delta) & 0xffffffff, dwFlags=0x0800)
                self._send(packet)

    def _to_abs_coords(self, sx: int, sy: int) -> tuple[int, int]:
        vx = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
        vy = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)
        vw = max(1, win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN))
        vh = max(1, win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN))
        ax = int(round((sx - vx) * 65535 / max(1, vw - 1)))
        ay = int(round((sy - vy) * 65535 / max(1, vh - 1)))
        return max(0, min(65535, ax)), max(0, min(65535, ay))

    def move_client(self, cx: int, cy: int) -> None:
        if not self._ensure_focus():
            return
        rect = self._get_client_rect()
        if rect is None:
            return
        target_x = rect.x + cx
        target_y = rect.y + cy

        steps = self.config.aim_cursor_steps if self.config.humanize else 1
        if steps > 1:
            cur_x, cur_y = win32api.GetCursorPos()
            for i in range(1, steps + 1):
                if self.inhibited():
                    return
                t = i / steps
                ix = int(cur_x + (target_x - cur_x) * t)
                iy = int(cur_y + (target_y - cur_y) * t)
                ax, ay = self._to_abs_coords(ix, iy)
                inp = INPUT(type=INPUT_MOUSE)
                inp.union.mi = MOUSEINPUT(
                    dx=ax,
                    dy=ay,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=0,
                )
                self._send(inp)
                time.sleep(0.008)
        else:
            ax, ay = self._to_abs_coords(target_x, target_y)
            inp = INPUT(type=INPUT_MOUSE)
            inp.union.mi = MOUSEINPUT(
                dx=ax,
                dy=ay,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            )
            self._send(inp)

    def move_relative(self, dx: int, dy: int) -> None:
        if not self._ensure_focus():
            return
        # 一帧内分段，不让大幅转镜阻塞下一次鱼影采样。按累计值取整，避免丢失小轴位移。
        steps = max(1, min(5, (max(abs(dx), abs(dy)) + 51) // 52))
        for i in range(steps):
            if self.inhibited():
                return
            inp = INPUT(type=INPUT_MOUSE)
            inp.union.mi = MOUSEINPUT(
                dx=round(dx * (i + 1) / steps) - round(dx * i / steps),
                dy=round(dy * (i + 1) / steps) - round(dy * i / steps),
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE,
                time=0,
                dwExtraInfo=0,
            )
            self._send(inp)
            if i + 1 < steps:
                time.sleep(0.003)

    def mouse_down(self, button: str = "left", cx: int | None = None, cy: int | None = None,
                   *, guard: Callable[[], bool] | None = None) -> bool:
        serial = self._release_serial
        if not self._ensure_focus():
            return False
        if cx is not None and cy is not None:
            rect = self._get_client_rect()
            if not rect or not (0 <= cx < rect.w and 0 <= cy < rect.h):
                return False
            self.move_client(cx, cy)
            if not self._ensure_focus() or rect != self._get_client_rect():
                return False
        flag = MOUSEEVENTF_LEFTDOWN if button == "left" else MOUSEEVENTF_RIGHTDOWN
        inp = INPUT(type=INPUT_MOUSE)
        inp.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0)
        with self._lock:
            if serial != self._release_serial or not self._ensure_focus() or (guard and not guard()):
                return False
            self._send(inp)
            self._pressed_mouse.add(button)
            return True

    def mouse_up(self, button: str = "left", cx: int | None = None, cy: int | None = None) -> None:
        flag = MOUSEEVENTF_LEFTUP if button == "left" else MOUSEEVENTF_RIGHTUP
        inp = INPUT(type=INPUT_MOUSE)
        inp.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0)
        with self._lock:
            if button not in self._pressed_mouse:
                return
            self._send(inp)
            self._pressed_mouse.discard(button)

    def key_down(self, key: str) -> None:
        serial = self._release_serial
        if not self._ensure_focus():
            return
        vk = resolve_vk(key)
        scan = self._user32.MapVirtualKeyW(vk, 0)
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.union.ki = KEYBDINPUT(wVk=0, wScan=scan, dwFlags=KEYEVENTF_SCANCODE, time=0, dwExtraInfo=0)
        with self._lock:
            if serial != self._release_serial or not self._ensure_focus():
                return
            self._send(inp)
            self._pressed_keys.add(key)

    def key_up(self, key: str) -> None:
        vk = resolve_vk(key)
        scan = self._user32.MapVirtualKeyW(vk, 0)
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.union.ki = KEYBDINPUT(
            wVk=0,
            wScan=scan,
            dwFlags=KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP,
            time=0,
            dwExtraInfo=0,
        )
        with self._lock:
            if key not in self._pressed_keys:
                return
            self._send(inp)
            self._pressed_keys.discard(key)


class PostMessageController(BaseInputController):
    """基于 Win32 PostMessage 的轻量后台输入控制器（不抢占鼠标，部分 Unity 窗口支持）。"""

    def __init__(
        self,
        config: InputConfig,
        window_manager: WindowManager,
        explicit_hwnd: int | None = None,
    ) -> None:
        super().__init__(config)
        self._wm = window_manager
        self._explicit_hwnd = explicit_hwnd
        self._last_pos = (640, 360)

    def _hwnd(self) -> int | None:
        if self._explicit_hwnd:
            return self._explicit_hwnd if win32gui.IsWindow(self._explicit_hwnd) else None
        info = self._wm.find_game_window()
        return info.hwnd if info else None

    def target_is_foreground(self) -> bool:
        hwnd = self._hwnd()
        return bool(hwnd and self._wm.is_foreground(hwnd))

    @staticmethod
    def _lparam(x: int, y: int) -> int:
        return ((y & 0xFFFF) << 16) | (x & 0xFFFF)

    def move_client(self, cx: int, cy: int) -> None:
        hwnd = self._hwnd()
        if not hwnd:
            return
        with self._lock:
            if self.inhibited():
                return
            self._last_pos = (cx, cy)
            flags = (win32con.MK_LBUTTON if "left" in self._pressed_mouse else 0)
            if "right" in self._pressed_mouse:
                flags |= win32con.MK_RBUTTON
            win32api.PostMessage(hwnd, win32con.WM_MOUSEMOVE, flags, self._lparam(cx, cy))

    def move_relative(self, dx: int, dy: int) -> None:
        nx = max(0, self._last_pos[0] + dx)
        ny = max(0, self._last_pos[1] + dy)
        self.move_client(nx, ny)

    def mouse_down(self, button: str = "left", cx: int | None = None, cy: int | None = None,
                   *, guard: Callable[[], bool] | None = None) -> bool:
        serial = self._release_serial
        hwnd = self._hwnd()
        if not hwnd:
            return False
        msg = win32con.WM_LBUTTONDOWN if button == "left" else win32con.WM_RBUTTONDOWN
        wparam = win32con.MK_LBUTTON if button == "left" else win32con.MK_RBUTTON
        with self._lock:
            if self.inhibited() or serial != self._release_serial or (guard and not guard()):
                return False
            if cx is not None and cy is not None:
                self._last_pos = (cx, cy)
            px, py = self._last_pos
            win32api.PostMessage(hwnd, msg, wparam, self._lparam(px, py))
            self._pressed_mouse.add(button)
            return True

    def mouse_up(self, button: str = "left", cx: int | None = None, cy: int | None = None) -> None:
        hwnd = self._hwnd()
        if not hwnd:
            return
        px, py = (cx, cy) if (cx is not None and cy is not None) else self._last_pos
        msg = win32con.WM_LBUTTONUP if button == "left" else win32con.WM_RBUTTONUP
        with self._lock:
            if button not in self._pressed_mouse:
                return
            win32api.PostMessage(hwnd, msg, 0, self._lparam(px, py))
            self._pressed_mouse.discard(button)

    def key_down(self, key: str) -> None:
        serial = self._release_serial
        hwnd = self._hwnd()
        if not hwnd:
            return
        vk = resolve_vk(key)
        scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)
        lparam = 1 | (scan << 16)
        with self._lock:
            if self.inhibited() or serial != self._release_serial:
                return
            win32api.PostMessage(hwnd, win32con.WM_KEYDOWN, vk, lparam)
            self._pressed_keys.add(key)

    def key_up(self, key: str) -> None:
        hwnd = self._hwnd()
        if not hwnd:
            return
        vk = resolve_vk(key)
        scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)
        lparam = 1 | (scan << 16) | (1 << 30) | (1 << 31)
        with self._lock:
            if key not in self._pressed_keys:
                return
            win32api.PostMessage(hwnd, win32con.WM_KEYUP, vk, lparam)
            self._pressed_keys.discard(key)


class MockInputController(BaseInputController):
    """用于仿真器与单元测试的内存记录型输入控制器，可绑定回调驱动模拟游戏环境。"""

    def __init__(
        self,
        config: InputConfig | None = None,
        on_event: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        super().__init__(config or InputConfig(backend="mock", humanize=False))
        self.events: list[tuple[float, str, dict[str, object]]] = []
        self._on_event = on_event

    def wheel_client(self, cx: int, cy: int, delta: int) -> None:
        self._emit("wheel_client", cx=cx, cy=cy, delta=delta)

    def _emit(self, name: str, **kwargs: object) -> None:
        self.events.append((time.perf_counter(), name, kwargs))
        if self._on_event is not None:
            self._on_event(name, kwargs)

    def move_client(self, cx: int, cy: int) -> None:
        self._emit("move_client", x=cx, y=cy)

    def move_relative(self, dx: int, dy: int) -> None:
        self._emit("move_relative", dx=dx, dy=dy)

    def mouse_down(self, button: str = "left", cx: int | None = None, cy: int | None = None,
                   *, guard: Callable[[], bool] | None = None) -> bool:
        with self._lock:
            if self.inhibited() or (guard and not guard()):
                return False
            self._pressed_mouse.add(button)
        self._emit("mouse_down", button=button, x=cx, y=cy)
        return True

    def mouse_up(self, button: str = "left", cx: int | None = None, cy: int | None = None) -> None:
        with self._lock:
            self._pressed_mouse.discard(button)
        self._emit("mouse_up", button=button, x=cx, y=cy)

    def key_down(self, key: str) -> None:
        with self._lock:
            self._pressed_keys.add(key)
        self._emit("key_down", key=key)

    def key_up(self, key: str) -> None:
        with self._lock:
            self._pressed_keys.discard(key)
        self._emit("key_up", key=key)


def create_input_controller(
    config: InputConfig,
    window_manager: WindowManager,
    client_rect_getter: Callable[[], PixelRect | None],
    explicit_hwnd: int | None = None,
) -> BaseInputController:
    backend = config.backend.lower()
    if backend == "post_message":
        return PostMessageController(config, window_manager, explicit_hwnd=explicit_hwnd)
    if backend == "mock":
        return MockInputController(config)
    return SendInputController(config, window_manager, client_rect_getter, explicit_hwnd=explicit_hwnd)
