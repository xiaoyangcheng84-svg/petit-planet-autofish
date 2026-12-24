"""烹饪会话（直做模式）。玩家在游戏中打开想做的菜，助手直接调份数、开做、Esc 跳动画并连点结算。"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.types import Frame
from .vision import REF_HEIGHT, detect_cook_state, extra_signals, load_ui_templates, reward_kind

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.cooking")


@dataclass(frozen=True)
class CookConfig:
    target_batches: int = 1
    batch_size: str = "MAX"
    auto_skip_cutscene: bool = True

    def __post_init__(self):
        if self.target_batches < 0 or self.batch_size not in ("MAX", "1", "2", "3", "4", "5"):
            raise ValueError("轮数须为非负整数，份数请选择 MAX 或 1 到 5。")

    @property
    def dish_name(self) -> str:
        return "当前打开的菜"


def _thumbnail(frame):
    return cv2.resize(frame.image, (96, 54), interpolation=cv2.INTER_LINEAR)


def _same(a, b, threshold=4.):
    return a is not None and cv2.absdiff(a, b).mean() <= threshold


def _same_page(a, b):
    # 两页的背景可能完全相同，只改了结算标题或底部提示。
    delta = cv2.absdiff(a, b)
    return delta.mean() <= 3. and np.mean(delta > 18) < .002


class CookTask:
    def __init__(self, ctx: FishingContext, config: CookConfig):
        self.ctx = ctx
        self.cfg = config
        self.ui = load_ui_templates(ctx.project_root / "assets" / "cooking")
        self.completed_batches = self.high_grade_batches = 0
        self.last_state = ""
        self._last_event = None
        self._serial = 0
        self._menu_attempts = self._skip = 0
        self._last_skip = self._next_ocr = 0.
        self._cycle = self._quantity_set = self._dumped = False
        self._claimed = {}
        self._retry_at = {}
        self._saw_cooking = self._saw_items = False
        self._level_frames = 0
        self._since = self._still_since = time.monotonic()
        self._previous = None
        self._last_preview = 0.

    def _report(self, state):
        self.last_state = state
        key = state, self.completed_batches, self.high_grade_batches
        if key == self._last_event:
            return
        self._last_event = key
        self.ctx.event_bus.publish("cook_progress", state=state, completed_batches=self.completed_batches,
                                   high_grade_batches=self.high_grade_batches, dish=self.cfg.dish_name)

    def _ready(self):
        if self.ctx.is_stopped() or self.ctx.engine.is_paused or self._serial != self.ctx.engine._pause_serial:
            return False
        if self.ctx.focus_guard is not None and not self.ctx.focus_guard():
            log.warning("做菜时游戏不在前台，已暂停。切回游戏后按 F9 继续。")
            self.ctx.engine.pause()
            return False
        return True

    def _click(self, x, y):
        if not self._ready():
            return False
        return self.ctx.input.click(cx=int(x), cy=int(y), guard=self._ready) is True

    def _confirm(self, frame, delay=.14):
        if not self.ctx.wait_interruptible(delay) or not self._ready():
            return None
        fresh = self.ctx.grab_frame()
        if fresh is None or fresh.image.shape != frame.image.shape or not self._ready():
            return None
        return fresh

    def _ocr(self, frame):
        image = frame.image
        if frame.width > 1280:
            image = cv2.resize(image, (1280, round(frame.height * 1280 / frame.width)), interpolation=cv2.INTER_AREA)
        result = self.ctx.ocr.recognize(Frame(image), [])
        return result.detail.get("matched_texts", [])

    def _diagnose(self, frame):
        self._dumped = True
        folder = self.ctx.archiver.log_dir / "cook_debug"
        try:
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / f"cook_{time.time_ns()}.png"
            ok, encoded = cv2.imencode(".png", frame.image)
            if not ok:
                raise OSError("PNG 编码失败")
            path.write_bytes(encoded.tobytes())
            for old in sorted(folder.glob("cook_[0-9]*.png"))[:-12]:
                old.unlink()
            log.warning("烹饪画面静止，已保存 %s。重新检查继续提示。", path)
        except (OSError, cv2.error) as exc:
            log.warning("烹饪诊断截图未保存，%s", exc)

    def _identify(self, frame, page, force=False):
        if page.state == "REWARD":
            return reward_kind(self._ocr(frame), banner=True)
        if page.state != "COOK_ANIM":
            return None
        visible, matched = extra_signals(frame.image, self.ui.get("high_grade"))
        if not (visible or matched or force):
            return None
        return reward_kind(self._ocr(frame), matched=matched)

    def _reward(self, frame, page, force=False):
        # 每种结算页首次出现立即点，同页按约 0.18s 间隔连点，切页无需等待。
        if page.verified or page.state == "COOK_LEVEL":
            key = {"PERFECT": "extra", "REWARD": "normal", "COOK_LEVEL": "level"}[page.state]
            if time.monotonic() < self._retry_at.get(key, 0.):
                return
            fresh = self._confirm(frame, 0)
            if fresh is None:
                return
            current = detect_cook_state(fresh.image, self.ui)
            if current.state == page.state and (current.verified or key == "level"):
                self._claim(fresh, key)
            return
        if time.monotonic() < self._next_ocr and not force:
            return
        if page.state == "REWARD" and "normal" in self._claimed:
            return
        thumb = _thumbnail(frame)
        if any(_same_page(t, thumb) for t in self._claimed.values()):
            return
        kind = self._identify(frame, page, force)
        self._next_ocr = time.monotonic() + .85
        if not kind:
            return
        key = "normal" if kind == "REWARD" else "extra"
        if key in self._claimed:
            return
        fresh = self._confirm(frame)
        if fresh is None:
            return
        page2 = detect_cook_state(fresh.image, self.ui)
        same_banner = (kind == "REWARD" and page.state == page2.state == "REWARD"
                       and np.array_equal(frame.image, fresh.image))
        if not same_banner and self._identify(fresh, page2, force) != kind:
            return
        latest = self._confirm(fresh, 0)
        if latest is None or not _same(_thumbnail(fresh), _thumbnail(latest), threshold=6.):
            return
        if detect_cook_state(latest.image, self.ui).state != page2.state:
            return
        self._claim(latest, key)

    def _claim(self, latest, key):
        started = time.monotonic()
        if not self._click(.76 * latest.width, .78 * latest.height):
            return
        self._retry_at[key] = started + .18
        if key == "level":
            self._level_frames = 2
            return
        if key in self._claimed:
            return
        if not self._claimed:
            self.completed_batches += 1
        self._claimed[key] = _thumbnail(latest)
        if key == "extra":
            self.high_grade_batches += 1
        label = "领取物品" if key == "normal" else "高级菜 / 额外结算"
        self._report(label)
        log.info("做菜第 %d 轮 · %s，单击继续，累计高级菜 / 额外结算 %d 轮。",
                 self.completed_batches, label, self.high_grade_batches)
        self._next_ocr = 0.
        self._still_since = time.monotonic()

    def _skip_cutscene(self, frame, page):
        if not self.cfg.auto_skip_cutscene or self._skip >= 3 or time.monotonic() - self._last_skip < .60:
            return
        if page.skip_score < .80 or self._skip >= 2:
            fresh = self._confirm(frame, .012)
            if fresh is None:
                return
            page = detect_cook_state(fresh.image, self.ui)
            if page.state != "CUTSCENE_SKIP":
                return
        if not self._ready():
            return
        if self._skip < 2:
            self.ctx.input.press_key("esc", hold_ms=135)
        else:
            x, y, w, h = page.skip_rect
            self._click(x + 1.75*w, y + h//2)
        self._skip += 1
        self._last_skip = time.monotonic()
        log.info("烹饪动画 · %s", "Esc 跳过" if self._skip <= 2 else "点击跳过")

    def _drag(self, start, end, y):
        if not self._ready():
            return False
        ctrl = self.ctx.input
        if not ctrl.mouse_down(cx=start, cy=y, guard=self._ready):
            return False
        try:
            for x in np.linspace(start, end, 9)[1:]:
                if not ctrl.is_button_down() or not self.ctx.wait_interruptible(.014) or not self._ready():
                    return False
                if not ctrl.is_button_down():
                    return False
                ctrl.move_client(round(x), y)
            return ctrl.is_button_down() and self._ready()
        finally:
            ctrl.mouse_up()

    def _set_quantity(self, frame, menu):
        scale = frame.height / REF_HEIGHT
        x, y, w, h = menu.slider_track_rect
        cy = y + h//2
        if self.cfg.batch_size == "MAX":
            if menu.slider_fill_ratio >= .82:
                return True
            if menu.max_btn_rect is not None:
                mx, my, mw, mh = menu.max_btn_rect
                self._click(mx + mw//2, my + mh//2)
            else:
                self._drag(x+round(12*scale), x+w+round(16*scale), cy)
        elif not self._quantity_set:
            if not self._drag(x+w-round(10*scale), x+round(6*scale), cy):
                return False
            for _ in range(int(self.cfg.batch_size) - 1):
                if not self.ctx.wait_interruptible(.10) or not self._click(x+w+round(76*scale), cy):
                    return False
            self._quantity_set = True
        else:
            return True
        self.ctx.wait_interruptible(.26)
        return False

    def _menu(self, frame, page):
        self._report("准备烹饪")
        evidence = self._saw_items or (self._saw_cooking and self._level_frames >= 2)
        if self._cycle and not self._claimed and not evidence and time.monotonic() - self._since < 3:
            return True
        fresh = self._confirm(frame, .035)
        if fresh is None:
            return True
        menu = detect_cook_state(fresh.image, self.ui)
        if menu.state != "MENU" or menu.start_btn_enabled != page.start_btn_enabled:
            return True
        if abs(menu.start_btn_rect[0] - page.start_btn_rect[0]) > .02 * frame.height:
            return True  # 菜单还在滑入，等按钮稳定后再点击。
        if self._cycle:
            if not self._claimed:
                if not evidence:
                    log.warning("仍在菜单且未确认上一轮结算，已停机。请检查食材和背包。")
                    self._report("未确认结算")
                    return False
                self.completed_batches += 1
                log.info("已确认烹饪结果并回到菜单，第 %d 轮完成。", self.completed_batches)
            self._cycle = False
            self._claimed.clear()
            self._retry_at.clear()
            self._quantity_set = False
            self._since = time.monotonic()
            if 0 < self.cfg.target_batches <= self.completed_batches:
                log.info("完成设定的 %d 轮烹饪。", self.completed_batches)
                self._report("已完成")
                return False

        if self._menu_attempts >= 4:
            log.warning("无法确认份数设置，请检查材料和界面。")
            self._report("菜单未响应")
            return False
        if not menu.start_btn_enabled:
            log.warning("开始烹饪按钮灰显，可能食材不足，已停机。")
            self._report("食材不足")
            return False
        if not self._set_quantity(fresh, menu):
            self._menu_attempts += 1
            return True

        x, y, w, h = menu.start_btn_rect
        if self._click(x+w//2, y+h//2):
            self._cycle = True
            self._saw_cooking = self._saw_items = False
            self._level_frames = 0
            self._dumped = False
            self._menu_attempts = self._skip = 0
            self._previous = None
            self._since = self._still_since = time.monotonic()
            self._next_ocr = 0.
            self._report("烹饪中")
            log.info("开始做菜，第 %d 轮，份数 %s。", self.completed_batches+1, self.cfg.batch_size)
            self.ctx.wait_interruptible(.10)
        return True

    def step_frame(self, frame: Frame):
        if not self._ready():
            return True
        now = time.monotonic()
        if now - self._last_preview >= .23:
            self.ctx.event_bus.publish("preview", image=frame.image, raw_image=frame.image, overlays=[],
                                       stage="Cook", frame_id=frame.frame_id)
            self._last_preview = now
        page = detect_cook_state(frame.image, self.ui)
        if page.state == "MENU":
            return self._menu(frame, page)
        # 未亲自按下开始烹饪，不能跳过动画或领取其他功能的奖励。
        if not self._cycle:
            self._report("等待烹饪菜单")
            if now - self._since > 15.:
                log.warning("未看到烹饪菜单。请打开并选中想做的菜，再启动做菜。")
                return False
            return True

        thumb = _thumbnail(frame)
        if not _same(self._previous, thumb):
            self._still_since = now
            self._previous = thumb
        force = not self._dumped and now-self._since >= 10. and now-self._still_since >= 1.5
        if force:
            self._diagnose(frame)
        if now-self._since > 45.:
            log.warning("45 秒仍未回到菜单，已停止做菜，未继续点击。")
            self._report("等待结算超时")
            return False
        if page.state == "CUTSCENE_SKIP":
            self._saw_cooking = True
            self._report("烹饪动画")
            self._skip_cutscene(frame, page)
        elif page.state == "COOK_LEVEL":
            self._level_frames = min(2, self._level_frames + 1)
            self._report("等待结算")
            if self._saw_cooking:
                self._reward(frame, page)
        else:
            if page.state == "REWARD" and page.verified:
                self._saw_items = True
            self._report("等待结算")
            self._reward(frame, page, force)
        return True

    def run(self):
        if self.ctx.engine is None:
            raise RuntimeError("做菜会话未绑定暂停控制。")
        if self.ctx.is_live and (self.ctx.focus_guard is None or not self.ctx.config.window.require_foreground):
            raise RuntimeError("做菜需要启用前台窗口保护。")
        log.info("自动做菜（直做模式）· %s 轮，每轮 %s。自动跳过=%s 高级菜模板=%s",
                 self.cfg.target_batches or "不限", self.cfg.batch_size, self.cfg.auto_skip_cutscene,
                 "high_grade" in self.ui)
        missed = 0
        while not self.ctx.is_stopped():
            if self.ctx.engine.is_paused:
                self._report("已暂停")
                paused = time.monotonic()
                while self.ctx.engine.is_paused and not self.ctx.is_stopped():
                    time.sleep(.05)
                self._since += time.monotonic()-paused
                self._previous = None
                self._quantity_set = False
                continue
            self._serial = self.ctx.engine._pause_serial
            frame = self.ctx.grab_frame()
            if frame is None:
                missed += 1
                if missed >= 30:
                    log.warning("连续截图失败，停止做菜。")
                    self._report("截图失败")
                    break
                self.ctx.wait_interruptible(.25)
                continue
            missed = 0
            if not self.step_frame(frame):
                break
            self.ctx.wait_interruptible(.018 if self._cycle else .065)
        log.info("做菜会话结束，共 %d 轮，其中高级菜 / 额外结算 %d 轮。",
                 self.completed_batches, self.high_grade_batches)
