"""低力气检测与进食。只有抛竿受阻或补给不明确时才复核提示文字。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import re
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.config import resolve_project_path
from petit_fish.core.types import Frame
from petit_fish.fishing.daily_reward import reward_footer
from petit_fish.vision.fishing_hud import Hud, classify_hud, empty_meter, stamina_warning

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.food")
_EMPTY = re.compile(r"(?:力气|体力)(?:已经|已|快|值)?(?:不足|不够|用完|用光|耗尽|没有了|太低)|(?:没有|没剩|没)(?:力气|体力)|无法使用工具.{0,20}(?:烹饪|食用食物)")


@dataclass
class FoodRecovery:
    """每次按键至多记一次失败，所有巡钓和抛竿入口共享。"""

    failures: int = 0
    uncertain: int = 0
    pending: bool = False


def _active(ctx: FishingContext) -> bool:
    return not ctx.is_stopped() and not (ctx.engine and ctx.engine.is_paused is True)


def _next_attempt(ctx: FishingContext) -> float:
    return max(ctx.last_eat_time + 12., ctx.eat_backoff_until)


def can_eat(ctx: FishingContext) -> bool:
    return ctx.config.settle.auto_eat_food and _active(ctx) and time.perf_counter() >= _next_attempt(ctx)


def _stop_exhausted(ctx: FishingContext, reason: str) -> bool:
    message = f"{reason}。已停止钓鱼，请补充食物并检查 {ctx.config.input.food_hotkey.upper()} 快捷栏后重新启动"
    if ctx.engine is not None:
        ctx.engine.stop()
    ctx.input.release_all()
    ctx.patrol_lock = ctx.target_fish = None
    log.error(message)
    ctx.event_bus.publish("error", message=message)
    return False


def _failed_refill(ctx: FishingContext, evidence: str) -> bool:
    state = ctx.food_recovery
    state.pending = False
    state.failures += 1
    if state.failures >= 3:
        return _stop_exhausted(ctx, f"连续 3 次进食未恢复力气（{evidence}），食物可能耗尽")
    delay = 12 * state.failures
    ctx.eat_backoff_until = max(ctx.eat_backoff_until, time.perf_counter() + delay)
    log.warning("进食未恢复力气（%s），第 %d/3 次，至少等 %d 秒再试", evidence, state.failures, delay)
    return True


def handle_exhausted(ctx: FishingContext, *, confirmed_notice: bool = False) -> None:
    """已见空表或工具禁用提示，冷却期内不抛竿，不连续走 on_error。"""
    ctx.input.release_all()
    ctx.patrol_lock = ctx.target_fish = None
    if not _active(ctx):
        return
    if not ctx.config.settle.auto_eat_food:
        if ctx.wait_interruptible(.18):
            fresh = ctx.grab_frame()
            if fresh is not None and _active(ctx) and food_hud(fresh) and empty_meter(fresh):
                _stop_exhausted(ctx, "连续确认力气为 0，自动进食已关闭")
        return
    remaining = _next_attempt(ctx) - time.perf_counter()
    if remaining > 0:
        # 必须能随时响应暂停、切窗和急停。等待后重新抓图，不能沿用旧 OCR 结果按键。
        while remaining > 0:
            wait = min(remaining, 1.)
            if not ctx.wait_interruptible(wait):
                return
            fresh = ctx.grab_frame()
            if fresh is None or not _active(ctx) or not food_hud(fresh) or not empty_meter(fresh):
                return
            remaining -= wait
        confirmed_notice = False
    eat_food(ctx, confirmed_notice=confirmed_notice)


@lru_cache(maxsize=1)
def _food_labels():
    """用户实机画面中的两个按钮字形，标准高度 800。"""
    try:
        with np.load(resolve_project_path("assets/templates/food_confirmation.npz")) as labels:
            return labels["again"], labels["cancel"]
    except (OSError, ValueError, KeyError):
        log.warning("缺少进食确认模板，停用自动取消。")
        return None


def food_cancel_point(frame: Frame) -> tuple[int, int] | None:
    """底部米色对话框和右侧上下两项同时匹配时，返回「取消」中心。"""
    h, w = frame.height, frame.width
    if h < 240 or w < 320:
        return None
    # 用稀疏采样排除普通游戏画面。
    sample = frame.image[round(.78*h):round(.93*h):max(1,h//60),
                         round(.36*w):round(.64*w):max(1,w//80)]
    if (cv2.inRange(sample, (162,185,194), (237,253,255)) > 0).mean() < .72:
        return None
    labels = _food_labels()
    if labels is None or classify_hud(frame) != Hud.UNKNOWN:
        return None
    s = h / 800
    x0, y0 = w//2, round(.46*h)
    area = frame.image[y0:round(.715*h), x0:round(.94*w)]
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1/s, fy=1/s, interpolation=cv2.INTER_AREA)
    for scale in (1., .95, 1.05, .90, 1.10, .85, 1.15):
        points = []
        for label in labels:
            tpl = cv2.resize(label, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            th, tw = tpl.shape
            if th > gray.shape[0] or tw > gray.shape[1]:
                break
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED))
            if score < .72:
                break
            points.append((x + tw/2, y + th/2))
        if len(points) == 2:
            (ax, ay), (cx, cy) = points
            if 40*scale < cy-ay < 76*scale and -4 < ax-cx < 40*scale:
                return round(x0 + cx*s), round(y0 + cy*s)
    return None


def cancel_extra_food(ctx: FishingContext, frame: Frame) -> bool:
    """双帧复核，避免在弹窗消失或切到其他界面后仍点击。"""
    if not ctx.is_live or not ctx.config.settle.auto_eat_food or ctx.is_stopped():
        return False
    point = food_cancel_point(frame)
    if point is None:
        return False
    ctx.input.release_all()
    if time.perf_counter() < ctx.food_cancel_until:
        return ctx.wait_interruptible(.2)
    if not ctx.wait_interruptible(.14):
        return False
    fresh = ctx.grab_frame()
    if fresh is None or (fresh.width, fresh.height) != (frame.width, frame.height):
        return False
    recheck = food_cancel_point(fresh)
    if (recheck is None or max(abs(a-b) for a, b in zip(point, recheck)) > frame.height*.01
            or ctx.is_stopped() or (ctx.engine and ctx.engine.is_paused)):
        return False
    ctx.eat_backoff_until = time.perf_counter() + 60.
    ctx.food_cancel_until = time.perf_counter() + 3.
    ctx.input.click("left", *recheck, hold_ms=65)
    log.info("识别到「继续食用」，已点取消，60 秒内不再进食")
    return ctx.wait_interruptible(.55)


def tool_notice(frame: Frame) -> Frame | None:
    """抓取深底浅字的长条工具提示。支持靠上、偏左及超宽屏，不裁掉句首。"""
    scale = min(1., 540 / frame.height)
    upper = frame.image[:round(.75*frame.height)]
    small = cv2.resize(upper, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    light = cv2.inRange(small, (137, 164, 171), (255, 255, 255))
    rows = cv2.dilate(light, np.ones((3, 13), np.uint8))
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(rows)[2][1:]:
        if not (7 <= h <= 25 and 15*h <= w <= 37*h and w > 180):
            continue
        y1, y2 = max(0, y-h//2), min(len(rows), y+h+h//2)
        if (small[y1:y2, x:x+w].max(axis=2) < 121).mean() < .49:
            continue
        crop = upper[round(y1/scale):round(y2/scale), round(x/scale):round((x+w)/scale)]
        return Frame(cv2.resize(crop, (round(72*crop.shape[1]/crop.shape[0]),72)))
    return None


def food_hud(frame: Frame) -> bool:
    """鱼竿按钮被耗尽动画遮住时，须同时看见红色 0、Z 键和工具提示条。"""
    hud = classify_hud(frame)
    return hud == Hud.READY or (hud == Hud.UNKNOWN and empty_meter(frame)
                                and tool_notice(frame) is not None)


def stamina_message(ctx: FishingContext, frame: Frame) -> bool:
    """只读取中部游戏提示，避开任务栏和底部操作按钮。"""
    try:
        height = min(800, frame.height)
        image = frame.image
        if height < frame.height:
            image = cv2.resize(image, (round(frame.width*height/frame.height), height),
                               interpolation=cv2.INTER_AREA)
        # 独立提示条保留完整文字。全屏回退时包含靠近顶部的提示。
        roi = None if frame.width >= 6*frame.height else [.02, .025, .96, .84]
        result = ctx.ocr.recognize(Frame(image), ["力气", "体力", "无法使用工具"], roi=roi)
        return result.hit and result.score >= .68 and any(
            _EMPTY.search(re.sub(r"\s+", "", text)) for text in result.detail["matched_texts"])
    except Exception as exc:
        log.warning("读取力气提示失败，保留图标检测：%s", exc)
        return False


def food_drawer_open(frame: Frame) -> bool:
    """识别按 Z 后弹出的右侧浅米白「消耗品 / 食物选择栏」抽屉，兼容 4:3 / 16:10 / 16:9 / 21:9。

    仅当右侧顶到底均覆盖连续暖米白底板、且左侧主视野不是大片米白时返回 True，
    避免把进食动画中短暂隐藏的 HUD 误判为食物选择栏而误按 Esc 打开游戏主菜单。
    """
    h, w = frame.height, frame.width
    if h < 160 or w < 240:
        return False
    s = h / 800.0
    x0 = max(0, w - round(390 * s))
    x1 = max(x0 + 16, w - round(6 * s))
    panel = frame.image[:, x0:x1]
    if panel.size == 0:
        return False
    ps = cv2.resize(panel, (146, 300), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(ps, cv2.COLOR_BGR2HSV)
    b = ps[:, :, 0].astype(np.int16)
    g = ps[:, :, 1].astype(np.int16)
    r = ps[:, :, 2].astype(np.int16)
    cream = (hsv[:, :, 1] <= 58) & (hsv[:, :, 2] >= 205) & (r >= b + 6) & (g >= b + 4)
    top_r = float(cream[6:95, :].mean())
    mid_r = float(cream[95:205, :].mean())
    bot_r = float(cream[205:294, :].mean())
    edge_r = float(cream[20:280, -28:].mean())
    if not (top_r >= 0.30 and mid_r >= 0.30 and bot_r >= 0.30 and edge_r >= 0.50):
        return False
    left_end = max(16, x0 - round(40 * s))
    left = frame.image[:, :left_end]
    if left.size:
        ls = cv2.resize(left, (180, 200), interpolation=cv2.INTER_AREA)
        lhsv = cv2.cvtColor(ls, cv2.COLOR_BGR2HSV)
        lb = ls[:, :, 0].astype(np.int16)
        lg = ls[:, :, 1].astype(np.int16)
        lr = ls[:, :, 2].astype(np.int16)
        left_cream = float(((lhsv[:, :, 1] <= 58) & (lhsv[:, :, 2] >= 205) & (lr >= lb + 6) & (lg >= lb + 4)).mean())
        if left_cream >= 0.35:
            return False
    return True


def eat_food(ctx: FishingContext, *, confirmed_notice: bool = False) -> bool:
    """一轮只按一次。仅稳定的 0 或明确的工具禁用提示可升级到停机。"""
    if not can_eat(ctx):
        return False
    key = ctx.config.input.food_hotkey
    ctx.input.release_all()
    if ctx.is_live:
        if not ctx.wait_interruptible(.18):
            return False
        before = ctx.grab_frame()
        if before is None or not food_hud(before) or not can_eat(ctx):
            return False
        low = stamina_warning(before)
        if low is False:
            ctx.food_recovery = FoodRecovery()
            return True
        if low is None and not confirmed_notice:
            # 一帧低读数在复核帧消失，不盲按 Z 打开食物抽屉。
            banner = tool_notice(before)
            if banner is None or not stamina_message(ctx, banner):
                return False
            confirmed_notice = True
        if not isinstance(ctx.food_recovery, FoodRecovery):
            ctx.food_recovery = FoodRecovery()
        state = ctx.food_recovery
        blocked = confirmed_notice or empty_meter(before)
        if blocked and state.pending:
            # 上次按键后 HUD 消失，直到下一次空表/工具提示才能确认失败。
            state.pending = False
            state.failures += 1
            if state.failures >= 3:
                return _stop_exhausted(ctx, "连续 3 次进食后再次确认力气耗尽")
        if not can_eat(ctx):
            return False
        state.pending = blocked

    # 在按键之前登记时间。暂停、抓帧失败和多个进食入口都共享这次冷却。
    ctx.last_eat_time = time.perf_counter()
    log.info("力气不足，按 [%s] 吃食物", key.upper())
    ctx.input.press_action(key, hold_ms=85)
    if not ctx.is_live:
        ctx.stats.stamina_refills += 1
        ctx.publish_state()
        return ctx.wait_interruptible(.95)

    drawer_hits = zero_hits = normal_hits = 0
    for delay in (.95, .65, .65, .65, .65):
        if not ctx.wait_interruptible(delay):
            return False
        post = ctx.grab_frame()
        if post is None or not _active(ctx):
            return False
        hud = classify_hud(post)
        if hud == Hud.UNKNOWN and cancel_extra_food(ctx, post):
            ctx.food_recovery = FoodRecovery()
            return True
        if hud == Hud.READY or (hud == Hud.UNKNOWN and empty_meter(post)):
            drawer_hits = 0
            low = stamina_warning(post)
            zero_hits = zero_hits + 1 if low is True and empty_meter(post) else 0
            normal_hits = normal_hits + 1 if low is False else 0
            if normal_hits >= 2:
                ctx.food_recovery = FoodRecovery()
                ctx.stats.stamina_refills += 1
                ctx.publish_state()
                log.info("已确认力气数字恢复正常")
                return True
            # 低力气旧数字在动画中可能停留多帧。继续看画面，不再次按键。
            continue
        zero_hits = normal_hits = 0
        if hud != Hud.UNKNOWN:
            return False
        drawer_hits = drawer_hits + 1 if food_drawer_open(post) else 0
        if drawer_hits >= 2:
            log.warning("已确认打开食物选择栏，请检查快捷栏，60 秒内不再进食")
            ctx.eat_backoff_until = time.perf_counter() + 60.
            ctx.input.press_key("esc", hold_ms=65)
            if not ctx.wait_interruptible(.45):
                return False
            return _failed_refill(ctx, "力气耗尽且只打开食物选择栏") if blocked else True
    if zero_hits >= 2:
        return _failed_refill(ctx, "末两帧力气均为 0")
    if hud == Hud.READY:
        # 只有按键无反应才检查一次提示条。动画中的旧数字、读数消失都不是耗尽证据。
        banner = tool_notice(post)
        if banner is not None and stamina_message(ctx, banner):
            return _failed_refill(ctx, "工具提示力气不足")
        state.uncertain += 1
        delay = min(60, 12 * state.uncertain)
        ctx.eat_backoff_until = time.perf_counter() + delay
        log.info("进食结果待确认（%s），%d 秒内不补按", "低力气" if low else "数字不稳定或不可见", delay)
        return True
    if reward_footer(post) is None:
        log.warning("进食后暂未恢复持竿状态，等待界面恢复，60 秒内不再进食")
        ctx.eat_backoff_until = time.perf_counter() + 60.
    return False
