"""低力气检测与进食。抛竿失败时才对提示文字做 OCR。"""
from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.fishing.daily_reward import reward_footer
from petit_fish.vision.fishing_hud import Hud, classify_hud, empty_meter, stamina_warning

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.food")
_EMPTY = re.compile(r"(?:力气|体力)(?:已经|已|快|值)?(?:不足|不够|用完|用光|耗尽|没有了|太低)|(?:没有|没剩|没)(?:力气|体力)|无法使用工具.{0,20}(?:烹饪|食用食物)")


def can_eat(ctx: FishingContext) -> bool:
    return (ctx.config.settle.auto_eat_food and not ctx.is_stopped()
            and time.perf_counter() >= max(ctx.last_eat_time + 5., ctx.eat_backoff_until))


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


def eat_food(ctx: FishingContext) -> bool:
    """停步后再按快捷键。只有仍看到低力气数字才允许补按一次。"""
    if not can_eat(ctx):
        return False
    key = ctx.config.input.food_hotkey
    ctx.input.release_all()
    if not ctx.is_live:
        ctx.input.press_action(key, hold_ms=130)
        ctx.last_eat_time = time.perf_counter()
        ctx.stats.stamina_refills += 1
        ctx.publish_state()
        return ctx.wait_interruptible(.95)
    for attempt in range(2):
        if not ctx.wait_interruptible(.18):
            return False
        before = ctx.grab_frame()
        if before is None or ctx.is_stopped():
            return False
        if not food_hud(before):
            return False
        low = stamina_warning(before)
        if low is False or (attempt and low is None):
            return True
        log.info("力气不足，按 [%s] 吃食物（第 %d 次）", key.upper(), attempt+1)
        ctx.input.press_action(key, hold_ms=130)
        ctx.last_eat_time = time.perf_counter()
        for delay in (.95, .6, .65):
            if not ctx.wait_interruptible(delay):
                return False
            post = ctx.grab_frame()
            if post is None or ctx.is_stopped():
                return False
            hud = classify_hud(post)
            if hud == Hud.READY or (hud == Hud.UNKNOWN and empty_meter(post)):
                low = stamina_warning(post)
                hud = Hud.READY
                if low is False:
                    ctx.stats.stamina_refills += 1
                    ctx.publish_state()
                    log.info("已确认力气数字恢复正常")
                    return True
                # 动画中食物槽可能短暂消失，等下一帧核实。
            elif hud != Hud.UNKNOWN:
                return False
        if hud == Hud.READY and low is None:
            log.info("进食后食物槽已隐藏，未能核实力气，暂不补按")
            return True
        if hud == Hud.UNKNOWN:
            if reward_footer(post) is not None:
                return False
            log.warning("进食后界面未恢复，关闭可能的食物选择栏，暂停进食 60 秒")
            ctx.eat_backoff_until = time.perf_counter() + 60.
            ctx.input.press_key("esc", hold_ms=65)
            return ctx.wait_interruptible(.45)
    ctx.eat_backoff_until = time.perf_counter() + 60.
    log.warning("两次进食后仍然力气不足，请检查快捷食物和键位，60 秒后重试")
    return True
