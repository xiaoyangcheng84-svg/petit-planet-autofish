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


def eat_food(ctx: FishingContext) -> bool:
    """停步后再按快捷键。只有仍看到低力气数字才允许补按一次；仅确认弹出食物选择栏时才按 Esc 关闭。"""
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
        hud = Hud.UNKNOWN
        post = before
        drawer_hits = 0
        ready_low_hits = 0
        # 进食动画与体力条恢复实测可达 2.4~3.2s，延长等待避免动画未结束误判界面异常
        for delay in (.95, .65, .65, .65, .65):
            if not ctx.wait_interruptible(delay):
                return False
            post = ctx.grab_frame()
            if post is None or ctx.is_stopped():
                return False
            hud = classify_hud(post)
            if hud == Hud.READY or (hud == Hud.UNKNOWN and empty_meter(post)):
                drawer_hits = 0
                low = stamina_warning(post)
                hud = Hud.READY
                if low is False:
                    ctx.stats.stamina_refills += 1
                    ctx.publish_state()
                    log.info("已确认力气数字恢复正常")
                    return True
                if low is True:
                    ready_low_hits += 1
                    if ready_low_hits >= 3:
                        break
                # 动画中食物槽可能短暂消失，等下一帧核实。
            elif hud != Hud.UNKNOWN:
                return False
            elif food_drawer_open(post):
                drawer_hits += 1
                if drawer_hits >= 2:
                    log.warning("按 [%s] 后确认弹出食物选择栏（可能食物已耗尽或未装备），按 Esc 关闭并暂停进食 60 秒", key.upper())
                    ctx.eat_backoff_until = time.perf_counter() + 60.
                    ctx.input.press_key("esc", hold_ms=65)
                    return ctx.wait_interruptible(.45)
            else:
                drawer_hits = 0
        if hud == Hud.READY and low is None:
            log.info("进食后食物槽已隐藏，未能核实力气，暂不补按")
            return True
        if hud == Hud.UNKNOWN:
            if reward_footer(post) is not None:
                return False
            # 严禁在未确认右侧食物选择栏时盲按 Esc，否则会在主界面直接弹出游戏 ESC 系统菜单。
            if food_drawer_open(post):
                if not ctx.wait_interruptible(.15):
                    return False
                recheck = ctx.grab_frame()
                if recheck is not None and classify_hud(recheck) == Hud.UNKNOWN and food_drawer_open(recheck):
                    log.warning("按 [%s] 后确认弹出食物选择栏（可能食物已耗尽或未装备），按 Esc 关闭并暂停进食 60 秒", key.upper())
                    ctx.eat_backoff_until = time.perf_counter() + 60.
                    ctx.input.press_key("esc", hold_ms=65)
                    return ctx.wait_interruptible(.45)
            log.warning("进食后界面暂未恢复且未检测到食物选择栏，不按 Esc 以免误开菜单，暂停进食 60 秒")
            ctx.eat_backoff_until = time.perf_counter() + 60.
            return False
    ctx.eat_backoff_until = time.perf_counter() + 60.
    log.warning("两次进食后仍然力气不足，请检查快捷食物和键位，60 秒后重试")
    return True
