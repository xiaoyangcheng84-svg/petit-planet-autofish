"""识别每日福利弹窗。只在调度器空闲取帧时检查，绝不按本机时钟盲点。"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.vision.fishing_hud import Hud, classify_hud

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.daily_reward")


def _strip(frame: Frame, half: float, top: float, bottom: float) -> np.ndarray:
    h = frame.height
    w = min(frame.width // 2, round(half*h))
    mid = frame.width // 2
    return frame.image[round(h*top):round(h*bottom), mid-w:mid+w]


def reward_footer(frame: Frame) -> np.ndarray | None:
    """下方居中的单行白字，拒绝亮色菜单、常规游戏画面和散落光点。"""
    if frame.height < 200 or frame.width < 320:
        return None
    band = _strip(frame, .21, .927, .995)
    gray = cv2.cvtColor(cv2.resize(band, (336,54)), cv2.COLOR_BGR2GRAY)
    if gray.mean() > 132:
        return None
    white = cv2.threshold(gray, 163, 255, cv2.THRESH_BINARY)[1]
    x, y, w, h = cv2.boundingRect(white)
    nz = cv2.countNonZero(white)
    # 实机抗锯齿与发光文字在 336×54 下亮像素可达 ~1920、宽度接近 185~200；
    # 同时限制填充率 <= 0.72，避免把整块亮色菜单栏误放进 OCR。
    if (105 <= w <= 220 and 9 <= h <= 26 and abs(x + w/2 - 168) <= 12
            and 350 <= nz <= 2600 and nz <= .72 * w * h):
        return gray
    return None


def _recognized(ctx: FishingContext, frame: Frame) -> bool:
    """同时核对领取指令和每日卡片标题，排除商城、续费、普通结算弹窗。"""
    def read(part: np.ndarray, keywords: list[str]) -> str:
        result = ctx.ocr.recognize(Frame(part), keywords)
        if not result.hit or result.score < .65:
            return ""
        return "".join("".join(result.detail["matched_texts"]).split())

    prompt = read(_strip(frame, .24, .91, 1.), ["领取", "点击任意"])
    if "领取奖励" not in prompt or "点击" not in prompt:
        return False
    cards = read(_strip(frame, .58, .32, .52), ["月卡", "季卡", "每日", "购买", "续费", "支付"])
    return (any(t in cards for t in ("月卡每日福利", "季卡每日赠礼", "种星月卡"))
            and not any(t in cards for t in ("购买", "续费", "支付")))


class DailyReward:
    def __init__(self) -> None:
        self.next_check = 0.

    def handle(self, ctx: FishingContext, frame: Frame) -> bool:
        now = time.perf_counter()
        if (not ctx.is_live or not ctx.config.settle.auto_claim_daily or now < self.next_check
                or ctx.is_stopped() or ctx.engine.is_paused):
            return False
        self.next_check = now + .65
        footer = reward_footer(frame)
        if footer is None or classify_hud(frame) != Hud.UNKNOWN:
            return False
        ctx.input.release_all()
        self.next_check = now + 6.
        try:
            if not _recognized(ctx, frame):
                return False
        except Exception as exc:
            log.warning("每日福利识别失败，不点击：%s", exc)
            self.next_check = time.perf_counter() + 60.
            return False
        # OCR 期间可能切窗或已手动领取。用新帧核对提示、卡片及前台状态。
        if not ctx.wait_interruptible(.12):
            return True
        fresh = ctx.grab_frame()
        if fresh is None or fresh.image.shape != frame.image.shape:
            return True
        other = reward_footer(fresh)
        if other is None or classify_hud(fresh) != Hud.UNKNOWN:
            return True
        before = _strip(frame, .52, .35, .51)
        after = _strip(fresh, .52, .35, .51)
        if (cv2.absdiff(footer, other).mean() > 9 or cv2.absdiff(before, after).mean() > 14
                or ctx.is_stopped() or ctx.engine.is_paused):
            return True
        ctx.input.click("left", cx=fresh.width//2, cy=round(.953*fresh.height), hold_ms=85)
        self.next_check = time.perf_counter() + 3600.
        ctx.patrol_lock = ctx.target_fish = None
        ctx.last_reel_outcome = "unknown"
        log.info("已确认每日福利及领取提示，点击领取一次")
        if ctx.wait_interruptible(1.1):
            check = ctx.grab_frame()
            if check is not None and reward_footer(check) is not None:
                log.warning("领取提示仍在，请检查游戏界面，暂不重复点击")
        return True
