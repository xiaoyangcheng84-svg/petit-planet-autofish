"""只关闭「好友互动总结」书签上的 ×，绝不根据标题或固定坐标单独点击。"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.fishing.daily_reward import reward_footer
from petit_fish.fishing.food import food_drawer_open
from petit_fish.vision.fishing_hud import Hud, classify_hud

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.friend_summary")
_DANGER = ("购买", "支付", "充值", "删除", "取消", "确认", "退出", "设置", "商城", "续费", "放弃")
_CONTEXT = ("结成挚友", "结成时间", "星尘初遇", "拜访", "互动", "卫星")
_Y, _X = np.ogrid[-10:11, -10:11]
_RING = ((_X**2 + _Y**2) >= 42) & ((_X**2 + _Y**2) <= 70)


@dataclass(frozen=True)
class _Layout:
    """以 640×360 参考图中心为锚点，同时支持居中黑边和按高度布局的界面。"""
    sx: float
    sy: float
    ox: float
    oy: float

    def point(self, x, y):
        return round(self.ox + x*self.sx), round(self.oy + y*self.sy)

    def roi(self, frame, x, y, w, h, scale=1):
        x0, y0 = self.point(x, y)
        x1, y1 = self.point(x+w, y+h)
        return cv2.resize(frame.image[y0:y1, x0:x1], (round(w*scale), round(h*scale)),
                          interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_LINEAR)


def _ratio(img, low, high):
    return cv2.countNonZero(cv2.inRange(img, low, high)) / (img.shape[0]*img.shape[1])


def _panel(frame: Frame) -> _Layout | None:
    if frame.width < 480 or frame.height < 270:
        return None
    sx, sy = frame.width/640, frame.height/360
    fit = min(sx, sy)
    for x, y in dict.fromkeys(((fit, fit), (sy, sy), (sx, sy))):
        g = _Layout(x, y, (frame.width-640*x)/2, (frame.height-360*y)/2)
        if g.point(82, 38)[0] < 0 or g.point(575, 96)[0] > frame.width:
            continue
        header = cv2.cvtColor(g.roi(frame, 224, 53, 254, 38, .25), cv2.COLOR_BGR2HSV)
        if _ratio(header, (99, 87, 45), (121, 250, 143)) < .68:
            continue
        cards = cv2.cvtColor(g.roi(frame, 249, 112, 275, 176, .25), cv2.COLOR_BGR2HSV)
        if _ratio(cards, (7, 4, 182), (53, 76, 255)) < .54:
            continue
        side = cv2.cvtColor(g.roi(frame, 112, 108, 121, 183, .25), cv2.COLOR_BGR2HSV)
        if _ratio(side, (91, 83, 78), (120, 253, 255)) >= .45:
            return g
    return None


def summary_panel_visible(frame: Frame) -> bool:
    """给新鱼对话框做防误点。即便书签被遮住或 OCR 不可用，也不能点底部按钮。"""
    return _panel(frame) is not None


def _close_point(g: _Layout, frame: Frame) -> tuple[int, int] | None:
    # 在书签区域搜索亮核。疑似 ?、圆点、无 ×、多候选都不回退到盲点坐标。
    patch = g.roi(frame, 483, 26, 92, 70)
    light = cv2.inRange(patch, (130, 176, 180), (255, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(light)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hits = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:].tolist(), centers[1:]):
        if not (7 <= min(w, h) <= max(w, h) <= 15 and .32*w*h <= area < .90*w*h
                and .75 <= w/h <= 1.33 and 34 <= cx <= 67 and 22 <= cy <= 51):
            continue
        i, j = round(cx), round(cy)
        # 米白色 × 的四角比四条边的中点亮；小图压缩后笔画可能粘连。
        tile = cv2.resize(cv2.cvtColor(patch[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY),
                          (5, 5), interpolation=cv2.INTER_AREA)
        arms = tile[[0, 0, 4, 4], [0, 4, 0, 4]]
        edges = tile[[0, 2, 2, 4], [2, 0, 4, 2]]
        if tile[2, 2] < 178 or arms.min() < 115 or arms.mean() < edges.mean()+23:
            continue
        rim = patch[j-10:j+11, i-10:i+11][_RING]
        if _ratio(rim[:, None, :], (8, 15, 22), (77, 84, 112)) < .47:
            continue
        if any(_ratio(zone, (80, 85, 77), (102, 235, 235)) < .56 for zone in (
                hsv[j-20:j-9, i-9:i+10], hsv[j-7:j+9, i-13:i-9], hsv[j-7:j+9, i+9:i+13])):
            continue
        hits.append(g.point(483+cx+.5, 26+cy+.5))
    return hits[0] if len(hits) == 1 else None


def _recognized(ctx: FishingContext, g: _Layout, frame: Frame) -> bool:
    # 一次读完整面板，再按文本框位置划分标题、卡片区，防止标题自己兼作辅助证据。
    result = ctx.ocr.recognize(Frame(g.roi(frame, 82, 38, 472, 280, 2)), [])
    texts = result.detail.get("matched_texts") or []
    if not result.hit or result.score < .72 or len(result.overlays) != len(texts):
        return False
    lines = ["".join(t.split()) for t in texts]
    if any(word in "".join(lines) for word in _DANGER):
        return False
    title = body = ""
    for line, overlay in zip(lines, result.overlays):
        x, y = overlay.rect.center
        if 20 < x < 385 and 7 < y < 110:
            title += line
        elif y >= 125 and (x > 320 or y > 420):
            body += line
    return (("好友互动总结" in title or ("互动总结" in title and "难忘的互动记录" in title))
            and any(word in body for word in _CONTEXT))


def _candidate(frame: Frame):
    g = _panel(frame)
    if g is None:
        return None
    point = _close_point(g, frame)
    if (point is None or classify_hud(frame) != Hud.UNKNOWN or food_drawer_open(frame)
            or reward_footer(frame) is not None):
        return None
    return g, point


def _active(ctx):
    return ctx.is_live and not ctx.is_stopped() and not (ctx.engine and ctx.engine.is_paused)


class FriendSummaryHandler:
    def __init__(self):
        self.next_check = 0.
        self.attempts = 0

    def handle(self, ctx: FishingContext, frame: Frame) -> bool:
        now = time.perf_counter()
        if now < self.next_check or not _active(ctx):
            return False
        serial = getattr(ctx.engine, "_pause_serial", None)
        self.next_check = now + .35
        candidate = _candidate(frame)
        if candidate is None:
            return False
        g, point = candidate
        ctx.input.release_all()
        try:
            confirmed = _recognized(ctx, g, frame)
        except Exception as exc:
            log.warning("好友互动总结 OCR 失败，暂停识别 60 秒，未点击。%s", exc)
            self.next_check = time.perf_counter() + 60.
            return False
        self.next_check = time.perf_counter() + 1.
        if not confirmed:
            return False

        # 推理可能耗时。复查新帧中的文字区域、卡片、书签及 ×，只点新帧的质心。
        if not _active(ctx) or not ctx.wait_interruptible(.14):
            return True
        fresh = ctx.grab_frame()
        if fresh is None or fresh.image.shape != frame.image.shape:
            return True
        other = _candidate(fresh)
        if other is None or other[0] != g or math.dist(point, other[1]) > 2*g.sy:
            return True
        for roi in ((104, 45, 137, 39), (240, 102, 290, 193), (508, 34, 43, 48)):
            delta = cv2.absdiff(g.roi(frame, *roi), g.roi(fresh, *roi))
            if delta.mean() > 5 or cv2.resize(delta, (8, 5), interpolation=cv2.INTER_AREA).max() > 30:
                return True
        # 后台消息模式通常无需前台，但好友卡片有不可误触的关系按钮。
        # 在移动前和按下时都复核。两帧间即便已经暂停后恢复，也须从头识别。
        foreground = getattr(ctx.input, "target_is_foreground", None)

        def safe_to_click():
            if not _active(ctx) or serial != getattr(ctx.engine, "_pause_serial", None):
                return False
            if foreground is not None:
                return foreground()
            return ctx.focus_guard is not None and ctx.focus_guard()

        if not safe_to_click():
            return True
        x, y = other[1]
        if not ctx.input.click("left", cx=x, cy=y, hold_ms=80, guard=safe_to_click):
            return True
        ctx.patrol_lock = ctx.target_fish = None
        ctx.last_reel_outcome = "unknown"
        self.attempts += 1
        log.info("已复核好友互动总结，点击右上角 × (%d, %d)，第 %d 次", x, y, self.attempts)
        self.next_check = time.perf_counter() + 1.
        if self.attempts >= 3:
            self.next_check += 14.
        if not ctx.wait_interruptible(.75):
            return True
        check = ctx.grab_frame()
        if check is not None and not summary_panel_visible(check):
            log.info("好友互动总结已消失，当前界面为%s", classify_hud(check).value)
            self.attempts = 0
            self.next_check = time.perf_counter() + 1.
        elif self.attempts >= 3:
            log.warning("好友互动总结仍未确认关闭，15 秒后再检查，请核对游戏界面")
            self.attempts = 0
            self.next_check = time.perf_counter() + 15.
        return True
