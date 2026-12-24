"""识别钓到新鱼时弹出的对话框/图鉴对话并自动点击结束对话。

仅在持竿 HUD 消失 (Hud.UNKNOWN) 且排除右侧食物选择栏、每日福利、商城/设置/好友等界面后生效：
- 收线刚结束进入新鱼展示动画后的 25 秒窗口内，支持识别含趣味文案的多页新鱼对话框并逐页左键点击至恢复持竿；
- 其他时刻仅在视觉对话框 + OCR 命中新鱼/图鉴/继续对话关键词时才点击，绝不误点商店、ESC 菜单或好友面板。
"""
from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.types import Frame
from petit_fish.fishing.daily_reward import reward_footer
from petit_fish.fishing.food import food_cancel_point, food_drawer_open
from petit_fish.fishing.friend_summary import summary_panel_visible
from petit_fish.vision.fishing_hud import Hud, classify_hud

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.new_fish_dialog")

# 新鱼/图鉴对话框常见关键词（非收线窗口必须命中至少其一才允许点击）
_DIALOG_KEYWORDS = (
    "钓到",
    "新发现",
    "新图鉴",
    "图鉴",
    "收录",
    "录入",
    "初次",
    "第一次",
    "新鱼",
    "万象",
    "生态馆",
    "渔获",
    "鱼获",
    "点击继续",
    "点击屏幕继续",
    "点击任意处继续",
    "继续对话",
    "居然钓",
    "太好了",
)

# 严禁点击的系统菜单、商店、支付、背包、好友、每日福利等关键词
_FORBIDDEN_KEYWORDS = (
    "购买",
    "续费",
    "支付",
    "充值",
    "商城",
    "退出游戏",
    "返回登录",
    "系统设置",
    "联机设置",
    "星空码",
    "好友",
    "消耗品",
    "默认顺序",
    "背包",
    "月卡",
    "季卡",
    "领取奖励",
    "取消",
    "删除",
    "放弃",
    "传送",
    "卖东西",
    "购买物品",
    "当前状态无法打开",
    "确定退出",
    "离开星球",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def dialogue_box_candidate(frame: Frame) -> bool:
    """快速视觉预筛（<1ms）：判断底部中央是否存在星布谷地样式的对话框气泡或「点击继续」提示条。"""
    if frame.height < 160 or frame.width < 240:
        return False
    if food_drawer_open(frame) or reward_footer(frame) is not None:
        return False

    small = cv2.resize(frame.image, (480, 300), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    b = small[:, :, 0].astype(np.int16)
    r = small[:, :, 2].astype(np.int16)

    # 1) 底部中央暖米白/浅白圆角对话框气泡 (y∈[184,294], x∈[54,426])
    roi_y1, roi_y2, roi_x1, roi_x2 = 184, 294, 54, 426
    s_roi = hsv[roi_y1:roi_y2, roi_x1:roi_x2, 1]
    v_roi = hsv[roi_y1:roi_y2, roi_x1:roi_x2, 2]
    b_roi = b[roi_y1:roi_y2, roi_x1:roi_x2]
    r_roi = r[roi_y1:roi_y2, roi_x1:roi_x2]
    g_roi = gray[roi_y1:roi_y2, roi_x1:roi_x2]

    cream = (((s_roi <= 72) & (v_roi >= 195) & (r_roi >= b_roi + 2)) | ((s_roi <= 28) & (v_roi >= 220))).astype(np.uint8)
    cream = cv2.morphologyEx(cream, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(cream)[2][1:]:
        if not (165 <= w <= 365 and 24 <= h <= 96 and area >= 0.60 * w * h):
            continue
        cx = roi_x1 + x + w * 0.5
        if abs(cx - 240.0) > 65.0:
            continue
        inner = g_roi[y + 4 : max(y + 5, y + h - 4), x + 8 : max(x + 9, x + w - 8)]
        if inner.size:
            dark_text = float((inner < 155).mean())
            if 0.008 <= dark_text <= 0.45:
                return True

    # 2) 底部中央深色半透明圆角对话框 (y∈[190,295], x∈[50,430])
    d_y1, d_y2, d_x1, d_x2 = 190, 295, 50, 430
    d_v = hsv[d_y1:d_y2, d_x1:d_x2, 2]
    d_s = hsv[d_y1:d_y2, d_x1:d_x2, 1]
    d_g = gray[d_y1:d_y2, d_x1:d_x2]
    dark = ((d_v <= 108) & (d_s <= 135)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(dark)[2][1:]:
        if not (175 <= w <= 372 and 24 <= h <= 92 and area >= 0.62 * w * h):
            continue
        cx = d_x1 + x + w * 0.5
        if abs(cx - 240.0) > 62.0:
            continue
        # 必须包含清晰浅色文字且左右屏幕最外沿不应是同色大暗块（排斥纯夜海/黑屏）
        inner = d_g[y + 4 : max(y + 5, y + h - 4), x + 8 : max(x + 9, x + w - 8)]
        if not inner.size:
            continue
        light_text = float((inner >= 175).mean())
        if not (0.008 <= light_text <= 0.35):
            continue
        # 文本区应有显著水平文字边缘
        edges = cv2.Canny(inner, 40, 120)
        if float((edges > 0).mean()) >= 0.025:
            return True

    # 3) 底部居中「点击屏幕继续 / 点击继续」浅色提示文字条
    strip = gray[266:297, 145:335]
    if strip.size and float(strip.mean()) < 145.0:
        white = cv2.threshold(strip, 175, 255, cv2.THRESH_BINARY)[1]
        nz = cv2.countNonZero(white)
        if 45 <= nz <= 950:
            bx, by, bw, bh = cv2.boundingRect(white)
            bcx = bx + bw * 0.5
            if 32 <= bw <= 155 and 5 <= bh <= 20 and abs(bcx - 95.0) <= 22.0:
                return True

    return False


def _resize_for_ocr(frame: Frame) -> Frame:
    if frame.height <= 800:
        return frame
    new_h = 800
    new_w = max(64, round(frame.width * new_h / frame.height))
    return Frame(cv2.resize(frame.image, (new_w, new_h), interpolation=cv2.INTER_AREA))


def _ocr_read_text(ctx: FishingContext, frame: Frame, roi: list[float]) -> tuple[str, float, tuple[int, int] | None]:
    work = _resize_for_ocr(frame)
    res = ctx.ocr.recognize(work, [], roi=roi)
    if not res.hit:
        return "", 0.0, None
    texts = res.detail.get("matched_texts") or []
    joined = "".join("".join(str(t).split()) for t in texts)
    click_pt: tuple[int, int] | None = None
    if res.box is not None and work.width > 0 and work.height > 0:
        sx = frame.width / float(work.width)
        sy = frame.height / float(work.height)
        cx = int(round(res.box.center[0] * sx))
        cy = int(round(res.box.center[1] * sy))
        click_pt = (cx, cy)
    return joined, float(res.score), click_pt


def _classify_dialog(
    ctx: FishingContext,
    frame: Frame,
    *,
    after_reel: bool,
) -> tuple[bool, str, tuple[int, int]]:
    """通过 OCR 核实当前画面是否为新鱼对话框，返回 (is_dialog, summary_text, click_xy)。"""
    default_xy = (frame.width // 2, round(frame.height * 0.82))
    if summary_panel_visible(frame):
        return False, "", default_xy
    try:
        bot_text, bot_score, bot_xy = _ocr_read_text(ctx, frame, roi=[0.08, 0.56, 0.84, 0.43])
    except Exception as exc:
        log.warning("新鱼对话框 OCR 读取失败，暂不点击：%s", exc)
        return False, "", default_xy

    if not bot_text or bot_score < 0.52:
        return False, "", default_xy
    if any(bad in bot_text for bad in _FORBIDDEN_KEYWORDS):
        return False, "", default_xy

    cjk_count = len(_CJK_RE.findall(bot_text))
    has_keyword = any(kw in bot_text for kw in _DIALOG_KEYWORDS)
    if not has_keyword:
        if not (after_reel and cjk_count >= 4 and bot_score >= 0.58):
            return False, "", default_xy

    # 二次安全校验：检查上半屏/标题栏，排除商店、设置、联机好友、月卡等非对话界面
    try:
        top_text, _, _ = _ocr_read_text(ctx, frame, roi=[0.04, 0.03, 0.92, 0.54])
    except Exception:
        top_text = ""
    if top_text and any(bad in top_text for bad in _FORBIDDEN_KEYWORDS):
        return False, "", default_xy

    # 将点击坐标约束在安全的中下部对话框范围内，远离四角关闭/地图/背包按钮
    cx, cy = bot_xy if bot_xy is not None else default_xy
    cx = max(round(frame.width * 0.28), min(round(frame.width * 0.72), cx))
    cy = max(round(frame.height * 0.68), min(round(frame.height * 0.91), cy))
    return True, bot_text[:28], (cx, cy)


class NewFishDialog:
    """钓到新鱼对话框自动识别与点击处理器。"""

    _POST_REEL_WINDOW_SEC = 25.0
    _MAX_CLICKS = 6

    def __init__(self) -> None:
        self.next_check = 0.0

    def handle(self, ctx: FishingContext, frame: Frame, *, count_catch: bool = True) -> bool:
        now = time.perf_counter()
        if not ctx.is_live or ctx.is_stopped() or (ctx.engine is not None and ctx.engine.is_paused):
            return False
        if now < self.next_check:
            return False
        if classify_hud(frame) != Hud.UNKNOWN:
            return False
        if food_cancel_point(frame) is not None or food_drawer_open(frame) or reward_footer(frame) is not None:
            self.next_check = now + 0.8
            return False

        recent_at = float(getattr(ctx, "recent_reel_lost_hud_at", 0.0) or 0.0)
        # 结算横幅已确认渔获时，紧接着出现的图鉴也可能只有趣味文案。
        after_reel = not count_catch or (recent_at > 0.0 and (now - recent_at) <= self._POST_REEL_WINDOW_SEC)
        has_box = dialogue_box_candidate(frame)

        # 非收线后的普通 Hud.UNKNOWN 画面，必须先通过快速视觉预筛才调用 OCR，避免无谓开销
        if not after_reel and not has_box:
            self.next_check = now + 0.85
            return False

        self.next_check = now + (0.45 if after_reel else 0.95)
        is_dialog, preview, click_xy = _classify_dialog(ctx, frame, after_reel=after_reel)
        if not is_dialog:
            return False

        # 确认短时画面稳定且仍处于 Hud.UNKNOWN，避免过场切镜瞬间误点
        ctx.input.release_all()
        if not ctx.wait_interruptible(0.14):
            return True
        fresh = ctx.grab_frame()
        if fresh is None or ctx.is_stopped() or (ctx.engine is not None and ctx.engine.is_paused):
            return True
        if classify_hud(fresh) != Hud.UNKNOWN or food_drawer_open(fresh) or reward_footer(fresh) is not None:
            return False

        clicks = 0
        returned_ready = False
        cur = fresh
        for step in range(self._MAX_CLICKS):
            if ctx.is_stopped() or (ctx.engine is not None and ctx.engine.is_paused):
                return True
            if step > 0:
                if classify_hud(cur) == Hud.READY:
                    returned_ready = True
                    break
                if classify_hud(cur) != Hud.UNKNOWN or food_drawer_open(cur) or reward_footer(cur) is not None:
                    break
                still_dialog, preview, click_xy = _classify_dialog(ctx, cur, after_reel=True)
                if not still_dialog:
                    # 对话框文字已消失，等待收尾镜头拉回持竿主界面
                    wait_end = time.perf_counter() + 1.8
                    while time.perf_counter() < wait_end and not ctx.is_stopped():
                        if not ctx.wait_interruptible(0.20):
                            return True
                        probe = ctx.grab_frame()
                        if probe is None:
                            break
                        if classify_hud(probe) == Hud.READY:
                            returned_ready = True
                            break
                        if classify_hud(probe) == Hud.UNKNOWN and not food_drawer_open(probe) and reward_footer(probe) is None:
                            again, preview, click_xy = _classify_dialog(ctx, probe, after_reel=True)
                            if again:
                                cur = probe
                                break
                    else:
                        break
                    if returned_ready:
                        break
                    if classify_hud(cur) != Hud.UNKNOWN:
                        break

            # 收竿后可能直接进入好友总结。即便在两帧之间切页，也不能用旧对话框坐标点击。
            if summary_panel_visible(cur):
                return False
            clicks += 1
            log.info("检测到钓到新鱼对话框「%s」，点击 (%d, %d) 推进/结束对话（第 %d 次）",
                     preview, click_xy[0], click_xy[1], clicks)
            ctx.input.click("left", cx=click_xy[0], cy=click_xy[1], hold_ms=80)
            if not ctx.wait_interruptible(0.55):
                return True
            nxt = ctx.grab_frame()
            if nxt is None:
                break
            cur = nxt
            if classify_hud(cur) == Hud.READY:
                returned_ready = True
                break

        if not returned_ready and clicks > 0:
            # 末次点击后给足镜头拉回与 HUD 淡入时间
            wait_end = time.perf_counter() + 1.6
            while time.perf_counter() < wait_end and not ctx.is_stopped():
                if not ctx.wait_interruptible(0.20):
                    return True
                probe = ctx.grab_frame()
                if probe is None:
                    break
                if classify_hud(probe) == Hud.READY:
                    returned_ready = True
                    break

        if returned_ready:
            if count_catch and after_reel:
                ctx.stats.catches += 1
                if getattr(ctx, "recent_reel_was_gold", False):
                    ctx.stats.gold_catches += 1
                if ctx.navigator is not None:
                    ctx.navigator.spot_catches += 1
                ctx.stats.missed_bites = max(0, ctx.stats.missed_bites - 1)
                ctx.publish_state()
                log.info("新鱼对话框已结束并恢复持竿，确认渔获，累计 %d 条", ctx.stats.catches)
            else:
                log.info("新鱼对话框已点击关闭，恢复持竿界面")
            ctx.recent_reel_lost_hud_at = 0.0
            ctx.recent_reel_was_gold = False
            ctx.patrol_lock = None
            ctx.target_fish = None
            ctx.last_reel_outcome = "unknown"
            self.next_check = time.perf_counter() + 1.0
            return True

        log.warning("连续点击 %d 次后仍未回到持竿界面，暂缓 15 秒再检查新鱼对话框", clicks)
        self.next_check = time.perf_counter() + 15.0
        return True
