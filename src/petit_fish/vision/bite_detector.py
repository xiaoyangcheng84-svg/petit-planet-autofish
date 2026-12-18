"""多特征融合咬钩检测器（帧差水花 + 浮漂下沉 + 咬钩UI提示 + 连续帧去抖）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from petit_fish.core.config import BiteConfig, resolve_project_path
from petit_fish.core.types import BiteSample, Frame, OverlayBox, PixelRect, RecognitionResult
from petit_fish.vision.recognizers import build_hsv_mask, match_template
from petit_fish.vision.roi import crop_normalized, make_centered_rect, imread_unicode


@lru_cache(maxsize=4)
def _hook_template(path: Path, ref_height: int) -> np.ndarray | None:
    image = imread_unicode(path)
    if image is None:
        return None
    scale = 800.0 / ref_height
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class BiteFusionDetector:
    """结合 4 条独立视觉信号通道检测《星布谷地》鱼儿咬钩瞬间。"""

    def __init__(self, config: BiteConfig, project_root: Path | None = None, ref_height: int = 1080) -> None:
        self.config = config
        self._project_root = project_root
        self._ref_height = ref_height
        self._anchor_center: tuple[int, int] | None = None
        self._prev_gray: np.ndarray | None = None
        self._baseline_splash: float | None = None
        self._baseline_bobber_y: float | None = None
        self._warmup_frames = 0
        self._hit_streak = 0

    def reset(self, anchor_center: tuple[int, int] | None = None) -> None:
        """每次抛竿完成后重置基线与连续确认计数器。"""
        self._anchor_center = anchor_center
        self._prev_gray = None
        self._baseline_splash = None
        self._baseline_bobber_y = None
        self._warmup_frames = 0
        self._hit_streak = 0

    def _resolve_monitor_rect(self, frame: Frame) -> PixelRect:
        _, global_rect = crop_normalized(frame, self.config.roi)
        if self._anchor_center is None:
            return global_rect
        win_w = max(96, int(round(frame.width * self.config.local_window_ratio)))
        win_h = max(96, int(round(frame.height * self.config.local_window_ratio * 1.15)))
        return make_centered_rect(self._anchor_center, win_w, win_h, frame.width, frame.height)

    def _estimate_bobber_y(self, bgr: np.ndarray) -> tuple[float | None, tuple[int, int] | None]:
        """在浮漂监控窗内追踪高对比红色/亮白色浮漂质心。"""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # 常见浮漂具有红白高对比特征
        red1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([12, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([166, 120, 120]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(red1, red2)
        if cv2.countNonZero(mask) < 6:
            return None, None
        m = cv2.moments(mask, binaryImage=True)
        if m["m00"] <= 1e-5:
            return None, None
        cx = int(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        return cy, (cx, int(round(cy)))

    def detect_hook(self, frame: Frame) -> RecognitionResult:
        """锁定实机黄色鱼钩。侧视镜头的提示可能在画面两边，先筛色再做小范围模板匹配。"""
        result = RecognitionResult(hit=False, algorithm="HookBubble")
        tpl = _hook_template(resolve_project_path(self.config.indicator_template, self._project_root), self._ref_height)
        if tpl is None:
            return result
        crop, origin = crop_normalized(frame, self.config.indicator_roi)
        if crop.size == 0:
            return result
        scale = 800 / frame.height
        scaled = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = build_hsv_mask(scaled, [self.config.indicator_hsv])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        base_h, base_w = tpl.shape[:2]
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (24 <= w <= 68 and 24 <= h <= 72 and cv2.contourArea(contour) >= 460):
                continue
            x0, y0 = max(0, x-21), max(0, y-21)
            patch = scaled[y0:y+h+21, x0:x+w+21]
            # 先试原尺寸，再按黄色外框估计缩放。两次都须匹配中心的白色鱼钩。
            factor = .5*(w/base_w + h/base_h)
            sizes = [1.]
            if .68 <= factor <= 1.38 and abs(factor-1.) > .06 and abs(w/base_w-h/base_h) < .2:
                sizes.append(factor)
            for size in sizes:
                icon = tpl if size == 1. else cv2.resize(tpl, None, fx=size, fy=size)
                th, tw = icon.shape[:2]
                if patch.shape[0] < th or patch.shape[1] < tw:
                    continue
                _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED))
                if score >= .68 and score > result.score:
                    # 仅外圈相似会把其它金色圆标当作咬钩。单独核对中心鱼钩的明暗形状。
                    cx, cy = tw//2, th//2
                    r = min(tw, th)//4
                    symbol = icon[cy-r:cy+r, cx-r:cx+r]
                    inner = patch[dy+cy-r-3:dy+cy+r+3, dx+cx-r-3:dx+cx+r+3]
                    shape_score = cv2.matchTemplate(cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY),
                                                    cv2.cvtColor(symbol, cv2.COLOR_BGR2GRAY),
                                                    cv2.TM_CCOEFF_NORMED).max()
                    if shape_score < .58:
                        continue
                    result.score = float(score)
                    result.box = PixelRect(origin.x+round((x0+dx)/scale), origin.y+round((y0+dy)/scale),
                                           round(tw/scale), round(th/scale))
        if result.score >= 0.68 and result.box is not None:
            result.hit = True
            result.overlays = [OverlayBox(result.box, "HOOK", (10, 220, 255), 2)]
        return result

    def _detect_indicator(self, frame: Frame) -> float:
        """检测界面弹出的咬钩黄色鱼钩气泡（优先实机模板匹配，兼容高亮气泡色块）。"""
        tpl_score = 0.0
        if self.config.indicator_template:
            tpl_path = resolve_project_path(self.config.indicator_template, self._project_root)
            if tpl_path.exists():
                r = match_template(
                    frame,
                    tpl_path,
                    roi=self.config.indicator_roi,
                    threshold=0.66,
                    ref_height=self._ref_height,
                )
                if r.hit:
                    return max(0.88, r.score)
                tpl_score = r.score

        crop, _ = crop_normalized(frame, self.config.indicator_roi)
        if crop.size == 0:
            return tpl_score if tpl_score >= 0.66 else 0.0
        mask = build_hsv_mask(crop, [self.config.indicator_hsv])
        ratio = cv2.countNonZero(mask) / float(max(1, mask.shape[0] * mask.shape[1]))
        if ratio >= 0.008:
            return min(1.0, ratio / 0.022)
        return 0.0

    def update(self, frame: Frame) -> tuple[BiteSample, RecognitionResult]:
        rect = self._resolve_monitor_rect(frame)
        crop = frame.crop(rect)
        if crop.size == 0:
            sample = BiteSample(False, 0.0, 0.0, 0.0, 0.0, 0.0)
            return sample, RecognitionResult(hit=False, algorithm="BiteFusionDetector")

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # 归一化到固定小尺寸计算帧差，消除 2.5K/4K 高分屏下水波焦散噪声放大
        if gray.shape[1] > 180 or gray.shape[0] > 180:
            gray = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. 水花增量（高亮低饱和白色水花）
        splash_mask = build_hsv_mask(crop, [self.config.splash_hsv])
        splash_ratio = cv2.countNonZero(splash_mask) / float(max(1, splash_mask.shape[0] * splash_mask.shape[1]))

        # 2. 浮漂质心追踪
        bobber_y, local_center = self._estimate_bobber_y(crop)
        bobber_global = (rect.x + local_center[0], rect.y + local_center[1]) if local_center else None

        # 3. 帧间差分突变
        motion_val = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._prev_gray)
            # 取前 5% 最剧烈变化像素的均值，专注局部水花爆发而非全图微小噪声
            flat = diff.ravel()
            k = max(16, int(flat.size * 0.05))
            topk = np.partition(flat, -k)[-k:]
            motion_val = float(topk.mean())
        self._prev_gray = gray

        # 前 3 帧用于稳定水面静态基线，避免刚抛竿落水波纹误触发
        if self._warmup_frames < 3:
            self._warmup_frames += 1
            self._baseline_splash = (
                splash_ratio
                if self._baseline_splash is None
                else (self._baseline_splash * 0.5 + splash_ratio * 0.5)
            )
            if bobber_y is not None:
                self._baseline_bobber_y = (
                    bobber_y if self._baseline_bobber_y is None else (self._baseline_bobber_y * 0.5 + bobber_y * 0.5)
                )
            sample = BiteSample(False, 0.0, 0.0, 0.0, 0.0, 0.0, bobber_center=bobber_global)
            overlays = [OverlayBox(rect, "Bite Warmup", (180, 180, 180), 1)]
            return sample, RecognitionResult(hit=False, score=0.0, box=rect, algorithm="BiteFusionDetector", overlays=overlays)

        # 缓慢自适应基线（仅在平静帧更新）
        assert self._baseline_splash is not None
        splash_delta = max(0.0, splash_ratio - self._baseline_splash)
        splash_score = min(1.0, splash_delta / max(1e-4, self.config.splash_ratio_threshold))
        motion_score = min(1.0, motion_val / max(1.0, self.config.motion_threshold))

        bobber_drop_score = 0.0
        if bobber_y is not None and self._baseline_bobber_y is not None:
            drop_px = bobber_y - self._baseline_bobber_y
            if drop_px > 0:
                bobber_drop_score = min(1.0, drop_px / max(2.0, self.config.bobber_drop_px))
        elif self._baseline_bobber_y is not None and bobber_y is None and splash_score > 0.45:
            # 浮漂完全沉入水花下方消失
            bobber_drop_score = 0.85

        indicator_score = self._detect_indicator(frame)

        # 加权融合：任意强视觉组合或明确 UI 指示均可高置信触发
        fused = max(
            indicator_score * 0.95 + splash_score * 0.15,
            motion_score * 0.38 + splash_score * 0.37 + bobber_drop_score * 0.25,
            splash_score * 0.55 + bobber_drop_score * 0.45,
        )
        fused = min(1.0, fused)

        if fused < 0.25:
            self._baseline_splash = self._baseline_splash * 0.92 + splash_ratio * 0.08
            if bobber_y is not None:
                self._baseline_bobber_y = (
                    bobber_y if self._baseline_bobber_y is None else self._baseline_bobber_y * 0.92 + bobber_y * 0.08
                )

        if fused >= self.config.fused_threshold:
            self._hit_streak += 1
        else:
            self._hit_streak = max(0, self._hit_streak - 1)

        triggered = self._hit_streak >= self.config.confirm_frames

        sample = BiteSample(
            triggered=triggered,
            confidence=round(fused, 3),
            motion_score=round(motion_score, 3),
            splash_score=round(splash_score, 3),
            bobber_drop_score=round(bobber_drop_score, 3),
            indicator_score=round(indicator_score, 3),
            bobber_center=bobber_global,
            detail={"streak": self._hit_streak, "motion_val": round(motion_val, 1), "splash_delta": round(splash_delta, 4)},
        )

        color = (0, 80, 255) if triggered else (0, 210, 255)
        label = f"BITE! {fused:.2f}" if triggered else f"Wait {fused:.2f} ({self._hit_streak}/{self.config.confirm_frames})"
        overlays = [OverlayBox(rect, label, color, 3 if triggered else 1)]
        result = RecognitionResult(
            hit=triggered,
            score=fused,
            box=rect,
            algorithm="BiteFusionDetector",
            detail={"sample": sample},
            overlays=overlays,
        )
        return sample, result
