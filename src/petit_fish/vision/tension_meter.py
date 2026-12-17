"""红线张力实时视觉监测器（HSV 双红区间 + EMA 平滑 + 趋势外推预测）。"""

from __future__ import annotations

import cv2
import numpy as np

from petit_fish.core.config import TensionConfig
from petit_fish.core.types import Frame, OverlayBox, PixelRect, TensionSample, TensionZone
from petit_fish.vision.recognizers import build_hsv_mask
from petit_fish.vision.roi import crop_normalized


class RedLineTensionMeter:
    """高频提取《星布谷地》收线阶段的鱼线/张力条红线告警信号。"""

    def __init__(self, config: TensionConfig) -> None:
        self.config = config
        self._filtered: float = 0.0
        self._prev_ts: float | None = None
        self._zone: TensionZone = TensionZone.SAFE

    def reset(self) -> None:
        self._filtered = 0.0
        self._prev_ts = None
        self._zone = TensionZone.SAFE

    def sample(self, frame: Frame) -> tuple[TensionSample, list[OverlayBox]]:
        crop, offset = crop_normalized(frame, self.config.roi)
        if crop.size == 0:
            return (
                TensionSample(0.0, 0.0, 0.0, 0.0, TensionZone.SAFE, 0, offset),
                [OverlayBox(offset, "Tension ROI", (160, 160, 160), 1)],
            )

        mask = build_hsv_mask(crop, [self.config.red_hsv_low, self.config.red_hsv_high])
        # 轻微形态学开运算去除孤立像素噪点，同时保留细红线
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        red_pixels = int(cv2.countNonZero(mask))
        total_pixels = max(1, mask.shape[0] * mask.shape[1])
        pixel_ratio = red_pixels / float(total_pixels)
        normalized_raw = min(1.0, pixel_ratio / max(1e-5, self.config.full_scale_ratio))

        # 指数平滑 + 一阶上升速率预测，降低断线反应延迟
        prev_filtered = self._filtered
        if self._prev_ts is None:
            self._filtered = normalized_raw
            slope = 0.0
        else:
            dt = max(0.005, frame.timestamp - self._prev_ts)
            alpha = self.config.ema_alpha
            self._filtered = alpha * normalized_raw + (1.0 - alpha) * prev_filtered
            slope = (self._filtered - prev_filtered) / dt
        self._prev_ts = frame.timestamp

        predicted = max(0.0, min(1.0, self._filtered + max(0.0, slope) * self.config.prediction_horizon_sec))

        # 三区滞回状态切换（防止阈值边缘高频抖动）
        eff = max(self._filtered, predicted)
        if self._zone == TensionZone.DANGER:
            if self._filtered <= self.config.danger_exit:
                self._zone = TensionZone.WARNING if self._filtered >= self.config.warn_exit else TensionZone.SAFE
        elif self._zone == TensionZone.WARNING:
            if eff >= self.config.danger_enter:
                self._zone = TensionZone.DANGER
            elif self._filtered <= self.config.warn_exit:
                self._zone = TensionZone.SAFE
        else:
            if eff >= self.config.danger_enter:
                self._zone = TensionZone.DANGER
            elif eff >= self.config.warn_enter:
                self._zone = TensionZone.WARNING

        red_box: PixelRect | None = None
        if red_pixels >= 8:
            ys, xs = np.nonzero(mask)
            if xs.size > 0:
                red_box = PixelRect(
                    offset.x + int(xs.min()),
                    offset.y + int(ys.min()),
                    max(1, int(xs.max() - xs.min() + 1)),
                    max(1, int(ys.max() - ys.min() + 1)),
                )

        zone_colors = {
            TensionZone.SAFE: (80, 230, 100),
            TensionZone.WARNING: (0, 200, 255),
            TensionZone.DANGER: (40, 40, 255),
        }
        overlays = [
            OverlayBox(
                offset,
                f"Tension {self._filtered * 100:.0f}% (pred {predicted * 100:.0f}%) [{self._zone.value.upper()}]",
                zone_colors[self._zone],
                2 if self._zone != TensionZone.SAFE else 1,
            )
        ]
        if red_box is not None:
            overlays.append(OverlayBox(red_box, "RED LINE", (30, 30, 255), 2))

        sample = TensionSample(
            raw_ratio=round(normalized_raw, 4),
            filtered_tension=round(self._filtered, 4),
            predicted_tension=round(predicted, 4),
            slope=round(slope, 3),
            zone=self._zone,
            red_pixels=red_pixels,
            box=red_box,
        )
        return sample, overlays
