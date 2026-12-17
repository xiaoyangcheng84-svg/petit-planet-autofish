"""ROI 坐标换算、中文路径图像读写、自适应分辨率模板缩放与调试可视化绘制。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from petit_fish.core.types import Frame, NormalizedROI, OverlayBox, PixelRect


def imread_unicode(path: str | Path) -> np.ndarray | None:
    """兼容 Windows 中文路径的 OpenCV 读图函数。"""
    p = Path(path)
    if not p.exists():
        return None
    raw = np.fromfile(str(p), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    """兼容 Windows 中文路径的 OpenCV 写图函数。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix or ".png"
    ok, buf = cv2.imencode(suffix, image)
    if not ok:
        return False
    p.write_bytes(buf.tobytes())
    return True


def scale_template_to_frame(
    template: np.ndarray,
    frame_h: int,
    ref_h: int = 1080,
) -> np.ndarray:
    """将按基准分辨率截取的模板按当前画面高度自适应缩放（参考 BGI 分辨率适配）。"""
    if frame_h <= 0 or ref_h <= 0 or abs(frame_h - ref_h) <= 2:
        return template
    scale = frame_h / float(ref_h)
    new_w = max(4, int(round(template.shape[1] * scale)))
    new_h = max(4, int(round(template.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(template, (new_w, new_h), interpolation=interp)


def crop_normalized(frame: Frame, roi_list: list[float] | NormalizedROI) -> tuple[np.ndarray, PixelRect]:
    roi = roi_list if isinstance(roi_list, NormalizedROI) else NormalizedROI(*roi_list)
    return frame.crop_norm(roi)


def make_centered_rect(center: tuple[int, int], box_w: int, box_h: int, frame_w: int, frame_h: int) -> PixelRect:
    x = int(center[0] - box_w // 2)
    y = int(center[1] - box_h // 2)
    return PixelRect(x, y, box_w, box_h).clamp(frame_w, frame_h)


def render_overlays(
    image: np.ndarray,
    overlays: Iterable[OverlayBox],
    hud_lines: list[str] | None = None,
) -> np.ndarray:
    """在图像副本上绘制识别框、标签与 HUD 遥测状态栏。"""
    canvas = image.copy()
    for item in overlays:
        r = item.rect
        cv2.rectangle(canvas, (r.x, r.y), (r.x2, r.y2), item.color_bgr, item.thickness)
        if item.label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.52
            thickness = 1
            (tw, th), _ = cv2.getTextSize(item.label, font, scale, thickness)
            ly = max(th + 6, r.y - 4)
            cv2.rectangle(canvas, (r.x, ly - th - 6), (r.x + tw + 8, ly + 2), item.color_bgr, -1)
            cv2.putText(canvas, item.label, (r.x + 4, ly - 2), font, scale, (15, 15, 15), thickness, cv2.LINE_AA)

    if hud_lines:
        pad = 8
        line_h = 22
        box_h = pad * 2 + line_h * len(hud_lines)
        box_w = min(canvas.shape[1] - 16, 440)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (8, 8), (8 + box_w, 8 + box_h), (70, 195, 255), 1)
        for idx, line in enumerate(hud_lines):
            cv2.putText(
                canvas,
                line,
                (16, 8 + pad + (idx + 1) * line_h - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )
    return canvas
