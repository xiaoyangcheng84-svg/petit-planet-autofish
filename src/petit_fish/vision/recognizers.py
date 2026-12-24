"""MAA 风格通用视觉识别器集合：DirectHit / TemplateMatch / ColorMatch / OCR / ONNX(YOLO)。"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from petit_fish.core.config import HSVRange
from petit_fish.core.types import Frame, OverlayBox, PixelRect, RecognitionResult
from petit_fish.vision.roi import crop_normalized, imread_unicode, scale_template_to_frame

logger = logging.getLogger("petit_fish.vision")


class TemplateCache:
    """线程安全的模板图片缓存。"""

    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray] = {}

    def get(self, path: str | Path) -> np.ndarray | None:
        key = str(Path(path).resolve())
        if key not in self._cache:
            img = imread_unicode(path)
            if img is None:
                return None
            self._cache[key] = img
        return self._cache[key]


_TEMPLATE_CACHE = TemplateCache()


def match_template(
    frame: Frame,
    template_path: str | Path,
    roi: list[float] | None = None,
    threshold: float = 0.75,
    ref_height: int = 1080,
) -> RecognitionResult:
    """模板匹配（自动分辨率缩放）。"""
    tpl = _TEMPLATE_CACHE.get(template_path)
    if tpl is None:
        return RecognitionResult(hit=False, algorithm="TemplateMatch", detail={"error": "template_not_found"})

    if roi is not None:
        crop, offset = crop_normalized(frame, roi)
    else:
        crop = frame.image
        offset = PixelRect(0, 0, frame.width, frame.height)

    scaled = scale_template_to_frame(tpl, frame.height, ref_height)
    if crop.shape[0] < scaled.shape[0] or crop.shape[1] < scaled.shape[1]:
        return RecognitionResult(hit=False, algorithm="TemplateMatch", detail={"error": "roi_smaller_than_template"})

    res = cv2.matchTemplate(crop, scaled, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    hit = float(max_val) >= threshold
    box = PixelRect(offset.x + max_loc[0], offset.y + max_loc[1], scaled.shape[1], scaled.shape[0])
    overlays = [OverlayBox(box, f"TPL {max_val:.2f}", (0, 220, 120))] if hit else []
    return RecognitionResult(
        hit=hit,
        score=float(max_val),
        box=box if hit else None,
        algorithm="TemplateMatch",
        detail={"threshold": threshold, "template": str(template_path)},
        overlays=overlays,
    )


def build_hsv_mask(bgr: np.ndarray, ranges: list[HSVRange]) -> np.ndarray:
    """将多个 HSV 阈值区间合并为单一二值掩码。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for r in ranges:
        lo = np.array(r.lower, dtype=np.uint8)
        hi = np.array(r.upper, dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    return mask


def match_color(
    frame: Frame,
    hsv_ranges: list[HSVRange],
    roi: list[float] | None = None,
    min_ratio: float = 0.01,
    min_pixels: int = 12,
) -> RecognitionResult:
    """颜色区间匹配（支持双区间联合，如红色 0..10 + 168..179）。"""
    if roi is not None:
        crop, offset = crop_normalized(frame, roi)
    else:
        crop = frame.image
        offset = PixelRect(0, 0, frame.width, frame.height)

    if crop.size == 0:
        return RecognitionResult(hit=False, algorithm="ColorMatch")

    mask = build_hsv_mask(crop, hsv_ranges)
    count = int(cv2.countNonZero(mask))
    total = max(1, mask.shape[0] * mask.shape[1])
    ratio = count / float(total)
    hit = count >= min_pixels and ratio >= min_ratio

    box: PixelRect | None = None
    overlays: list[OverlayBox] = []
    if hit:
        ys, xs = np.nonzero(mask)
        if xs.size > 0:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            box = PixelRect(offset.x + x1, offset.y + y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1))
            overlays.append(OverlayBox(box, f"CLR {ratio * 100:.1f}%", (255, 190, 0)))

    return RecognitionResult(
        hit=hit,
        score=ratio,
        box=box,
        algorithm="ColorMatch",
        detail={"pixels": count, "ratio": ratio},
        overlays=overlays,
    )


class LazyOCRRecognizer:
    """基于 RapidOCR (ONNX Runtime) 的懒加载中文/英文 OCR 识别器。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engine: Any = None
        self._failed = False

    def _ensure_loaded(self) -> bool:
        if self._engine is not None:
            return True
        if self._failed:
            return False
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
            logger.info("RapidOCR 引擎加载成功")
            return True
        except Exception as exc:
            logger.warning("RapidOCR 加载失败，将跳过 OCR 识别: %s", exc)
            self._failed = True
            return False

    def recognize(
        self,
        frame: Frame,
        expected_keywords: list[str],
        roi: list[float] | None = None,
    ) -> RecognitionResult:

        if roi is not None:
            crop, offset = crop_normalized(frame, roi)
        else:
            crop = frame.image
            offset = PixelRect(0, 0, frame.width, frame.height)

        if crop.size == 0:
            return RecognitionResult(hit=False, algorithm="OCR")

        with self._lock:
            if not self._ensure_loaded():
                return RecognitionResult(hit=False, algorithm="OCR", detail={"available": False})
            results, _ = self._engine(crop)
        if not results:
            return RecognitionResult(hit=False, algorithm="OCR", detail={"texts": []})

        kws = [k.lower() for k in expected_keywords if k]
        matched_texts: list[str] = []
        best_score = 0.0
        best_box: PixelRect | None = None
        overlays: list[OverlayBox] = []

        for item in results:
            poly, text, conf = item[0], str(item[1]), float(item[2])
            text_l = text.lower()
            if not kws or any(k in text_l for k in kws):
                matched_texts.append(text)
                xs = [int(p[0]) for p in poly]
                ys = [int(p[1]) for p in poly]
                box = PixelRect(
                    offset.x + min(xs),
                    offset.y + min(ys),
                    max(1, max(xs) - min(xs)),
                    max(1, max(ys) - min(ys)),
                )
                overlays.append(OverlayBox(box, f"OCR:{text[:10]}", (255, 160, 80)))
                if conf > best_score:
                    best_score = conf
                    best_box = box

        return RecognitionResult(
            hit=bool(matched_texts),
            score=best_score,
            box=best_box,
            algorithm="OCR",
            detail={"matched_texts": matched_texts},
            overlays=overlays,
        )


# 进程只保留一个惰性识别器，切换任务不重载三套 ONNX 会话。
shared_ocr = LazyOCRRecognizer()


class ONNXYOLODetector:
    """通用 YOLOv8 / YOLO11 ONNX 推理封装（参考 BetterGI ONNX Runtime 架构）。"""

    def __init__(self, model_path: str | Path, conf_threshold: float = 0.35, iou_threshold: float = 0.45) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        providers = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        chosen = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=chosen)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 640
        logger.info("已加载 ONNX 模型 %s (providers=%s, size=%dx%d)", self.model_path.name, chosen, self.input_w, self.input_h)

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        pad_x = (self.input_w - nw) // 2
        pad_y = (self.input_h - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def detect(self, bgr: np.ndarray) -> list[tuple[PixelRect, int, float]]:
        """返回 [(PixelRect, class_id, confidence), ...]。"""
        if bgr.size == 0:
            return []
        lb, scale, pad_x, pad_y = self._letterbox(bgr)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        pred = np.squeeze(outputs[0], axis=0)
        if pred.ndim != 2:
            return []
        # YOLOv8/11 常见输出形状为 [4 + num_classes, num_anchors]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        if pred.shape[1] < 5:
            return []

        boxes_xywh = pred[:, :4]
        class_scores = pred[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(pred)), class_ids]

        keep_mask = confs >= self.conf_threshold
        if not np.any(keep_mask):
            return []

        boxes_xywh = boxes_xywh[keep_mask]
        class_ids = class_ids[keep_mask]
        confs = confs[keep_mask]

        h, w = bgr.shape[:2]
        nms_boxes: list[list[int]] = []
        nms_scores: list[float] = []
        nms_classes: list[int] = []

        for (cx, cy, bw, bh), cid, conf in zip(boxes_xywh, class_ids, confs):
            x1 = int(round((cx - bw / 2.0 - pad_x) / scale))
            y1 = int(round((cy - bh / 2.0 - pad_y) / scale))
            rw = int(round(bw / scale))
            rh = int(round(bh / scale))
            rect = PixelRect(x1, y1, rw, rh).clamp(w, h)
            if rect.w >= 4 and rect.h >= 4:
                nms_boxes.append([rect.x, rect.y, rect.w, rect.h])
                nms_scores.append(float(conf))
                nms_classes.append(int(cid))

        if not nms_boxes:
            return []

        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, self.conf_threshold, self.iou_threshold)
        results: list[tuple[PixelRect, int, float]] = []
        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                bx, by, bw, bh = nms_boxes[int(idx)]
                results.append((PixelRect(bx, by, bw, bh), nms_classes[int(idx)], nms_scores[int(idx)]))
        return results
