"""MAA 风格 Pipeline 执行调度引擎（候选集识别、超时降级、暂停/急停与 Trace 推送）。"""

from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path
import threading
import time
from typing import Any

from petit_fish.core.config import resolve_project_path
from petit_fish.core.types import Frame, OverlayBox, RecognitionResult
from petit_fish.pipeline.registry import ComponentRegistry
from petit_fish.pipeline.schema import PipelineNode, PipelineSpec
from petit_fish.vision.recognizers import shared_ocr, match_color, match_template

logger = logging.getLogger("petit_fish.pipeline")


class PipelineEngine:
    """驱动声明式 Pipeline JSON 任务流的核心 FSM 引擎。"""

    def __init__(
        self,
        spec: PipelineSpec,
        registry: ComponentRegistry,
        context: Any,
        project_root: Path | None = None,
    ) -> None:
        self.spec = spec
        self.registry = registry
        self.context = context
        self._project_root = project_root
        self._ocr = shared_ocr
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_serial = 0
        self._hit_counts: dict[str, int] = defaultdict(int)
        self.current_node: str = spec.entry
        self._error_log: dict[str, tuple[float, int]] = {}

    def _report_failure(self, name, fallback):
        now = time.monotonic()
        until, suppressed = self._error_log.get(name, (0., 0))
        if now < until:
            self._error_log[name] = until, suppressed + 1
            return
        logger.warning("节点动作失败: %s，跳转 on_error=%s suppressed=%d", name, fallback, suppressed)
        self._error_log[name] = now + 30., 0

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def pause(self) -> None:
        self._pause_serial += 1
        self._pause_event.set()
        self.context.input.release_all()
        self.context.stats.current_state = "PAUSED"
        self.context.publish_state()

    def resume(self) -> None:
        self._pause_event.clear()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def wait_interruptible(self, seconds: float) -> bool:
        """可中断睡眠；若收到停止信号立即返回 False。"""
        deadline = time.perf_counter() + max(0.0, seconds)
        while time.perf_counter() < deadline:
            if self._stop_event.is_set():
                return False
            if self.context.is_live and self.is_paused:
                return False
            while self._pause_event.is_set() and not self._stop_event.is_set():
                time.sleep(0.04)
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            time.sleep(min(0.025, rem))
        return not self._stop_event.is_set()

    def _run_recognition(self, node: PipelineNode, frame: Frame) -> RecognitionResult:
        if node.recognition == "DirectHit":
            return RecognitionResult(hit=True, score=1.0, algorithm="DirectHit")
        if node.recognition == "TemplateMatch":
            tpl = resolve_project_path(node.template, self._project_root)
            return match_template(
                frame,
                tpl,
                roi=node.roi,
                threshold=node.threshold,
                ref_height=self.context.config.capture.reference_height,
            )
        if node.recognition == "ColorMatch":
            return match_color(frame, node.hsv_ranges, roi=node.roi, min_ratio=node.min_ratio)
        if node.recognition == "OCR":
            return self._ocr.recognize(frame, node.expected, roi=node.roi)
        if node.recognition == "Custom":
            impl = self.registry.get_recognition(node.custom_recognition)
            return impl.analyze(self.context, frame, node.custom_recognition_param)
        return RecognitionResult(hit=False, algorithm="Unknown")

    def _run_action(self, node: PipelineNode, reco: RecognitionResult) -> bool:
        if node.pre_delay_ms > 0 and not self.wait_interruptible(node.pre_delay_ms / 1000.0):
            return False

        ok = True
        if node.action == "DoNothing":
            ok = True
        elif node.action == "Click":
            cx, cy = reco.box.center if reco.box is not None else (None, None)
            self.context.input.click(node.click_button, cx=cx, cy=cy)
        elif node.action == "KeyPress":
            self.context.input.press_action(node.target_key)
        elif node.action == "Custom":
            impl = self.registry.get_action(node.custom_action)
            ok = bool(impl.run(self.context, reco, node.custom_action_param))

        if ok and node.post_delay_ms > 0:
            self.wait_interruptible(node.post_delay_ms / 1000.0)
        return ok

    def _reached_session_limits(self) -> bool:
        cfg = self.context.config
        if cfg.max_catches > 0 and self.context.stats.catches >= cfg.max_catches:
            logger.info("已达到目标渔获上限 (%d 条)，自动结束挂机", cfg.max_catches)
            return True
        if cfg.max_duration_min > 0 and self.context.stats.elapsed_seconds >= cfg.max_duration_min * 60:
            logger.info("已达到最大运行时长 (%d 分钟)，自动结束挂机", cfg.max_duration_min)
            return True
        return False

    def run(self) -> None:
        """主循环：持续流转 Pipeline 节点直到收到停止信号或达成上限。"""
        self.context.bind_engine(self)
        handle_overlay = getattr(self.context, "handle_overlay", None)

        candidates = [self.spec.entry]
        logger.info("Pipeline [%s] 启动，入口节点: %s", self.spec.name, self.spec.entry)

        try:
            while not self._stop_event.is_set() and candidates:
                if self._reached_session_limits():
                    break

                while self._pause_event.is_set() and not self._stop_event.is_set():
                    time.sleep(0.05)
                if self._stop_event.is_set():
                    break

                serial = self._pause_serial
                # 计算当前候选集的超时与采样节流
                node_objs = [self.spec.nodes[name] for name in candidates]
                # 优先取主节点（通常是最后一个或超时最大的节点）的超时窗口
                timeout_sec = max((n.timeout_ms for n in node_objs), default=5000) / 1000.0
                if candidates == ["WaitForBite"]:
                    timeout_sec = self.context.config.bite.max_wait_sec
                rate_limit_sec = min((n.rate_limit_ms for n in node_objs), default=60) / 1000.0
                deadline = time.perf_counter() + timeout_sec

                matched_name: str | None = None
                matched_reco: RecognitionResult | None = None
                last_frame: Frame | None = None
                overlay_handled = False

                self.context.stats.current_state = "/".join(candidates)
                self.context.publish_state()

                while not self._stop_event.is_set():
                    if self.context.is_live and serial != self._pause_serial:
                        break
                    while self._pause_event.is_set() and not self._stop_event.is_set():
                        time.sleep(0.05)
                    if self._stop_event.is_set():
                        break

                    loop_t0 = time.perf_counter()
                    frame = self.context.grab_frame()
                    if frame is None:
                        if not self.wait_interruptible(0.15):
                            break
                        if time.perf_counter() >= deadline:
                            break
                        continue

                    if self.context.is_live and handle_overlay and handle_overlay(frame) is True:
                        overlay_handled = True
                        break
                    last_frame = frame
                    combined_overlays: list[OverlayBox] = []

                    for cname, cnode in zip(candidates, node_objs):
                        if cnode.max_hit > 0 and self._hit_counts[cname] >= cnode.max_hit:
                            continue
                        reco = self._run_recognition(cnode, frame)
                        if reco.overlays:
                            combined_overlays.extend(reco.overlays)
                        if reco.hit:
                            matched_name = cname
                            matched_reco = reco
                            break

                    self.context.publish_preview(frame, combined_overlays, stage=matched_name or candidates[-1])

                    if matched_name is not None:
                        break
                    if time.perf_counter() >= deadline:
                        break

                    spent = time.perf_counter() - loop_t0
                    sleep_for = max(0.005, rate_limit_sec - spent)
                    if not self.wait_interruptible(sleep_for):
                        break

                if self._stop_event.is_set():
                    break

                if self.context.is_live and (overlay_handled or serial != self._pause_serial):
                    self.context.patrol_lock = None
                    candidates = [self.spec.entry]
                    continue

                if matched_name is not None and matched_reco is not None:
                    node = self.spec.nodes[matched_name]
                    self.current_node = matched_name
                    self._hit_counts[matched_name] += 1
                    self.context.stats.current_state = matched_name
                    self.context.publish_state()
                    logger.debug("节点命中: %s (algo=%s, score=%.3f)", matched_name, matched_reco.algorithm, matched_reco.score)

                    if last_frame is not None:
                        self.context.archiver.archive_hit(matched_name, last_frame.image)

                    active_spec = self.spec
                    self.context.failure_reason = ""
                    ok = self._run_action(node, matched_reco)
                    if self.is_stopped:
                        break
                    if self.spec is not active_spec:
                        # 动作切换了巡钓模式。不能将旧管线的下一节点带进新管线。
                        self._hit_counts.clear()
                        candidates = [self.spec.entry]
                        continue
                    if self.context.is_live and serial != self._pause_serial:
                        self.context.patrol_lock = None
                        candidates = [self.spec.entry]
                        continue
                    if ok:
                        candidates = list(node.next)
                    else:
                        self._report_failure(matched_name, node.on_error)
                        self.context.stats.errors += 1
                        if last_frame is not None:
                            current = getattr(self.context, "last_frame", None)
                            image = current.image if isinstance(current, Frame) else last_frame.image
                            tag = self.context.failure_reason or "action_fail"
                            self.context.archiver.archive_error(f"{matched_name}_{tag}", image)
                        candidates = list(node.on_error) if node.on_error else list(node.next)
                else:
                    # 整个候选集超时：寻找第一个配置了 on_error 的节点进行容错流转
                    fallback: list[str] = []
                    timeout_tag = "_".join(candidates)
                    for cname in reversed(candidates):
                        if self.spec.nodes[cname].on_error:
                            fallback = list(self.spec.nodes[cname].on_error)
                            timeout_tag = cname
                            break
                    quiet_timeout = timeout_tag in ("ScanFishShadow", "HookOnlyWait")
                    log_timeout = logger.debug if quiet_timeout else logger.info
                    log_timeout("等待节点超时 [%s] -> 跳转容错流转 %s", timeout_tag, fallback or [self.spec.entry])
                    if last_frame is not None and not quiet_timeout:
                        self.context.archiver.archive_error(f"{timeout_tag}_timeout", last_frame.image)
                    candidates = fallback if fallback else [self.spec.entry]
        finally:
            self.context.input.release_all()
            self.context.stats.current_state = "STOPPED"
            self.context.publish_state()
            logger.info("Pipeline [%s] 已安全停止并释放全部输入按键", self.spec.name)
