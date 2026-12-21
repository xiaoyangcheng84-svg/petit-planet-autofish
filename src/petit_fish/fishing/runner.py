"""钓鱼会话总控：统一串联配置、平台采集与输入、MAA Pipeline、全局热键与仿真模式。"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any

from petit_fish.core.config import AppConfig, get_project_root, resolve_project_path
from petit_fish.core.events import EventBus
from petit_fish.core.logger import DebugFrameArchiver, setup_logging
from petit_fish.core.types import POND_MODES, FishingMode
from petit_fish.fishing.actions import FishingContext, build_fishing_registry
from petit_fish.pipeline.engine import PipelineEngine
from petit_fish.pipeline.schema import PipelineSpec
from petit_fish.platform.capture import BaseCapture, ReplayCapture, create_capture
from petit_fish.platform.dpi import enable_dpi_awareness
from petit_fish.platform.hotkeys import GlobalHotkeyManager
from petit_fish.platform.input_ctrl import BaseInputController, MockInputController, SendInputController, create_input_controller
from petit_fish.platform.window import WindowManager

logger = logging.getLogger("petit_fish.runner")


class FishingSessionRunner:
    """面向 GUI 与 CLI 的统一自动钓鱼会话管理器。"""

    def __init__(
        self,
        config: AppConfig,
        event_bus: EventBus | None = None,
        project_root: Path | None = None,
        custom_capture: BaseCapture | None = None,
        custom_input: BaseInputController | None = None,
        explicit_hwnd: int | None = None,
        enable_hotkeys: bool = True,
    ) -> None:
        enable_dpi_awareness()
        self.config = config
        self.project_root = project_root or get_project_root()
        self.event_bus = event_bus or EventBus()
        self._explicit_hwnd = explicit_hwnd
        self._enable_hotkeys = enable_hotkeys

        log_dir = resolve_project_path(config.debug.log_dir, self.project_root)
        setup_logging(
            log_dir,
            level=config.debug.log_level,
            event_bus=self.event_bus,
            auto_cleanup=config.debug.auto_cleanup,
            max_error_files=config.debug.max_error_files,
            max_snapshot_files=config.debug.max_snapshot_files,
            max_log_days=config.debug.max_log_days,
            max_archive_mb=config.debug.max_archive_mb,
        )
        self.archiver = DebugFrameArchiver(
            log_dir,
            save_error=config.debug.save_error_frames,
            save_hit=config.debug.save_hit_frames,
            auto_cleanup=config.debug.auto_cleanup,
            max_error_files=config.debug.max_error_files,
            max_snapshot_files=config.debug.max_snapshot_files,
            max_archive_mb=config.debug.max_archive_mb,
        )

        self.window_manager = WindowManager(config.window)
        self.capture = custom_capture or create_capture(config.capture, self.window_manager, explicit_hwnd=explicit_hwnd)
        self.input_ctrl = custom_input or create_input_controller(
            config.input,
            self.window_manager,
            self.capture.get_client_rect,
            explicit_hwnd=explicit_hwnd,
        )

        # 按模式决定 Pipeline 路径
        mode_defaults = {
            FishingMode.FIXED: "assets/pipelines/fishing_fixed.json",
            FishingMode.PATROL: "assets/pipelines/fishing_patrol.json",
            FishingMode.FARM: "assets/pipelines/fishing_route.json",
            FishingMode.LINE: "assets/pipelines/fishing_route.json",
            FishingMode.ROUTE: "assets/pipelines/fishing_route.json",
            FishingMode.NAV_ONLY: "assets/pipelines/auto_navigate.json",
        }
        pipeline_rel = config.pipeline_path
        if pipeline_rel in mode_defaults.values():
            pipeline_rel = mode_defaults.get(config.mode, pipeline_rel)
        pipeline_path = resolve_project_path(pipeline_rel, self.project_root)
        self.pipeline_spec = PipelineSpec.from_file(pipeline_path)
        if config.mode in POND_MODES and pipeline_rel == mode_defaults[config.mode]:
            # 渔场恢复动作已逐帧复核收竿，迟到的咬钩应立刻回到接管节点。
            self.pipeline_spec.nodes["RecoverRecast"].post_delay_ms = 0

        self.registry = build_fishing_registry()
        self.context = FishingContext(
            config=config,
            capture=self.capture,
            input_ctrl=self.input_ctrl,
            event_bus=self.event_bus,
            archiver=self.archiver,
            project_root=self.project_root,
        )
        self.engine = PipelineEngine(
            spec=self.pipeline_spec,
            registry=self.registry,
            context=self.context,
            project_root=self.project_root,
        )

        if isinstance(self.input_ctrl, SendInputController):
            self.input_ctrl.inhibited = lambda: self.engine.is_paused or self.engine.is_stopped
            self.context.focus_guard = self.input_ctrl.focus_ready

        self._thread: threading.Thread | None = None
        self._hotkeys: GlobalHotkeyManager | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def prepare_hotkeys(self) -> None:
        """实机开始前等候 Windows 确认暂停和停止键，避免被另一会话接收。"""
        if not self._enable_hotkeys or self._hotkeys is not None:
            return
        self._hotkeys = GlobalHotkeyManager()
        pause = self._hotkeys.register(self.config.hotkeys.toggle_run, self.toggle_pause)
        stop = self._hotkeys.register(self.config.hotkeys.emergency_stop, self.emergency_stop)
        self._hotkeys.register(self.config.hotkeys.capture_snapshot, self.capture_snapshot)
        active = self._hotkeys.start()
        required = {pause: self.config.hotkeys.toggle_run, stop: self.config.hotkeys.emergency_stop}
        failed = [key for index, key in required.items() if index not in active]
        if self.context.is_live and failed:
            self._hotkeys.stop()
            self._hotkeys = None
            self.capture.close()
            raise RuntimeError(f"无法使用 {'、'.join(failed)}，本次没有启动。\n"
                               "请在其他钓鱼窗口中点击「停止」并退出旧版，再回来开始。"
                               "暂停中的窗口也会占用快捷键。")

    def start(self, blocking: bool = False) -> None:
        if self.is_running:
            return
        self.prepare_hotkeys()
        if blocking:
            try:
                self.engine.run()
            finally:
                self._cleanup()
            return
        self._thread = threading.Thread(target=self._run_worker, name="FishingPipelineThread", daemon=True)
        self._thread.start()

    def _run_worker(self) -> None:
        try:
            self.engine.run()
        except Exception as exc:
            logger.exception("钓鱼引擎发生未捕获异常: %s", exc)
            self.event_bus.publish("error", message=str(exc))
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        if self._hotkeys is not None:
            self._hotkeys.stop()
            self._hotkeys = None
        self.input_ctrl.release_all()
        self.capture.close()
        self.event_bus.publish("session_ended", **self.context.stats.snapshot())

    def toggle_pause(self) -> None:
        if self.engine.is_paused:
            logger.info("热键触发：恢复钓鱼运行")
            self.context.coastline_navigator.reset_sea_search()
            self.engine.resume()
        else:
            logger.info("热键触发：暂停钓鱼运行")
            self.engine.pause()

    def emergency_stop(self) -> None:
        # 热键回调不能 join 工作线程，工作线程退出时也会等待热键线程。
        self.engine.stop()
        self.input_ctrl.release_all()

    def stop(self) -> None:
        logger.info("收到停止信号，正在安全终止钓鱼会话...")
        self.engine.stop()
        self.input_ctrl.release_all()
        if self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.5)
            self._thread = None

    def capture_snapshot(self) -> Path | None:
        frame = self.capture.grab()
        if frame is None:
            logger.warning("抓图失败：当前未能获取有效画面")
            return None
        path = self.archiver.save_snapshot("manual", frame.image)
        logger.info("已保存校准截图至: %s", path)
        self.event_bus.publish("snapshot_saved", path=str(path))
        return path


def create_simulator_runner(
    config: AppConfig,
    simulator: Any,
    event_bus: EventBus | None = None,
    project_root: Path | None = None,
    enable_hotkeys: bool = False,
) -> FishingSessionRunner:
    """构建绑定本地钓鱼/寻路仿真器的会话，用于离线 Demo 演示与自动化闭环测试。"""
    # 仿真器画的是固定配色的结算卡。逐帧 OCR 会阻塞收线计时，导致漏记仿真渔获。
    # 只修改本次仿真用的副本，实机沿用用户的文字识别设置。
    config = config.model_copy(update={"settle": config.settle.model_copy(update={"enable_ocr": False})})
    cap = ReplayCapture(simulator.render_frame)
    inp = MockInputController(
        config=config.input.model_copy(update={"backend": "mock", "humanize": False}),
        on_event=simulator.handle_input,
    )
    runner = FishingSessionRunner(
        config=config,
        event_bus=event_bus,
        project_root=project_root,
        custom_capture=cap,
        custom_input=inp,
        enable_hotkeys=enable_hotkeys,
    )
    if hasattr(simulator, "world_map") and simulator.world_map is not None:
        runner.context.localizer.set_map_image(simulator.world_map)
    return runner
