"""《星布谷地》自动钓鱼自定义识别器与自定义动作实现（挂载到 MAA Pipeline）。"""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

from petit_fish.core.config import AppConfig, resolve_project_path
from petit_fish.core.events import EventBus
from petit_fish.core.logger import DebugFrameArchiver
from petit_fish.core.types import (
    POND_MODES,
    FishShadowCandidate,
    FishingMode,
    FishingStats,
    Frame,
    OverlayBox,
    PixelRect,
    RecognitionResult,
    ReelCommand,
)
from petit_fish.fishing import live
from petit_fish.fishing.daily_reward import DailyReward
from petit_fish.fishing.friend_summary import FriendSummaryHandler
from petit_fish.fishing.food import (
    FoodRecovery, can_eat, cancel_extra_food, eat_food, food_hud, handle_exhausted,
)
from petit_fish.fishing.new_fish_dialog import NewFishDialog
from petit_fish.vision.fishing_hud import Hud, cast_bite_button, classify_hud, low_stamina_hud
from petit_fish.fishing.tension_controller import TensionReelController
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.navigation.localizer import UnifiedLocalizer
from petit_fish.navigation.navigator import AutoNavigator
from petit_fish.navigation.schema import NavigationRoute
from petit_fish.navigation.river import RiverDriver
from petit_fish.navigation.farm import FarmPatrol
from petit_fish.navigation.white_line import LinePatrol
from petit_fish.pipeline.registry import ComponentRegistry, CustomAction, CustomRecognition
from petit_fish.platform.capture import BaseCapture
from petit_fish.platform.input_ctrl import BaseInputController
from petit_fish.vision.bite_detector import BiteFusionDetector
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.recognizers import shared_ocr, build_hsv_mask, match_color, match_template
from petit_fish.vision.roi import crop_normalized, render_overlays
from petit_fish.vision.tension_meter import RedLineTensionMeter

logger = logging.getLogger("petit_fish.actions")


def _refresh_idle_timers():
    """仅刷新本次空闲计时，退出、暂停或失焦后无需恢复电源方案。"""
    if sys.platform == "win32":
        import ctypes
        # ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED，不设置持续标志。
        try:
            return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x00000003))
        except (AttributeError, OSError):
            return False
    return True


class FishingContext:
    """贯穿单次钓鱼会话的共享上下文。"""

    def __init__(
        self,
        config: AppConfig,
        capture: BaseCapture,
        input_ctrl: BaseInputController,
        event_bus: EventBus,
        archiver: DebugFrameArchiver,
        project_root: Path | None = None,
    ) -> None:
        self.config = config
        self.capture = capture
        self.input = input_ctrl
        self.is_live = input_ctrl.config.backend != "mock"
        self.focus_guard = None
        self._preview_at = 0.
        self._next_idle_refresh = 0.
        self._preview_stage = ""
        self.event_bus = event_bus
        self.archiver = archiver
        self.project_root = project_root
        self.stats = FishingStats()
        self.engine: Any = None

        # 视觉检测子系统
        self.fish_detector = FishShadowDetector(config.fish_shadow, project_root=project_root)
        if self.is_live and config.debug.collect_samples:
            self.fish_detector.sample_hook = self.collect_sample
        self.failure_reason = ""
        self.bite_detector = BiteFusionDetector(
            config.bite,
            project_root=project_root,
            ref_height=config.capture.reference_height,
        )
        self.tension_meter = RedLineTensionMeter(config.tension)
        self.tension_controller = TensionReelController(config.tension)
        self.ocr = shared_ocr
        self.daily_reward = DailyReward()
        self.new_fish_dialog = NewFishDialog()
        self.friend_summary = FriendSummaryHandler()

        # 自动寻路子系统（小地图定位 + 路线引擎 + 纯视觉海岸线巡航）
        self.localizer = UnifiedLocalizer(config.navigation, project_root=project_root)
        self.navigator: AutoNavigator | None = None
        self.river: RiverDriver | FarmPatrol | None = None
        self._init_navigator()
        self.coastline_navigator = CoastlineVisualNavigator(self, direction=config.patrol.direction)

        # 运行期瞬态记忆
        self.target_fish: FishShadowCandidate | None = None
        self.patrol_lock: tuple[float, FishShadowCandidate] | None = None
        self.last_cast_point: tuple[int, int] | None = None
        self.last_frame: Frame | None = None
        self.cast_failures = 0
        self.character_facing: str = "unknown"
        self.skip_fish_until: float = 0.0
        self.last_eat_time: float = 0.0
        self.eat_backoff_until: float = 0.0
        self.food_cancel_until: float = 0.0
        self.food_recovery = FoodRecovery()
        self.patrol_step_idx: int = 0
        self.last_reel_outcome: str = "unknown"
        self.recent_reel_lost_hud_at: float = 0.0
        self.recent_reel_was_gold: bool = False

    def collect_sample(self, frame, tag):
        if (self.is_live and self.config.debug.collect_samples and not self.is_stopped()
                and not (self.engine and self.engine.is_paused) and self.archiver.sample_due(tag)
                and classify_hud(frame) == Hud.READY):
            self.archiver.offer_sample(frame.image, tag, self.config.debug.sample_interval_sec)

    def _init_navigator(self) -> None:
        if self.config.mode in POND_MODES:
            if self.is_live:
                self.river = LinePatrol(self) if self.config.mode == FishingMode.LINE else FarmPatrol(self)
            return
        route_path = resolve_project_path(self.config.navigation.route_path, self.project_root)
        live_route = self.is_live and self.config.mode in (FishingMode.ROUTE, FishingMode.NAV_ONLY)
        if not route_path.exists():
            if live_route:
                raise ValueError("所选路线文件不存在，请重新选择。")
            return
        try:
            route = NavigationRoute.from_file(route_path)
            if route.info.river and live_route:
                self.river = RiverDriver(self, route)
            if route.info.map_image and not self.localizer.map_localizer.has_map:
                from petit_fish.vision.roi import imread_unicode

                mp = resolve_project_path(route.info.map_image, self.project_root)
                if mp.exists():
                    img = imread_unicode(mp)
                    if img is not None:
                        self.localizer.set_map_image(img)
            self.navigator = AutoNavigator(route, self.localizer, self)
            self.stats.current_route = route.name
        except Exception as exc:
            if live_route:
                raise ValueError(f"路线加载失败，{exc}") from exc
            logger.warning("加载寻路路线失败 (%s): %s", route_path, exc)

    def bind_engine(self, engine: Any) -> None:
        self.engine = engine

    def is_stopped(self) -> bool:
        return bool(self.engine is not None and self.engine.is_stopped)

    def wait_interruptible(self, seconds: float) -> bool:
        if self.engine is not None:
            return bool(self.engine.wait_interruptible(seconds))
        time.sleep(max(0.0, seconds))
        return True

    def grab_frame(self) -> Frame | None:
        if self.focus_guard is not None and not self.focus_guard():
            if not self.is_stopped() and self.engine and not self.engine.is_paused:
                logger.warning("游戏未在前台，已暂停并释放按键。切回游戏后按 F9 恢复")
                self.engine.pause()
            return None
        frame = self.capture.grab()
        if frame is not None:
            self.last_frame = frame
            if (self.is_live and self.engine is not None
                    and not self.engine.is_paused and not self.is_stopped()
                    and time.monotonic() >= self._next_idle_refresh):
                if _refresh_idle_timers():
                    self._next_idle_refresh = time.monotonic()+30.
                else:
                    self._next_idle_refresh = float("inf")
                    logger.warning("未能刷新系统空闲计时，请检查自动睡眠设置")
        elif self.is_live:
            self.input.release_all()
            self.last_frame = None
        return frame

    def handle_overlay(self, frame: Frame) -> bool:
        if cancel_extra_food(self, frame):
            return True
        if self.daily_reward.handle(self, frame):
            return True
        if self.friend_summary.handle(self, frame):
            return True
        return self.new_fish_dialog.handle(self, frame)

    def publish_state(self) -> None:
        self.event_bus.publish("stats", **self.stats.snapshot())

    def publish_preview(self, frame: Frame, overlays: list[OverlayBox], stage: str = "") -> None:
        now = time.perf_counter()
        if self.is_live and now-self._preview_at < .14 and self._preview_stage == stage:
            return
        self._preview_at = now
        self._preview_stage = stage
        hud = [
            f"State: {stage or self.stats.current_state} | Profile: {self.config.profile}",
            f"Catches: {self.stats.catches} (Gold: {self.stats.gold_catches}) | Spots: {self.stats.spots_visited} | WP: {self.stats.waypoints_reached}",
            f"Pos: ({self.stats.player_pos[0]:.0f},{self.stats.player_pos[1]:.0f}) Yaw: {self.stats.player_yaw:.0f} | Tension: {self.stats.last_tension * 100:.0f}%",
        ]
        annotated = render_overlays(frame.image, overlays, hud_lines=hud) if self.config.debug.draw_overlay else frame.image
        self.event_bus.publish(
            "preview",
            image=annotated,
            raw_image=frame.image,
            overlays=overlays,
            stage=stage,
            frame_id=frame.frame_id,
        )


# ──────────────────────────────────────────────────────────────────────
# 1. 低体力检测与自动补充
# ──────────────────────────────────────────────────────────────────────


class LowStaminaRecognizer(CustomRecognition):
    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        if not context.config.settle.auto_eat_food:
            return RecognitionResult(hit=False, algorithm="LowStamina(disabled)")
        if context.is_live:
            if not can_eat(context):
                return RecognitionResult(hit=False, algorithm="LowStamina(cooldown)")
            if not food_hud(frame):
                return RecognitionResult(hit=False, algorithm="LowStamina(not_ready)")
            hit = low_stamina_hud(frame)
            return RecognitionResult(hit=hit, score=1.0 if hit else 0.0, algorithm="LowStaminaHUD")
        return match_color(
            frame,
            [context.config.settle.stamina_low_hsv],
            roi=context.config.settle.stamina_roi,
            min_ratio=0.12,
        )


class EatFoodAction(CustomAction):
    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        if not eat_food(context):
            return False
        # 定点模式进食后只循环扫描鱼影，没有下一条鱼时也要能完成零力气停机。
        for _ in range(2):
            attempts = context.food_recovery.failures
            if not context.is_live or not attempts:
                break
            handle_exhausted(context)
            if context.is_stopped() or context.food_recovery.failures <= attempts:
                break
        return not context.is_stopped()


# ──────────────────────────────────────────────────────────────────────
# 2. 鱼影检测与瞄准抛竿（支持动态力度条绿区判定 + 定点蓄力）
# ──────────────────────────────────────────────────────────────────────


class FishShadowRecognizer(CustomRecognition):
    """要求连续 confirm_frames 帧在同一位置稳定检测到真实黑鱼/金边鱼影才命中（杜绝波浪闪烁误下杆）。"""

    def __init__(self) -> None:
        self._streak = 0
        self._last_pt: tuple[int, int] | None = None
        self._last_time = 0.

    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        if context.is_live and time.perf_counter() < getattr(context, "skip_fish_until", 0.0):
            context.patrol_lock = None
            context.target_fish = None
            return RecognitionResult(hit=False, algorithm="SkipUnreachableCooldown")
        if frame.timestamp-self._last_time > .45:
            self._streak, self._last_pt = 0, None
        self._last_time = frame.timestamp
        locked = context.patrol_lock
        context.patrol_lock = None
        if context.is_live and locked and 0 <= frame.timestamp-locked[0] <= .45 and classify_hud(frame) == Hud.READY:
            # 巡逻器已连续确认。对齐动作在当前帧复核一次，避免重复等四帧。
            self._streak, self._last_pt = 0, None
            target = context.target_fish = locked[1]
            return RecognitionResult(True, target.confidence, target.box, "PatrolLock", {"best": target})
        res = live.scan_ready(context, frame) if context.is_live else context.fish_detector.detect(frame)
        if (context.is_live and context.config.mode == FishingMode.PATROL and res.hit
                and not context.coastline_navigator.can_lock_fish(context.fish_detector.extract_coastline(frame))):
            self._streak, self._last_pt = 0, None
            context.target_fish = None
            return RecognitionResult(False, algorithm="ApproachShore")
        req = max(1, context.config.fish_shadow.confirm_frames)
        # 单元测试或单帧确认模式直接放行
        if not res.hit or res.box is None:
            self._streak = 0
            self._last_pt = None
            context.target_fish = None
            return res

        pt = res.box.center
        if self._last_pt is None or np.hypot(pt[0] - self._last_pt[0], pt[1] - self._last_pt[1]) <= frame.width * 0.08:
            self._streak += 1
        else:
            self._streak = 1
        self._last_pt = pt

        if self._streak < req:
            context.target_fish = None
            return RecognitionResult(
                hit=False,
                score=res.score,
                box=res.box,
                algorithm=f"{res.algorithm}(confirm {self._streak}/{req})",
                detail=res.detail,
                overlays=res.overlays,
            )

        self._streak = 0
        self._last_pt = None
        context.target_fish = res.detail.get("best")
        return res


def _detect_power_bar_in_green(context: FishingContext, frame: Frame) -> tuple[bool, bool, list[OverlayBox]]:
    """检测抛竿力度条是否可见，以及指针是否进入绿色最佳抛投区间。

    返回: (bar_visible, pointer_in_green, overlays)
    """
    cfg = context.config.cast
    crop, offset = crop_normalized(frame, cfg.power_bar_roi)
    if crop.size == 0:
        return False, False, []

    green_mask = build_hsv_mask(crop, [cfg.green_zone_hsv])
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False, False, [OverlayBox(offset, "PowerBar(waiting)", (150, 150, 150), 1)]
    best_g = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best_g) < 35.0:
        return False, False, [OverlayBox(offset, "PowerBar(waiting)", (150, 150, 150), 1)]

    # 取最大高亮绿色 UI 块的水平范围 [gx1, gx2]（免疫草地背景干扰）
    gx1, _, gw, _ = cv2.boundingRect(best_g)
    gx2 = gx1 + gw

    # 寻找高亮度低饱和游标指针（在整条力度条的 x 位置）
    ptr_mask = build_hsv_mask(crop, [cfg.pointer_hsv])
    # 排除绿区内部噪声，按列投影寻找指针尖峰
    col_sums = ptr_mask.sum(axis=0)
    max_col_val = int(col_sums.max()) if col_sums.size > 0 else 0
    in_green = False
    ptr_x = -1
    if max_col_val > 255 * 2:
        ptr_x = int(np.argmax(col_sums))
        # 留出微小提前量以补偿人/系统松手延迟
        margin = max(2, int((gx2 - gx1) * 0.08))
        in_green = (gx1 - margin) <= ptr_x <= (gx2 + margin)

    overlays = [
        OverlayBox(offset, f"PowerBar green=[{gx1},{gx2}] ptr={ptr_x}", (0, 230, 120) if in_green else (200, 200, 0), 2)
    ]
    if ptr_x >= 0:
        overlays.append(OverlayBox(PixelRect(offset.x + ptr_x - 2, offset.y, 5, offset.h), "", (255, 255, 255), 2))
    return True, in_green, overlays


class AimAndCastAction(CustomAction):
    @staticmethod
    def _cooldown_after_aim_abort(context: FishingContext, sec: float = 1.8) -> None:
        if context.config.mode == FishingMode.PATROL:
            prev = getattr(context, "skip_fish_until", 0.0)
            base = float(prev) if isinstance(prev, (int, float)) else 0.0
            context.skip_fish_until = max(base, time.perf_counter() + sec)
        nav = getattr(context, "coastline_navigator", None)
        if nav is not None and hasattr(nav, "reset_turn_state"):
            nav.reset_turn_state(pause_sec=0.35)

    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        cfg_cast = context.config.cast
        cast_btn = context.config.input.cast_button

        target_point: tuple[int, int] | None = None
        if reco.box is not None:
            target_point = reco.box.center
        elif context.target_fish is not None:
            target_point = context.target_fish.center

        if context.is_live:
            if target_point is None or context.target_fish is None:
                return False
            context.stats.current_state = "CASTING"
            context.publish_state()
            context.failure_reason = ""
            aligned = live.align(context, target_point, use_current=reco.algorithm == "PatrolLock")
            if aligned is None:
                if not context.failure_reason:
                    live.trace_skip(context, "alignment", target_point)
                logger.info("停步复核未找到原目标或未对齐，取消抛竿并短暂跳过以防反复抢镜")
                context.target_fish = None
                self._cooldown_after_aim_abort(context)
                return False
            from petit_fish.platform.input_ctrl import MockInputController
            if context.config.mode != FishingMode.FIXED and not isinstance(context.input, MockInputController):
                posed = live.prepare_cast_pose(context, aligned)
                if posed is None:
                    live.trace_skip(context, "pose_or_range", aligned)
                    context.target_fish = None
                    self._cooldown_after_aim_abort(context)
                    return False
                aligned = posed
                # 回正迈步期间鱼还在游。偏离中心时重新转镜并让身体跟上，避免追着旧坐标抛。
                frame = context.last_frame
                # 近鱼不能强制拉回人物遮罩中央。和转镜流程保留相同的侧方拖竿空间。
                near_side = frame is not None and live.near_side_target(context, frame, posed, context.target_fish)
                side_limit = .115 if context.config.mode in POND_MODES else .14
                if frame and abs(posed[0]/frame.width - .5) > (side_limit if near_side else .07) and cfg_cast.aim_before_cast:
                    corrected = live.align(context, posed, use_current=True)
                    aligned = live.prepare_cast_pose(context, corrected) if corrected else None
                    if not aligned or abs(aligned[0]/frame.width - .5) > (side_limit if near_side else .085):
                        if not context.failure_reason:
                            live.trace_skip(context, "pose_drift", posed)
                        logger.info("回正后目标继续偏移，取消此竿并短暂跳过以防反复抢镜")
                        context.target_fish = None
                        self._cooldown_after_aim_abort(context)
                        return False
            patrol = context.config.mode == FishingMode.PATROL
            if context.config.mode in POND_MODES or (patrol and not context.target_fish.is_gold):
                aligned = live.verify_cast_target(context, aligned)
                if aligned is None:
                    if not context.failure_reason:
                        live.trace_skip(context, "verify_interrupted", target_point)
                    logger.info("抛竿前未确认水中鱼影，跳过当前目标")
                    context.target_fish = None
                    if patrol:
                        self._cooldown_after_aim_abort(context)
                    return False
            return live.cast(context, aligned)

        if cfg_cast.aim_before_cast and target_point is not None:
            context.input.move_client(*target_point)
            if not context.wait_interruptible(.08):
                return False

        is_gold = bool(context.target_fish and context.target_fish.is_gold)
        logger.info("开始抛竿 -> 目标点=%s%s", target_point, " [金边稀有]" if is_gold else "")

        # 长按开始蓄力抛竿
        context.input.action_down(cast_btn)
        t_start = time.perf_counter()
        released = False
        saw_power_bar = False
        try:
            min_hold = cfg_cast.min_hold_ms / 1000.0
            max_hold = cfg_cast.max_hold_ms / 1000.0
            fixed_hold = cfg_cast.fixed_hold_ms / 1000.0

            while not context.is_stopped():
                elapsed = time.perf_counter() - t_start
                if cfg_cast.use_power_bar:
                    frame = context.grab_frame()
                    if frame is not None:
                        visible, in_green, overlays = _detect_power_bar_in_green(context, frame)
                        if visible:
                            saw_power_bar = True
                        if visible and in_green and elapsed >= min_hold:
                            context.publish_preview(frame, overlays, stage="CastingPowerBar")
                            logger.debug("力度条指针进入绿区 (%.0fms)，精准松手抛竿", elapsed * 1000.0)
                            break
                    # 如果始终未出现力度条（例如当前版本采用直接定距蓄力），则按 fixed_hold 松手
                    if not saw_power_bar and elapsed >= fixed_hold:
                        break
                    if elapsed >= max_hold:
                        logger.debug("蓄力达到上限 (%.0fms)，强制松手", elapsed * 1000.0)
                        break
                    if not context.wait_interruptible(0.008):
                        return False
                else:
                    if elapsed >= fixed_hold:
                        break
                    if not context.wait_interruptible(0.02):
                        return False
        finally:
            context.input.action_up(cast_btn)
            released = True

        if not released or context.is_stopped():
            return False

        context.stats.casts += 1
        context.last_cast_point = target_point
        context.publish_state()

        # 等待浮漂落水并平息水花后再启动咬钩检测基线
        if not context.wait_interruptible(cfg_cast.cast_settle_ms / 1000.0):
            return False
        context.bite_detector.reset(anchor_center=target_point)
        return True


class ResumeFishingRecognizer(CustomRecognition):
    """启动或暂停后复核等鱼界面。待机图标偶尔闪动一帧，不能据此记作跑鱼。"""
    def __init__(self) -> None:
        self._last_cast: float | None = None

    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        hud = classify_hud(frame) if context.is_live else Hud.UNKNOWN
        now = frame.timestamp
        # 定点手抛时可能恰逢低帧率或进食检查，放宽两次确认的间隔。
        interval = .85 if context.config.mode == FishingMode.FIXED else .35
        confirmed = (hud == Hud.CAST and self._last_cast is not None and 0 < now-self._last_cast <= interval)
        self._last_cast = now if hud == Hud.CAST and not confirmed else None
        # 卷轮只在拉线时出现，立即接管以免错过收线窗口。
        if confirmed or hud == Hud.REEL:
            logger.info("接管当前钓鱼状态 %s", hud.value)
        return RecognitionResult(confirmed or hud == Hud.REEL, algorithm="ResumeFishing")


class BiteFusionRecognizer(CustomRecognition):
    READY_DEBOUNCE_FRAMES = 3
    READY_DEBOUNCE_SEC = 0.40
    READY_MAX_GAP_SEC = 1.20

    def __init__(self) -> None:
        self._ready_since: float | None = None
        self._ready_last_ts: float = 0.0
        self._ready_streak: int = 0

    def _reset_ready(self) -> None:
        self._ready_since = None
        self._ready_last_ts = 0.0
        self._ready_streak = 0

    @staticmethod
    def _detect_live_bite(context: FishingContext, frame: Frame) -> RecognitionResult:
        hook = context.bite_detector.detect_hook(frame)
        if hook.hit:
            return hook
        btn_hit, btn_score = cast_bite_button(frame)
        if btn_hit:
            return RecognitionResult(True, score=btn_score, algorithm="BiteButton")
        return hook

    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        if context.is_live:
            hud = classify_hud(frame)
            if hud == Hud.REEL:
                self._reset_ready()
                # 卷轮出现表示咬钩等待已结束，立即接管拉线。
                return RecognitionResult(True, algorithm=hud.name)
            if hud == Hud.CAST:
                self._reset_ready()
                return self._detect_live_bite(context, frame)
            if hud == Hud.READY:
                # 即使单帧误判回持竿待机，也先检查咬钩气泡/高亮圆盘，避免真咬钩被跳过。
                bite = self._detect_live_bite(context, frame)
                if bite.hit:
                    self._reset_ready()
                    return bite
                now = frame.timestamp if frame.timestamp > 0 else time.perf_counter()
                if (
                    self._ready_since is None
                    or now < self._ready_last_ts
                    or now - self._ready_last_ts > self.READY_MAX_GAP_SEC
                ):
                    self._ready_since = now
                    self._ready_streak = 1
                else:
                    self._ready_streak += 1
                self._ready_last_ts = now
                if self._ready_streak >= self.READY_DEBOUNCE_FRAMES and (now - self._ready_since) >= self.READY_DEBOUNCE_SEC:
                    self._reset_ready()
                    return RecognitionResult(True, algorithm=Hud.READY.name)
                return RecognitionResult(False, algorithm="READY_WAIT")
            self._reset_ready()
            return RecognitionResult(False, algorithm=hud.name)
        _, result = context.bite_detector.update(frame)
        return result


class HookOnlyWaitRecognizer(CustomRecognition):
    """仅辅助拉鱼钩模式：在持竿待机时静默等待，仅在检测到咬钩或已进入卷轮拉线时接管。"""

    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        if context.is_live:
            hud = classify_hud(frame)
            if hud == Hud.REEL:
                return RecognitionResult(True, algorithm=Hud.REEL.name)
            if hud in (Hud.CAST, Hud.READY):
                bite = BiteFusionRecognizer._detect_live_bite(context, frame)
                if bite.hit:
                    return bite
                return RecognitionResult(False, algorithm="HookOnlyIdle" if hud == Hud.READY else "HookOnlyWait")
            return RecognitionResult(False, algorithm=hud.name)
        _, result = context.bite_detector.update(frame)
        return result


def _detect_settlement_popup(context: FishingContext, frame: Frame) -> RecognitionResult:
    """判定是否已进入渔获结算/新图鉴气泡界面（用于提前结束收线与跳过结算）。"""
    cfg = context.config.settle
    if cfg.popup_template:
        tpl_path = resolve_project_path(cfg.popup_template, context.project_root)
        if tpl_path.exists():
            res = match_template(
                frame,
                tpl_path,
                roi=cfg.popup_roi,
                threshold=0.72,
                ref_height=context.config.capture.reference_height,
            )
            if res.hit:
                return res

    if cfg.enable_ocr:
        ocr_res = context.ocr.recognize(frame, cfg.popup_keywords, roi=cfg.popup_roi)
        if ocr_res.hit:
            return ocr_res

    if context.is_live:
        return RecognitionResult(False, algorithm="NoConfiguredPopup")

    # 兜底轻量化视觉特征：结算卡片通常在屏幕中央偏上呈现大面积明亮米白/金色弹窗面板
    crop, offset = crop_normalized(frame, cfg.popup_roi)
    if crop.size == 0:
        return RecognitionResult(hit=False, algorithm="SettlementHeuristic")

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 浅色面板背景 + 暖金色边框/徽章组合特征
    card_mask = cv2.inRange(hsv, np.array([10, 12, 215]), np.array([38, 110, 255]))
    badge_mask = cv2.inRange(hsv, np.array([15, 130, 170]), np.array([36, 255, 255]))
    total = float(max(1, crop.shape[0] * crop.shape[1]))
    card_ratio = cv2.countNonZero(card_mask) / total
    badge_ratio = cv2.countNonZero(badge_mask) / total
    hit = card_ratio >= 0.16 and badge_ratio >= 0.012
    overlays = [OverlayBox(offset, f"Settle card={card_ratio:.2f}", (0, 230, 180), 2)] if hit else []
    return RecognitionResult(
        hit=hit,
        score=min(1.0, card_ratio * 2.5),
        box=offset if hit else None,
        algorithm="SettlementHeuristic",
        detail={"card_ratio": round(card_ratio, 3), "badge_ratio": round(badge_ratio, 4)},
        overlays=overlays,
    )


class HookAndTensionReelAction(CustomAction):
    """提竿并执行高频红线张力泄力控制循环（BGI 核心控制闭环）。"""

    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        cfg_t = context.config.tension
        reel_btn = context.config.input.reel_button
        if context.is_live and reco.algorithm == Hud.READY.name:
            context.last_reel_outcome = "unconfirmed"
            context.stats.missed_bites += 1
            logger.info("咬钩等待期间连续确认回到持竿待机界面（未出现咬钩提示），跳过提竿并重扫")
            return True
        context.stats.bites += 1
        context.publish_state()
        logger.info("检测到咬钩 [%s] (score=%.2f)，立刻提竿并进入红线张力博弈", reco.algorithm, reco.score)

        if context.is_live:
            context.stats.current_state = "REELING"
            context.publish_state()
            return live.reel(context)

        # 咬钩瞬间提竿勾鱼
        context.input.action_down(reel_btn)
        if not context.wait_interruptible(context.config.bite.hook_hold_ms / 1000.0):
            context.input.action_up(reel_btn)
            return False

        context.tension_meter.reset()
        context.tension_controller.reset()

        t_start = time.perf_counter()
        last_activity_at = t_start
        saw_any_tension = False
        saw_green_reel_btn = False
        green_btn_off_since: float | None = None
        button_is_down = True
        poll_sec = max(0.01, cfg_t.poll_interval_ms / 1000.0)
        settle_streak = 0
        outcome = "finished"

        try:
            while not context.is_stopped():
                now = time.perf_counter()
                elapsed = now - t_start
                if elapsed >= cfg_t.max_reel_sec:
                    logger.warning("收线超时 (%.1fs)，安全退出拉扯阶段", elapsed)
                    outcome = "timeout"
                    break

                frame = context.grab_frame()
                if frame is None:
                    if not context.wait_interruptible(0.05):
                        break
                    continue

                # 先检查是否已经成功钓起并弹出结算界面
                settle_res = _detect_settlement_popup(context, frame)
                if settle_res.hit:
                    settle_streak += 1
                    if settle_streak >= 2:
                        logger.info("收线完成，检测到渔获结算界面 (耗时 %.1fs)", elapsed)
                        outcome = "caught"
                        context.publish_preview(frame, settle_res.overlays, stage="CaughtPopup")
                        break
                else:
                    settle_streak = 0

                # 检测《星布谷地》实机右下角绿色拉扯激活圆圈按钮（亮绿=正在拉鱼，熄灭=拉扯结束）
                btn_crop, _ = crop_normalized(frame, cfg_t.reel_active_roi)
                btn_green_ratio = 0.0
                if btn_crop.size > 0:
                    btn_mask = build_hsv_mask(btn_crop, [cfg_t.reel_active_hsv])
                    btn_green_ratio = cv2.countNonZero(btn_mask) / float(max(1, btn_mask.size))
                if btn_green_ratio >= 0.12:
                    saw_green_reel_btn = True
                    green_btn_off_since = None
                    last_activity_at = now
                elif saw_green_reel_btn:
                    if green_btn_off_since is None:
                        green_btn_off_since = now
                    elif (now - green_btn_off_since) >= 0.55 and elapsed >= 1.2:
                        logger.info("右下角绿色收线按钮熄灭，判定实机收线完成 (耗时 %.1fs)", elapsed)
                        outcome = "caught"
                        break

                # 采样红线张力并驱动滞回/PWM 控制器
                sample, overlays = context.tension_meter.sample(frame)
                decision = context.tension_controller.step(sample, now)

                context.stats.last_tension = sample.filtered_tension
                context.stats.last_zone = sample.zone.value
                if sample.red_pixels >= 8:
                    saw_any_tension = True
                    last_activity_at = now

                # 执行鼠标按住 / 松开切换（仅在状态变化时发送系统调用，减少冗余事件）
                if decision.command == ReelCommand.HOLD and not button_is_down:
                    context.input.action_down(reel_btn)
                    button_is_down = True
                elif decision.command == ReelCommand.RELEASE and button_is_down:
                    context.input.action_up(reel_btn)
                    button_is_down = False

                overlays.append(
                    OverlayBox(
                        PixelRect(10, max(10, frame.height - 44), 260, 32),
                        f"CMD: {decision.command.value.upper()} ({decision.reason})",
                        (40, 220, 120) if decision.command == ReelCommand.HOLD else (40, 80, 255),
                        2,
                    )
                )
                context.publish_preview(frame, overlays, stage="ReelingTension")
                context.publish_state()

                # 若张力曾活跃，之后长时间完全消失且超过最小收线时长，视作收线完成或脱钩结束
                if saw_any_tension and (now - last_activity_at) >= cfg_t.finish_quiet_sec and elapsed >= 2.2:
                    logger.info("张力信号归零持续 %.1fs，结束收线阶段", cfg_t.finish_quiet_sec)
                    outcome = "quiet_finish"
                    break

                if not context.wait_interruptible(poll_sec):
                    outcome = "stopped"
                    break
        finally:
            context.input.action_up(reel_btn)
            context.stats.last_tension = 0.0
            context.stats.last_zone = "safe"
            context.last_reel_outcome = outcome
            context.publish_state()

        return outcome != "stopped"


# ──────────────────────────────────────────────────────────────────────
# 4. 渔获结算 / 新图鉴跳过 / 异常恢复 / 海岸巡逻
# ──────────────────────────────────────────────────────────────────────


class SettlementRecognizer(CustomRecognition):
    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        if context.is_live and context.last_reel_outcome == "caught":
            return RecognitionResult(True, score=1., algorithm="CatchBanner")
        res = _detect_settlement_popup(context, frame)
        if res.hit:
            return res
        # 如果收线阶段已明确判定 caught，允许直接确认结算
        if context.last_reel_outcome == "caught":
            return RecognitionResult(hit=True, score=0.9, algorithm="SettlementFromReel")
        return res


class SkipSettlementAction(CustomAction):
    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        cfg = context.config.settle
        context.stats.catches += 1
        if context.target_fish and context.target_fish.is_gold:
            context.stats.gold_catches += 1
        if context.navigator is not None:
            context.navigator.spot_catches += 1
        context.publish_state()
        logger.info(
            "确认渔获，累计 %d 条 (金边 %d 条)",
            context.stats.catches,
            context.stats.gold_catches,
        )

        if reco.algorithm == "CatchBanner":
            # 普通渔获自动收起；跳过动画时按空格会触发跳跃。若期间弹出新鱼对话框则由对话框处理器点击结束。
            deadline = time.perf_counter()+4.
            while not context.is_stopped() and time.perf_counter() < deadline:
                frame = context.grab_frame()
                if frame is None or classify_hud(frame) == Hud.READY:
                    break
                if classify_hud(frame) == Hud.UNKNOWN and getattr(context, "new_fish_dialog", None) is not None:
                    summary = getattr(context, "friend_summary", None)
                    if summary is not None and summary.handle(context, frame) is True:
                        break
                    if context.new_fish_dialog.handle(context, frame, count_catch=False):
                        break
                if not context.wait_interruptible(.09):
                    return False
            context.target_fish = None
            context.last_reel_outcome = "unknown"
            return not context.is_stopped()

        for _ in range(max(1, cfg.post_catch_clicks)):
            if context.is_stopped():
                return False
            context.input.press_action(context.config.input.confirm_key, hold_ms=70)
            if not context.wait_interruptible(cfg.post_catch_delay_ms / 1000.0):
                return False

        context.target_fish = None
        context.last_reel_outcome = "unknown"
        return True


class RecoverResetAction(CustomAction):
    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        context.input.release_all()
        frame = context.last_frame
        if context.is_live and context.config.mode in POND_MODES:
            # 超时和咬钩可能在同一帧发生。已有卷轮或咬钩时直接交还接管节点。
            frame = context.grab_frame()
            if frame is None or context.is_stopped():
                return not context.is_stopped()
            hud = classify_hud(frame)
            if hud == Hud.REEL or (hud == Hud.CAST and live._bite_visible(context, frame)):
                logger.info("超时复核发现咬钩或卷轮，继续收线")
                return True
        if context.config.bite.recast_on_timeout and (not context.is_live or (
                frame is not None and classify_hud(frame) == Hud.CAST)):
            logger.info("等待咬钩超时，自动收竿重置并准备重新抛竿")
            context.input.press_action(context.config.input.cast_button, hold_ms=65)
            if context.is_live and context.config.mode in POND_MODES:
                # 收竿动画期间仍可能咬钩。只在连续看到未咬钩的抛竿状态时补按。
                for _ in range(17):
                    if not context.wait_interruptible(.1):
                        return False
                    frame = context.grab_frame()
                    if frame is None or context.is_stopped():
                        return not context.is_stopped()
                    hud = classify_hud(frame)
                    if hud == Hud.REEL or (hud == Hud.CAST and live._bite_visible(context, frame)):
                        logger.info("收竿期间发现咬钩或卷轮，继续收线")
                        return True
                    if hud != Hud.CAST:
                        break
                else:
                    logger.info("收竿未生效，补按一次")
                    context.input.press_action(context.config.input.cast_button, hold_ms=90)
                    if not context.wait_interruptible(.5):
                        return False
            elif not context.wait_interruptible(.5):
                return False
        context.stats.missed_bites += 1
        context.publish_state()
        context.target_fish = None
        return True


class PatrolStepAction(CustomAction):
    """海岸线视觉自动巡航寻路（保持面海切线大步奔跑寻找黑鱼影，找到稳定黑影立即停步准备下杆）。"""

    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        if context.is_live:
            context.coastline_navigator.patrol_step_until_fish(max_duration_sec=12., min_walk_sec=0.)
            return not context.is_stopped()
        frame = context.last_frame or context.grab_frame()
        if frame is not None:
            obs = context.fish_detector.extract_coastline(frame)
            if obs.has_water:
                logger.info("未看见真实黑鱼影，启动面海切线海岸线自动寻路奔跑...")
                context.coastline_navigator.patrol_step_until_fish(max_duration_sec=5.5, min_walk_sec=.65)
                context.patrol_step_idx += 1
                return not context.is_stopped()

        cfg = context.config.patrol
        keys = cfg.move_keys_cycle or ["d", "a"]
        key = keys[context.patrol_step_idx % len(keys)]
        context.patrol_step_idx += 1

        logger.info("未发现目标鱼影，执行步进巡逻 [%s] (%dms)", key, cfg.step_duration_ms)
        context.input.key_down(key)
        try:
            ok = context.wait_interruptible(cfg.step_duration_ms / 1000.0)
        finally:
            context.input.key_up(key)

        if not ok:
            return False

        if cfg.turn_camera_dx != 0:
            direction = 1 if (context.patrol_step_idx % 2 == 1) else -1
            context.input.move_relative(direction * cfg.turn_camera_dx, 0)
            context.wait_interruptible(0.2)
        return True


# ──────────────────────────────────────────────────────────────────────
# 5. BGI 风格多钓点自动寻路与路线跑图组件
# ──────────────────────────────────────────────────────────────────────


class SpotExhaustedRecognizer(CustomRecognition):
    """判断当前路线钓点是否已钓满设定条数，触发自动寻路前往下一钓点。"""

    def analyze(self, context: FishingContext, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        if getattr(context, "river", None):
            if (context.is_live and context.config.mode in POND_MODES
                    and classify_hud(frame) in (Hud.CAST, Hud.REEL)):
                # 让 ResumeFishing 拿到第二帧，避免抢先启动寻路而错过接管。
                return RecognitionResult(False, algorithm="WaitForResume")
            return RecognitionResult(hit=context.patrol_lock is None, algorithm="RiverResume")
        if context.navigator is None:
            return RecognitionResult(hit=False, algorithm="SpotExhausted(no_nav)")
        exhausted = context.navigator.is_current_spot_exhausted()
        return RecognitionResult(
            hit=exhausted,
            score=1.0 if exhausted else 0.0,
            algorithm="SpotExhaustedRecognizer",
            detail={"spot_catches": context.navigator.spot_catches},
        )


class RouteNavigateAction(CustomAction):
    """按 BGI 路径点 JSON 自动导航至下一个钓点；实机无常驻小地图时自动降级为海岸线纯视觉自动寻路。"""

    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        if getattr(context, "river", None):
            return context.river.seek()
        if context.navigator is None:
            logger.warning("未加载有效寻路路线，改用海岸线纯视觉自动寻路")
            context.coastline_navigator.patrol_step_until_fish(max_duration_sec=5.0)
            return not context.is_stopped()

        if context.is_live and context.config.navigation.localizer_backend == "auto":
            # 远航星主视角无常驻小地图，海水纹理可能被里程计误判为定位成功。
            context.coastline_navigator.patrol_step_until_fish(max_duration_sec=12., min_walk_sec=0.)
            context.navigator.spot_catches = 0
            return not context.is_stopped()

        spot = context.navigator.advance_to_next_fish_spot()
        if spot is None:
            if not context.is_stopped():
                logger.info("路线全部钓点已巡航完毕，自动结束会话")
                if context.engine is not None:
                    context.engine.stop()
            return False
        logger.info("已抵达钓点 [%s]，切换至扫描鱼影与自动钓鱼", spot.name or f"#{spot.id}")
        return True


class RouteRunAllAction(CustomAction):
    """纯自动寻路模式：完整跑完路线中的全部路径点。"""

    def run(self, context: FishingContext, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        if getattr(context, "river", None):
            return context.river.seek()
        if context.navigator is None:
            logger.error("未加载有效寻路路线")
            return False
        return context.navigator.run_full_route()


def build_fishing_registry() -> ComponentRegistry:
    """注册全部内置钓鱼与自动寻路识别器/动作器到 MAA ComponentRegistry。"""
    reg = ComponentRegistry()
    reg.register_recognition("LowStaminaRecognizer", LowStaminaRecognizer())
    reg.register_recognition("FishShadowRecognizer", FishShadowRecognizer())
    reg.register_recognition("BiteFusionRecognizer", BiteFusionRecognizer())
    reg.register_recognition("HookOnlyWaitRecognizer", HookOnlyWaitRecognizer())
    reg.register_recognition("SettlementRecognizer", SettlementRecognizer())
    reg.register_recognition("SpotExhaustedRecognizer", SpotExhaustedRecognizer())

    reg.register_action("EatFoodAction", EatFoodAction())
    reg.register_action("AimAndCastAction", AimAndCastAction())
    reg.register_recognition("ResumeFishingRecognizer", ResumeFishingRecognizer())
    reg.register_action("HookAndTensionReelAction", HookAndTensionReelAction())
    reg.register_action("SkipSettlementAction", SkipSettlementAction())
    reg.register_action("RecoverResetAction", RecoverResetAction())
    reg.register_action("PatrolStepAction", PatrolStepAction())
    reg.register_action("RouteNavigateAction", RouteNavigateAction())
    reg.register_action("RouteRunAllAction", RouteRunAllAction())
    return reg
