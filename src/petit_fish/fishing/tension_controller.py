"""BGI 风格高频红线张力控制器：三区滞回 + 自适应脉宽抖竿 (PWM) + 强制安全阀。"""

from __future__ import annotations

from dataclasses import dataclass

from petit_fish.core.config import TensionConfig
from petit_fish.core.types import ReelCommand, TensionSample, TensionZone


@dataclass
class ControlDecision:
    command: ReelCommand
    reason: str
    duty_cycle: float
    tap_ms: int = 0


class TensionReelController:
    """根据红线张力实时样本输出精确的按住/松开决策。

    行为策略：
    - SAFE 区：持续按住收线；若单次持续按住超过 `max_continuous_hold_ms`，主动触发短暂安全阀泄力。
    - WARNING 区（黄/浅红警戒）：自动进入“抖竿”点按 PWM 模式，张力越高占空比越低（按得更短、放得更久）。
    - 实机红线先结束长按，再连续短点，回白后恢复收线。仿真张力条仍按数值泄力。
    """

    def __init__(self, config: TensionConfig) -> None:
        self.config = config
        self._red_next: float | None = None
        self._red_start: float | None = None
        self._last_red: float | None = None
        self._gap_ms = config.red_gap_ms
        self._last_safe_line: float | None = None
        self._holding: bool = False
        self._hold_started_at: float | None = None
        self._safety_relief_until: float = 0.0
        self._pulse_phase_on: bool = True
        self._pulse_switch_at: float = 0.0

    def reset(self) -> None:
        self._red_next = None
        self._red_start = self._last_red = None
        self._gap_ms = self.config.red_gap_ms
        self._last_safe_line = None
        self._holding = False
        self._hold_started_at = None
        self._safety_relief_until = 0.0
        self._pulse_phase_on = True
        self._pulse_switch_at = 0.0

    def _compute_pulse_durations(self, tension: float) -> tuple[float, float, float]:
        span = max(0.05, self.config.danger_enter - self.config.warn_exit)
        u = max(0.0, min(1.0, (tension - self.config.warn_exit) / span))
        on_ms = self.config.pulse_on_max_ms - u * (self.config.pulse_on_max_ms - self.config.pulse_on_min_ms)
        off_ms = self.config.pulse_off_min_ms + u * (self.config.pulse_off_max_ms - self.config.pulse_off_min_ms)
        duty = on_ms / max(1.0, on_ms + off_ms)
        return on_ms / 1000.0, off_ms / 1000.0, duty

    def step_live(self, sample: TensionSample, now: float, *, sea: bool = False) -> ControlDecision:
        """实机收线策略：白线与黄线全程持续长按，仅在红线时短按点控；退回黄/白线立即恢复长按。"""
        is_yellow = sample.zone == TensionZone.WARNING and sample.filtered_tension < 0.45
        if sample.zone == TensionZone.SAFE or is_yellow:
            self._last_safe_line = now
            self._red_next = None
            self._red_start = self._last_red = None
            self._holding = True
            return ControlDecision(ReelCommand.HOLD, "yellow_hold" if is_yellow else "white_hold", 1.)

        # 短时丢线可延续安全状态。无法确认线色时松开等下一帧，绝不生成点按。
        if sample.zone != TensionZone.DANGER:
            self._last_red = None
            if self._red_next is None and (not sea or self._last_safe_line is not None):
                if self._last_safe_line is None:
                    self._last_safe_line = now
                if now - self._last_safe_line <= .12:
                    self._holding = True
                    return ControlDecision(ReelCommand.HOLD, "unknown_keep_hold", 1.)
            self._holding = False
            return ControlDecision(ReelCommand.RELEASE, "unknown_wait_line", 0.)

        # 一旦见红立刻松手，只有当前帧仍处于危险状态时才执行短点。
        self._holding = False
        self._last_safe_line = None
        fresh = self._last_red is not None and 0 <= now - self._last_red <= .14
        self._last_red = now
        if self._red_next is None:
            self._red_start = now
            self._red_next = now + self.config.red_gap_ms / 1000
            return ControlDecision(ReelCommand.RELEASE, "red_stop_hold", 0.)
        if now < self._red_next:
            return ControlDecision(ReelCommand.RELEASE, "red_gap", 0.)
        tap, self._gap_ms = self.config.red_tap_ms, self.config.red_gap_ms
        if sea and fresh and self._red_start is not None:
            # 手操短红约为按两帧、松一帧。持续红线逐步加长泄力，慢帧沿用保守节奏。
            blend = min(1., max(0., (now - self._red_start - .8) / .9))
            tap = round(self.config.sea_red_tap_ms*(1-blend) + tap*blend)
            self._gap_ms = round(self.config.sea_red_gap_ms*(1-blend) + self._gap_ms*blend)
        cycle_ms = tap + self._gap_ms
        self._red_next = now + cycle_ms / 1000
        return ControlDecision(ReelCommand.TAP, "red_tap", tap / cycle_ms, tap)

    def tap_released(self, now: float) -> None:
        # 调度延迟不能挤占两次点按之间的松手时间。
        if self._red_next is not None:
            self._red_next = now + self._gap_ms / 1000

    def step(self, sample: TensionSample, now: float) -> ControlDecision:
        # 1. 红线危险区：最高优先级强制泄力
        if sample.zone == TensionZone.DANGER:
            self._holding = False
            self._hold_started_at = None
            self._pulse_phase_on = False
            self._pulse_switch_at = 0.0
            return ControlDecision(ReelCommand.RELEASE, "danger_red_line_relief", 0.0)

        # 2. 强制冷却安全阀窗口
        if now < self._safety_relief_until:
            self._holding = False
            self._hold_started_at = None
            return ControlDecision(ReelCommand.RELEASE, "safety_valve_relief", 0.0)

        # 3. 警戒区：自适应脉宽抖竿（点按收线、间隔泄力）
        if sample.zone == TensionZone.WARNING:
            eff_tension = max(sample.filtered_tension, sample.predicted_tension)
            on_sec, off_sec, duty = self._compute_pulse_durations(eff_tension)
            if self._pulse_switch_at <= 0.0:
                self._pulse_phase_on = True
                self._pulse_switch_at = now + on_sec
            elif now >= self._pulse_switch_at:
                self._pulse_phase_on = not self._pulse_phase_on
                self._pulse_switch_at = now + (on_sec if self._pulse_phase_on else off_sec)

            if self._pulse_phase_on:
                if not self._holding:
                    self._holding = True
                    self._hold_started_at = now
                return ControlDecision(ReelCommand.HOLD, "warning_pulse_on", round(duty, 2))
            self._holding = False
            self._hold_started_at = None
            return ControlDecision(ReelCommand.RELEASE, "warning_pulse_off", round(duty, 2))

        # 4. 安全区：持续按住收线（带连续按压上限保护）
        self._pulse_switch_at = 0.0
        if not self._holding:
            self._holding = True
            self._hold_started_at = now
            return ControlDecision(ReelCommand.HOLD, "safe_hold", 1.0)

        if self._hold_started_at is not None:
            held_ms = (now - self._hold_started_at) * 1000.0
            if held_ms >= self.config.max_continuous_hold_ms:
                self._holding = False
                self._hold_started_at = None
                self._safety_relief_until = now + self.config.forced_relief_ms / 1000.0
                return ControlDecision(ReelCommand.RELEASE, "max_hold_safety_relief", 0.0)

        return ControlDecision(ReelCommand.HOLD, "safe_hold", 1.0)
