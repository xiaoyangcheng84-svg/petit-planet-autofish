"""BGI 风格闭环自动寻路引擎：小地图位姿反馈、比例转向、冲刺控制、分级防卡死脱困与 3D 信标追随。"""

from __future__ import annotations

from collections import deque
import logging
import math
import time
from typing import Any

from petit_fish.core.types import OverlayBox, PixelRect, Pose2D
from petit_fish.navigation.localizer import UnifiedLocalizer, wrap_angle_deg
from petit_fish.navigation.schema import NavigationRoute, Waypoint

logger = logging.getLogger("petit_fish.nav.navigator")


class AutoNavigator:
    """驱动角色沿 NavigationRoute 自动跑图、避障脱困与钓点朝向对齐的核心控制器。"""

    def __init__(
        self,
        route: NavigationRoute,
        localizer: UnifiedLocalizer,
        context: Any,
    ) -> None:
        self.route = route
        self.localizer = localizer
        self.context = context
        self.cfg = context.config.navigation
        self.cursor: int = 0
        self.current_spot: Waypoint | None = None
        self.spot_catches: int = 0
        self.last_pose: Pose2D | None = None

    def reset_route(self) -> None:
        self.cursor = 0
        self.current_spot = None
        self.spot_catches = 0

    def is_current_spot_exhausted(self) -> bool:
        if self.current_spot is None:
            return False
        limit = self.current_spot.max_catches or self.cfg.default_spot_catches
        return self.spot_catches >= limit

    def _release_movement(self) -> None:
        inp = self.context.input
        for key in (
            self.cfg.move_forward_key,
            self.cfg.move_back_key,
            self.cfg.move_left_key,
            self.cfg.move_right_key,
            self.cfg.sprint_key,
        ):
            try:
                inp.key_up(key)
            except Exception:
                pass

    def _turn_toward_error(self, yaw_err_deg: float) -> None:
        if abs(yaw_err_deg) <= self.cfg.yaw_deadband_deg:
            return
        # 比例控制（近目标降低增益防震荡）
        gain = 0.72 if abs(yaw_err_deg) < 28.0 else 0.85
        raw_dx = int(round(yaw_err_deg * self.cfg.yaw_px_per_deg * gain))
        if raw_dx == 0:
            raw_dx = 1 if yaw_err_deg > 0 else -1
        limit = self.cfg.max_turn_dx_per_step
        dx = max(-limit, min(limit, raw_dx))
        self.context.input.move_relative(dx, 0)

    def _align_heading(self, target_yaw: float, timeout_sec: float = 3.5) -> bool:
        """到达钓点后将镜头平滑转向目标方位角（例如面向水面）。"""
        deadline = time.perf_counter() + timeout_sec
        self._release_movement()
        while not self.context.is_stopped() and time.perf_counter() < deadline:
            frame = self.context.grab_frame()
            if frame is None:
                if not self.context.wait_interruptible(0.04):
                    return False
                continue
            pose, overlays = self.localizer.localize(frame)
            if pose is None:
                if not self.context.wait_interruptible(0.05):
                    return False
                continue
            self.last_pose = pose
            self.context.stats.player_pos = (pose.x, pose.y)
            self.context.stats.player_yaw = pose.yaw_deg
            err = wrap_angle_deg(target_yaw - pose.yaw_deg)
            overlays.append(
                OverlayBox(
                    PixelRect(10, max(10, frame.height - 44), 310, 32),
                    f"Align Yaw: cur={pose.yaw_deg:.0f} -> target={target_yaw:.0f} (err={err:+.1f})",
                    (80, 210, 255),
                    2,
                )
            )
            self.context.publish_preview(frame, overlays, stage="AlignFacing")
            if abs(err) <= max(self.cfg.yaw_deadband_deg, 6.0):
                return True
            self._turn_toward_error(err)
            if not self.context.wait_interruptible(self.cfg.control_interval_ms / 1000.0):
                return False
        return not self.context.is_stopped()

    def _execute_unstuck(self, attempt: int) -> bool:
        """分级障碍物脱困：后退 -> 左右交替侧移绕障 + 跳跃，并适当拨转视角。"""
        logger.warning("检测到疑似卡墙/被障碍物阻挡，执行第 %d 级绕障脱困", attempt)
        self.context.stats.unstuck_recoveries += 1
        self.context.publish_state()
        inp = self.context.input
        self._release_movement()

        # 第 1 阶段：短距后退脱离碰撞盒
        back_sec = 0.18 if attempt == 1 else 0.30
        inp.key_down(self.cfg.move_back_key)
        ok = self.context.wait_interruptible(back_sec)
        inp.key_up(self.cfg.move_back_key)
        if not ok:
            return False

        # 第 2 阶段：奇偶交替向左右绕行 + 跳跃越过低矮障碍
        strafe_key = self.cfg.move_left_key if (attempt % 2 == 1) else self.cfg.move_right_key
        strafe_sec = 0.42 + 0.14 * min(3, attempt - 1)
        inp.key_down(strafe_key)
        inp.press_key(self.cfg.jump_key, hold_ms=70)
        ok = self.context.wait_interruptible(strafe_sec)
        inp.key_up(strafe_key)
        if not ok:
            return False

        # 第 3 阶段：向前跨步越过障碍边缘
        inp.key_down(self.cfg.move_forward_key)
        ok = self.context.wait_interruptible(0.32)
        inp.key_up(self.cfg.move_forward_key)
        return ok

    def _execute_waypoint_action(self, wp: Waypoint) -> None:
        act = wp.action.strip().lower()
        if not act or act == "fish":
            return
        if act == "jump":
            self.context.input.press_key(self.cfg.jump_key, hold_ms=80)
        elif act == "interact":
            self.context.input.press_key(self.cfg.interact_key, hold_ms=80)
        elif act == "wait":
            sec = float(wp.action_params.get("seconds", 1.0))
            self.context.wait_interruptible(sec)

    def _navigate_beacon(self, wp: Waypoint) -> bool:
        """3D 导航信标追随模式（MaaPetit 风格）：无底图也能直接锁着光柱跑。"""
        deadline = time.perf_counter() + self.cfg.waypoint_timeout_sec
        poll_sec = self.cfg.control_interval_ms / 1000.0
        moving = False
        arrive_r = wp.arrive_radius or self.cfg.arrive_radius
        try:
            while not self.context.is_stopped() and time.perf_counter() < deadline:
                frame = self.context.grab_frame()
                if frame is None:
                    if not self.context.wait_interruptible(0.05):
                        return False
                    continue

                found, yaw_err, proximity, overlays = self.localizer.beacon_tracker.detect(frame)
                pose, map_overlays = self.localizer.localize(frame)
                overlays.extend(map_overlays)

                if pose is not None:
                    self.last_pose = pose
                    self.context.stats.player_pos = (pose.x, pose.y)
                    self.context.stats.player_yaw = pose.yaw_deg
                    if math.hypot(wp.x - pose.x, wp.y - pose.y) <= arrive_r:
                        logger.info("已抵达导航信标 [%s]", wp.name or f"#{wp.id}")
                        return True

                if found:
                    if proximity >= 0.72:
                        logger.info("已贴近 3D 导航信标 [%s] (prox=%.2f)", wp.name or f"#{wp.id}", proximity)
                        return True
                    self._turn_toward_error(yaw_err)
                    if abs(yaw_err) < self.cfg.turn_only_deg:
                        if not moving:
                            self.context.input.key_down(self.cfg.move_forward_key)
                            moving = True
                    elif moving:
                        self.context.input.key_up(self.cfg.move_forward_key)
                        moving = False
                else:
                    if moving:
                        self.context.input.key_up(self.cfg.move_forward_key)
                        moving = False
                    # 未看到信标时小幅旋转镜头扫描周边
                    self.context.input.move_relative(42, 0)

                self.context.publish_preview(frame, overlays, stage=f"Beacon:{wp.name or wp.id}")
                self.context.publish_state()
                if not self.context.wait_interruptible(poll_sec):
                    return False
        finally:
            self._release_movement()
        return False

    def navigate_to_waypoint(self, wp: Waypoint) -> bool:
        """闭环导航至指定路径点（自动定位、转向、奔跑、卡死脱困与朝向对齐）。"""
        label = wp.name or f"WP#{wp.id}"
        self.context.stats.current_route = self.route.name
        self.context.stats.current_waypoint = f"{label} ({wp.x:.0f},{wp.y:.0f})"
        self.context.publish_state()
        logger.info("自动寻路 -> 前往路点 [%s] 目标=(%.1f, %.1f) type=%s", label, wp.x, wp.y, wp.type)

        if wp.type == "beacon" and self.cfg.localizer_backend == "beacon":
            ok = self._navigate_beacon(wp)
            if ok and wp.face_yaw is not None:
                self._align_heading(wp.face_yaw)
            return ok

        deadline = time.perf_counter() + self.cfg.waypoint_timeout_sec
        poll_sec = self.cfg.control_interval_ms / 1000.0
        arrive_r = wp.arrive_radius or self.cfg.arrive_radius

        moving = False
        sprinting = False
        trail: deque[tuple[float, float, float]] = deque(maxlen=120)
        unstuck_count = 0
        lost_frames = 0

        try:
            while not self.context.is_stopped():
                now = time.perf_counter()
                if now >= deadline:
                    logger.warning("前往路点 [%s] 超时 (%.1fs)", label, self.cfg.waypoint_timeout_sec)
                    return False

                frame = self.context.grab_frame()
                if frame is None:
                    if not self.context.wait_interruptible(0.05):
                        return False
                    continue

                pose, overlays = self.localizer.localize(frame)
                if pose is None:
                    lost_frames += 1
                    if wp.type == "beacon" and lost_frames >= 3:
                        return self._navigate_beacon(wp)
                    if moving:
                        self._release_movement()
                        moving = False
                        sprinting = False
                    self.context.publish_preview(frame, overlays, stage=f"NavLocate:{label}")
                    if not self.context.wait_interruptible(0.08):
                        return False
                    continue

                lost_frames = 0
                self.last_pose = pose
                self.context.stats.player_pos = (pose.x, pose.y)
                self.context.stats.player_yaw = pose.yaw_deg

                dx = wp.x - pose.x
                dy = wp.y - pose.y
                dist = math.hypot(dx, dy)
                target_yaw = math.degrees(math.atan2(dy, dx))
                yaw_err = wrap_angle_deg(target_yaw - pose.yaw_deg)

                overlays.append(
                    OverlayBox(
                        PixelRect(10, max(10, frame.height - 46), 410, 34),
                        f"NAV -> {label} | dist={dist:.1f}px | err={yaw_err:+.1f}deg | stuck={unstuck_count}",
                        (80, 235, 160) if dist <= self.cfg.slow_radius else (255, 210, 70),
                        2,
                    )
                )
                self.context.publish_preview(frame, overlays, stage=f"Navigating:{label}")
                self.context.publish_state()

                # 1. 到达判定
                if dist <= arrive_r:
                    self._release_movement()
                    moving = False
                    sprinting = False
                    self.context.stats.waypoints_reached += 1
                    logger.info("已到达路点 [%s] (剩余误差 %.1fpx)", label, dist)
                    if wp.face_yaw is not None:
                        self._align_heading(wp.face_yaw)
                    self._execute_waypoint_action(wp)
                    self.context.publish_state()
                    return True

                # 2. 比例转向对齐目标方位
                self._turn_toward_error(yaw_err)

                # 3. 移动与近点减速防过冲控制
                should_move = abs(yaw_err) <= self.cfg.turn_only_deg
                should_sprint = (
                    should_move
                    and self.cfg.use_sprint
                    and wp.move_mode in {"run", "dash"}
                    and dist > self.cfg.slow_radius
                    and abs(yaw_err) < 28.0
                )

                if should_move and not moving:
                    self.context.input.key_down(self.cfg.move_forward_key)
                    moving = True
                    trail.clear()
                elif not should_move and moving:
                    self.context.input.key_up(self.cfg.move_forward_key)
                    moving = False
                    trail.clear()

                if should_sprint and not sprinting:
                    self.context.input.key_down(self.cfg.sprint_key)
                    sprinting = True
                elif not should_sprint and sprinting:
                    self.context.input.key_up(self.cfg.sprint_key)
                    sprinting = False

                # 4. 滑动窗口卡死检测与分级绕障脱困
                if moving:
                    trail.append((now, pose.x, pose.y))
                    while trail and (now - trail[0][0]) > self.cfg.stuck_window_sec * 1.4:
                        trail.popleft()
                    if trail and (now - trail[0][0]) >= self.cfg.stuck_window_sec:
                        net_move = math.hypot(pose.x - trail[0][1], pose.y - trail[0][2])
                        if net_move < self.cfg.stuck_min_dist:
                            unstuck_count += 1
                            moving = False
                            sprinting = False
                            trail.clear()
                            if unstuck_count > self.cfg.max_unstuck_attempts:
                                logger.error("路点 [%s] 连续脱困 %d 次仍受阻，跳过该路点", label, unstuck_count)
                                return False
                            if not self._execute_unstuck(unstuck_count):
                                return False
                            continue

                if not self.context.wait_interruptible(poll_sec):
                    return False
        finally:
            self._release_movement()

        return False

    def advance_to_next_fish_spot(self) -> Waypoint | None:
        """沿路线顺序导航，自动穿越中间路点直到抵达下一个可钓鱼点（fish_spot / beacon）。"""
        total = len(self.route.positions)
        if total == 0:
            return None

        visited_steps = 0
        max_steps = total + 2
        while not self.context.is_stopped() and visited_steps < max_steps:
            if self.cursor >= total:
                if self.route.info.loop and self.cfg.loop_route:
                    self.cursor = 0
                    logger.info("路线 [%s] 完成一圈循环，从头开始新一轮巡航", self.route.name)
                else:
                    logger.info("路线 [%s] 全部钓点已访问完毕", self.route.name)
                    return None

            wp = self.route.positions[self.cursor]
            self.cursor += 1
            visited_steps += 1

            ok = self.navigate_to_waypoint(wp)
            if not ok:
                if self.context.is_stopped():
                    return None
                # 单个路点失败时继续尝试后续路点，增强无人值守鲁棒性
                continue

            if wp.type in {"fish_spot", "beacon"} or wp.action.strip().lower() == "fish":
                self.current_spot = wp
                self.spot_catches = 0
                self.context.stats.spots_visited += 1
                self.context.publish_state()
                return wp

        return None

    def run_full_route(self) -> bool:
        """纯寻路模式：完整跑完路线中所有路径点。"""
        total = len(self.route.positions)
        if total == 0:
            return False
        while not self.context.is_stopped():
            for idx, wp in enumerate(self.route.positions):
                if self.context.is_stopped():
                    return False
                self.cursor = idx + 1
                self.navigate_to_waypoint(wp)
            if not (self.route.info.loop and self.cfg.loop_route):
                break
        return not self.context.is_stopped()
