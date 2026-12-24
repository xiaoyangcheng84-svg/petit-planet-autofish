"""《星布谷地》无常驻小地图实机专用的双模视觉自动寻路器：
1. 面海切线海岸线自动巡航寻路（CoastlineVisualNavigator）：
   - 面朝海面扫鱼，按岸线斜率转镜，使用左右横移和前后微调控制离岸距离。
   - 首次发现鱼影时制动，复核通过后才锁定。
   - 内置帧差视觉停滞检测，遇桥直接折返，遇到礁石或树墙时短步绕障并复核海面；
2. 大地图瞬时校位器（WorldMapPeekLocalizer）：匹配远航星全岛拼接底图获取全局坐标。
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import time
import threading
from typing import Any

import cv2
import numpy as np

from petit_fish.core.config import NavigationConfig, resolve_project_path
from petit_fish.core.types import FishingMode, Frame, OverlayBox, PixelRect, Pose2D
from petit_fish.fishing.food import can_eat, eat_food
from petit_fish.vision.day_sea import daylight_water
from petit_fish.vision.fish_shadow import PATROL_SCAN_BOTTOM
from petit_fish.vision.fishing_hud import Hud, classify_hud, low_stamina_hud
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.pier import PierView, inspect_pier
from petit_fish.vision.sand import SandEdge, detect_sand_edge, sand_ahead

logger = logging.getLogger("petit_fish.nav.coastline")


class CoastlineVisualNavigator:
    """《星布谷地》实机环岛海岸线纯视觉自动寻路控制器（保持面海视野 + 切线奔跑 + 防撞墙脱困）。"""

    def __init__(self, context: Any, direction: str = "clockwise") -> None:
        self.context = context
        self.cfg = context.config.navigation
        self.direction = direction  # clockwise（面海向右沿海岸 d 走）| ccw（向左 a 走）
        self._unstuck_level = 0
        self._last_unstuck_time = 0.0
        self._slope = 0.0
        self._last_turn = 0.0
        self._sand_bend_at: float | None = None
        self._sand_bend_turns = 0
        self._reset_sand()
        self._last_status = ""
        self._last_sea_side = 1 if direction == "clockwise" else -1
        self._anchor_sig: np.ndarray | None = None
        self._anchor_time: float | None = None
        self._progress_sig: np.ndarray | None = None
        self._progress_time: float | None = None
        self._progress_move_sec: float = 0.0
        self._progress_last_ts: float | None = None
        self._smooth_run_since: float | None = None
        self._returning = False
        self._forward_until = 0.
        self._forward_allowed = 0.
        self._last_approach: tuple[float, float, int] | None = None
        self._slide_until = 0.
        self._pier_cooldown = 0.
        self._pier_latched = False
        self._pier_clear_since: float | None = None
        self._pier_travel = 0.
        self._push_history: list[tuple[float, float, np.ndarray]] = []
        self._mixed_pushes: list[tuple[float, float, np.ndarray]] = []
        self._mixed_until = 0.
        self._recent_shore: tuple[float, float] | None = None
        self._slide_start_y = 0.
        self._back_allowed = 0.
        self._step_land_streak = 0
        self._last_water_at = -math.inf
        self._verify_water = False
        self._seek_steps = 0
        self._idle_turns = 0
        self._turn_damp = 1.0
        self._recover_rounds = 0
        self._inland_runs = 0
        self._last_backed_at = -math.inf
        self._travel_since: float | None = None
        self._travel_accum = 0.0
        self._travel_last_ts: float | None = None
        self._prior_yaw = 0
        self._water_streak = 0
        self._seek_origin = None
        self._left_origin = False
        self._timer_lock = threading.Lock()
        self._forward_timer: threading.Timer | None = None

    @staticmethod
    def _scene_signature(bgr: np.ndarray) -> np.ndarray:
        """提取去除顶/底 HUD 与中心人物区域后的 160x100 模糊灰度地形图，用于跨秒级锚点停滞比对。"""
        small = cv2.resize(bgr, (160, 100), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        # 屏蔽顶部任务/活动栏、底部按键/体力栏与画面中央角色身体，仅留真实地表/栈桥/礁石纹理
        sig = gray[14:86, 6:154].copy()
        sig[26:62, 58:90] = int(np.median(sig))
        return sig

    @staticmethod
    def _scene_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """用归一化互相关 (NCC) 计算两帧地形相似度，容忍 ±12px 视角微抖与水波闪光。"""
        h, w = sig_a.shape[:2]
        pad_y, pad_x = 10, 12
        if h <= 2 * pad_y + 8 or w <= 2 * pad_x + 8:
            return 0.0
        tpl = sig_a[pad_y : h - pad_y, pad_x : w - pad_x]
        if float(np.std(tpl)) < 2.0 or float(np.std(sig_b)) < 2.0:
            return 1.0 if float(np.mean(cv2.absdiff(sig_a, sig_b))) < 3.0 else 0.0
        res = cv2.matchTemplate(sig_b, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return float(max_val)

    def _release_keys(self) -> None:
        self._cancel_forward_timer()
        self._forward_until = 0.
        inp = self.context.input
        for k in (
            self.cfg.move_forward_key,
            self.cfg.move_back_key,
            self.cfg.move_left_key,
            self.cfg.move_right_key,
            self.cfg.sprint_key,
        ):
            try:
                inp.key_up(k)
            except Exception:
                pass

    def _hold_keys(self, keys: list[str], duration_sec: float, with_sprint: bool = True, jump_after: float | None = None) -> bool:
        inp = self.context.input
        active: list[str] = []
        try:
            for k in keys:
                if k == self.cfg.move_forward_key:
                    self._start_forward()
                else:
                    inp.key_down(k)
                active.append(k)
            if with_sprint and self.cfg.use_sprint:
                inp.key_down(self.cfg.sprint_key)
                active.append(self.cfg.sprint_key)
            if jump_after is not None and 0.0 < jump_after < duration_sec:
                if not self.context.wait_interruptible(jump_after):
                    return False
                inp.press_key(self.cfg.jump_key, hold_ms=70)
                return self.context.wait_interruptible(max(0.05, duration_sec - jump_after))
            return self.context.wait_interruptible(duration_sec)
        finally:
            for k in reversed(active):
                try:
                    if k == self.cfg.move_forward_key:
                        self._cancel_forward_timer()
                    inp.key_up(k)
                except Exception:
                    pass

    def _reset_motion(self) -> None:
        self._anchor_sig = None
        self._anchor_time = None
        self._forward_until = 0.

    def _reset_progress(self) -> None:
        self._progress_sig = None
        self._progress_time = None
        self._progress_move_sec = 0.0
        self._progress_last_ts = None

    def _check_stalled_progress(self, frame: Frame, obs: Any, now: float, moving: bool) -> float | None:
        """跨 CHECK_SEA 冷却与 5.5s 巡逻周期追踪累计有效位移，专治凹湾/空气墙处短步往复拉锯。"""
        if not obs.has_water or obs.water_ratio < .075:
            self._reset_progress()
            return None
        if self._progress_last_ts is not None and now - self._progress_last_ts > 3.0:
            # 刚结束钓鱼、暂停或长时间未移动时重建锚点，不跨钓鱼周期比对
            self._reset_progress()
        dt = 0.0 if self._progress_last_ts is None else min(0.25, max(0.0, now - self._progress_last_ts))
        self._progress_last_ts = now
        if not moving:
            return None
        if self._progress_sig is None or self._progress_time is None:
            self._progress_sig = self._scene_signature(frame.image)
            self._progress_time = now
            self._progress_move_sec = 0.0
            return None
        self._progress_move_sec += dt
        if self._progress_move_sec < 2.4 or now - self._progress_time < 4.2:
            return None
        cur_sig = self._scene_signature(frame.image)
        sim = self._scene_similarity(self._progress_sig, cur_sig)
        if sim >= .80:
            return sim
        # 画面已产生真实沿岸位移，滚动刷新进度锚点；仅远离上次遇障超过 14s 才清零受阻等级，避免退步再顶墙反复重置
        self._progress_sig = cur_sig
        self._progress_time = now
        self._progress_move_sec = 0.0
        if now - self._last_unstuck_time >= 14.0:
            self._unstuck_level = 0
        return None

    def _sand_nearby(self, view: PierView | None) -> bool:
        return (view is not None and self.cfg.sand_guide
                and self.context.config.mode == FishingMode.PATROL
                and view.sand >= .10
                and not (view.visible or view.dock or view.on_deck or view.rail_exit))

    def _beach_recovery(self, frame: Frame | None) -> bool:
        if frame is None or not self.cfg.sand_guide or self.context.config.mode != FishingMode.PATROL:
            return False
        return self._sand_nearby(inspect_pier(frame.image, self.direction == "clockwise"))

    def _unstuck_hop(self, obs: Any = None, frame: Frame | None = None) -> bool:
        """只对持续移动却没有位移的情况绕障。先保留原方向绕过礁石/凹湾，连续 3 次均失败再沿开阔岸反向。"""
        self._release_keys()
        self._reset_motion()
        self._reset_progress()
        self._smooth_run_since = None
        if obs is None or not obs.has_water or obs.water_ratio < .075:
            logger.info("海面不可见，停止绕障并原地转镜")
            return True
        now_u = time.perf_counter()
        self._last_unstuck_time = now_u
        self.context.stats.unstuck_recoveries += 1
        self.context.publish_state()
        self._unstuck_level += 1
        reversed_dir = False
        if self._unstuck_level >= min(3, max(2, self.cfg.max_unstuck_attempts)):
            self.direction = "ccw" if self.direction == "clockwise" else "clockwise"
            self._unstuck_level = 0
            self._returning = False
            self._last_approach = None
            self._slide_until = 0.
            self._forward_allowed = max(self._forward_allowed, now_u + 1.15)
            reversed_dir = True
            logger.info("连续受阻，沿原岸反向巡逻 %s", self.direction)
        side = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
        forward = self.cfg.move_forward_key
        if self._beach_recovery(frame):
            # 退向陆地后再盲走一整段容易越过干湿线。每次只移一小步，交回逐帧巡航。
            self._slide_until = 0.
            self.context.character_facing = "unknown"
            logger.info("沙滩受阻，沿岸短移后复查干湿线")
            return self._hold_keys([side], .18, with_sprint=False)
        # 优先保持原方向绕开障碍：Level 1 贴岸跃过或凹湾轻退；Level 2 深度斜退绕大礁石/凹角；Level 3 才反转方向。
        close = obs.coast_y_center_norm >= .34
        ahead = obs.coast_y_right if self.direction == "clockwise" else obs.coast_y_left
        cove_ahead = ahead is not None and ahead >= .46
        keys = [side]
        coast_fitted = getattr(obs, "coast_fitted", True)
        flat_fallback = (not coast_fitted) or (abs(obs.coast_slope_deg) < .05 and obs.coast_y_center_norm >= .64)
        can_back = (not flat_fallback) and obs.water_ratio >= .35 and abs(obs.coast_slope_deg) <= 25.0
        if can_back and not reversed_dir and (self._unstuck_level == 2 or cove_ahead):
            if close or cove_ahead or obs.water_ratio >= .16:
                keys.append(self.cfg.move_back_key)
        elif not reversed_dir and not close and self._unstuck_level != 3 and now_u >= self._forward_allowed:
            keys.append(forward)
            self._forward_allowed = now_u + self._FORWARD_SEC + self._REST_SEC
        backed = self.cfg.move_back_key in keys
        back_sec = .68 if self._unstuck_level == 2 else .50
        logger.info("遇障短步绕行(L%d) %s 海面=%.0f%%", self._unstuck_level, "+".join(keys), obs.water_ratio*100)
        self.context.character_facing = "unknown"
        if not self._hold_keys(keys, back_sec if backed else (.48 if reversed_dir else .36), with_sprint=False,
                               jump_after=.09 if not backed else None):
            return False
        if backed:
            # 轻退离岸后短暂抑制 W，确保紧接着的横向绕行能真正滑过礁石/凹湾而不被 W 拉回死角
            now_after = time.perf_counter()
            self._last_backed_at = now_after
            self._forward_allowed = max(self._forward_allowed, now_after + 1.4)
            self._returning = False
        if frame is None:
            return True
        probe = self.context.grab_frame()
        if probe is None or classify_hud(probe) != Hud.READY:
            return False
        after = self.context.fish_detector.extract_coastline(probe)
        # 仅在海面真正消失或极度退远（<8% 或 y<0.16）时才中断侧移；轻退后海面略缩小属正常绕障空间，必须完成横移滑出！
        if not after.has_water or after.water_ratio < .08 or after.coast_y_center_norm < .16:
            self._returning = True
            logger.info("绕障后水面缩小，停止横移并重新对海")
            return True
        if abs(after.water_center_norm[0] - .53) > .24:
            return True
        glide_sec = .52 if reversed_dir else .60
        if backed:
            glide_sec = 1.05 if self._unstuck_level == 2 else .85
        return self._hold_keys([side], glide_sec, with_sprint=False, jump_after=.16)

    def _repeat_approach(self, frame: Frame, now: float, y: float, *, history=None) -> bool:
        """比较每次实际按下前进键时的位置。中途松键、短移和扫描不清空记录。"""
        sig = self._scene_signature(frame.image)
        if history is None:
            history = self._push_history
        recent = [(t, level, anchor) for t, level, anchor in history if now-t < 8.]
        matches = sum(1 for t, level, anchor in recent if now-t > 1.
                      and abs(y-level) < .055 and self._scene_similarity(anchor, sig) >= .80)
        history[:] = recent[-4:] + [(now, y, sig)]
        return matches >= 2

    def _mixed_shore(self, obs, view, image, now):
        """白天绿浅滩与沙带交界处，反复靠岸无进展才沿原方向短移。"""
        y = obs.coast_y_center_norm
        ahead = obs.coast_y_right if self.direction == "clockwise" else obs.coast_y_left
        if (image is None or not self._sand_nearby(view) or self._pier_latched
                or now < self._pier_cooldown or self._seek_steps or self._verify_water
                or not obs.has_water or not .15 <= obs.water_ratio <= .35
                or not .24 <= y < self._NEAR or abs(obs.water_center_norm[0]-.53) > .145
                or abs(obs.coast_slope_deg) > 16 or (ahead is not None and ahead < .22)
                or view.grass < .12):
            return False
        h, w = image.shape[:2]
        patch = image[h//8:h//4:8, w//4:3*w//4:8]
        if not patch.size or daylight_water(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)).mean() < 128:
            return False
        edge = detect_sand_edge(image)
        return edge is None or min(edge.center, edge.right if self.direction == "clockwise" else edge.left) >= .67

    @staticmethod
    def _bridge_ahead(view: PierView) -> bool:
        # 仅当桥面、护栏、坡道或行进方向前侧的码头/桥柱出现时折返；
        # 严格位于身后的码头 (dock=True 且 dock_ahead=False) 不再触发反向折返，避免倒回撞桥。
        return bool((view.dock and view.dock_ahead) or view.on_deck or view.rail_exit or view.visible)

    def _bridge_pending(self, view: PierView, now: float, moving: bool) -> bool:
        """折返后须走满冷却期并累计无桥沿岸侧移，彻底离开桥区才解除锁定，杜绝在码头附近 5 秒内往复折返。"""
        seen = self._bridge_ahead(view)
        if self._pier_latched:
            if seen or now < self._pier_cooldown:
                self._pier_clear_since = None
                self._pier_travel = 0.
            elif not moving:
                self._pier_clear_since = None
            else:
                if self._pier_clear_since is not None:
                    self._pier_travel += min(.25, max(0., now-self._pier_clear_since))
                self._pier_clear_since = now
                if self._pier_travel >= 1.40:
                    self._pier_latched = False
            return False
        return seen and now >= self._pier_cooldown

    def reset_turn_state(self, pause_sec: float = 0.0) -> None:
        """退出瞄准/抛竿回到巡逻时清空旧斜率平滑值，防止首帧按转镜前角度反向甩镜。"""
        self._slope = 0.0
        self._sand_bend_at = None
        self._mixed_until = 0.
        self._mixed_pushes.clear()
        self._reset_sand()
        if pause_sec > 0.0:
            self._last_turn = max(self._last_turn, time.perf_counter() + pause_sec)

    @staticmethod
    def _same_bridge(prev: PierView, view: PierView) -> bool:
        """停步后复核同一位置。两处交替闪烁的浪花不能凑成两帧码头。"""
        a, b = prev.evidence, view.evidence
        if (a and b and a.ahead and b.ahead
                and (a.branch == "pontoon") == (b.branch == "pontoon")):
            x, y, w, h = a.box
            u, v, width, height = b.box
            dx = min(x+w, u+width) - max(x, u)
            dy = min(y+h, v+height) - max(y, v)
            if dx >= .34*min(w, width) and dy+6 >= .30*min(h, height):
                return True
        return bool((prev.visible and view.visible) or (prev.on_deck and view.on_deck)
                    or (prev.rail_exit and prev.rail_exit == view.rail_exit))

    def _turn_back(self, *, bridge: bool, view: PierView | None = None, frame: Frame | None = None) -> bool:
        """保持面海镜头，只反转沿岸移动方向。松开上一段的前进和冲刺键。"""
        self._release_keys()
        self._reset_motion()
        self._reset_progress()
        if self.context.is_stopped():
            return False
        self._push_history.clear()
        self._last_approach = self._recent_shore = self._smooth_run_since = None
        self._slide_until = self._slope = 0.
        self._returning = False
        self._unstuck_level = 0
        self.reset_sea_search()
        on_deck_escape = bool(bridge and view is not None and view.on_deck and not view.visible)
        if on_deck_escape and view is not None and view.deck_exit:
            # 已走上木桥面时沿木桥重心侧后退离水下桥，避免继续顶向深海边缘
            right = view.deck_exit > 0
        else:
            right = self.direction != "clockwise"
        self.direction = "clockwise" if right else "ccw"
        self._last_sea_side = 1 if right else -1
        side = self.cfg.move_right_key if right else self.cfg.move_left_key
        self.context.character_facing = "right" if right else "left"
        self._last_status = self.context.stats.current_state = "PIER_RETURN" if bridge else "BLOCKED_RETURN"
        if bridge:
            self._pier_latched = True
            self._pier_clear_since = None
            self._pier_travel = 0.
        else:
            self.context.stats.unstuck_recoveries += 1
        self.context.publish_state()
        if bridge and view is not None:
            tags = [
                t
                for t, ok in (
                    ("ramp", view.visible),
                    ("dock", view.dock and view.dock_ahead),
                    ("deck", view.on_deck),
                    ("rail", bool(view.rail_exit)),
                )
                if ok
            ]
            detail = ""
            evidence = view.evidence if view.dock_ahead else None
            if evidence:
                dist = "-" if evidence.sand_dist is None else f"{evidence.sand_dist:.3f}"
                detail = (f" branch={evidence.branch} box={evidence.box} shape={evidence.shape}"
                          f" edge_density={evidence.edge_density:.3f} sand_dist={dist}")
            if frame is not None:
                try:
                    tag = evidence.branch if evidence else "_".join(tags)
                    path = self.context.archiver.archive_pier(tag, frame.image)
                    if path:
                        detail += f" frame={path.name}"
                except (OSError, cv2.error) as exc:
                    logger.warning("折返截图保存失败，继续巡岸 %s", exc)
            logger.info("看到桥或码头(%s sand=%.0f%% grass=%.0f%%)，沿原岸折返 %s%s",
                        "+".join(tags) or "pier", view.sand*100, view.grass*100, side, detail)
        else:
            logger.info("%s，沿原岸折返 %s", "看到桥或码头" if bridge else "靠岸反复受阻", side)
        now = time.perf_counter()
        self._pier_cooldown = now + (12.0 if bridge else 4.0)
        self._forward_allowed = max(self._forward_allowed, now + 1.25)
        self.context.skip_fish_until = max(self.context.skip_fish_until, now + 1.25)
        if on_deck_escape:
            self._last_backed_at = now
            return self._hold_keys([side, self.cfg.move_back_key], .90, with_sprint=False)
        return self._hold_keys([side], .82 if bridge else .48, with_sprint=False)

    # 限制持续向前的时间。海浪、视角变化或新的扫描节点不能重置冷却。
    _FORWARD_SEC = .48
    _REST_SEC = .82
    _SAND_STEP_SEC = .16

    def _cancel_forward_timer(self) -> None:
        with self._timer_lock:
            if self._forward_timer is not None:
                self._forward_timer.cancel()
                self._forward_timer = None

    def _start_forward(self, duration: float | None = None, *, renew: bool = False) -> None:
        """即使下一帧截图或识别阻塞也松开 W。旧计时器不能松开下一次动作的键。"""
        key = self.cfg.move_forward_key

        def release() -> None:
            with self._timer_lock:
                if self._forward_timer is timer:
                    self._forward_timer = None
                    self.context.input.key_up(key)

        timer = threading.Timer(self._FORWARD_SEC if duration is None else duration, release)
        timer.daemon = True
        with self._timer_lock:
            # 走线只在连续确认路面时续时。若上一次已超时松键，须重新按下。
            if self._forward_timer is not None:
                self._forward_timer.cancel()
            if not renew or self._forward_timer is None:
                self.context.input.key_down(key)
            self._forward_timer = timer
            timer.start()

    _NEAR = .395
    _FAR = .375

    def can_lock_fish(self, obs) -> bool:
        """岸线离得太远时先靠近，避免锁定远鱼后反复进行无效抛竿。"""
        return (obs.has_water and obs.water_ratio >= .06
                and obs.coast_y_center_norm >= (self._NEAR if self._returning else self._FAR))

    def _receding(self, obs) -> bool:
        right = self.direction == "clockwise"
        ahead = obs.coast_y_right if right else obs.coast_y_left
        behind = obs.coast_y_left if right else obs.coast_y_right
        offset = obs.water_center_norm[0] - .53
        slope = self._slope if right else -self._slope
        if ahead is None:
            # 行进侧已无水面（如凹形海滩尽头的草地/蘑菇岬角挡住前侧），水体偏在身后侧即需转镜贴湾
            return (
                slope < -7
                or (right and offset < -.07)
                or (not right and offset > .07)
                or (behind is not None and behind >= .42)
            )
        return ahead < .345 and ahead < obs.coast_y_center_norm - .045

    def coast_controls(self, obs, now: float, view: PierView | None = None,
                       image: np.ndarray | None = None) -> tuple[str, int, bool, str | None]:
        """先判岸线距离，再按可见海面决定是否能横移。只有短步靠岸时使用 W。"""
        self._update_sand(obs, view, image, now)
        if now < self._mixed_until:
            # 继续逐帧扫描，水线后退、进入干沙或遇桥时立即交回常规巡航。
            if (obs.coast_y_center_norm >= self._slide_start_y-.045
                    and self._mixed_shore(obs, view, image, now)):
                return "COAST_SLIDE", 0, True, None
            self._mixed_until = 0.
        status, dx, side, key = self._coast_plan(obs, now, view)
        # 只看到边角水域时 FACE_SEA 和 SEEK_SEA 可相互切换。两者合计限制，
        # 达上限后不进入人工死等，而是返回 RECOVER_SEA 交由巡逻主循环执行全自动脱困对海恢复。
        if status in ("FACE_SEA", "SEEK_SEA"):
            self._travel_since = None
            if self._idle_turns >= self._MAX_IDLE_TURNS:
                self._forward_until = 0.
                return "RECOVER_SEA", 0, False, None
            if dx:
                # 连续 FACE_SEA 出现反向过冲时自动衰减步幅，消除高灵敏度下的左右震荡。
                if status == "FACE_SEA" and self._prior_yaw and (dx * self._prior_yaw < 0):
                    self._turn_damp = max(0.30, self._turn_damp * 0.55)
                self._idle_turns += 1
                # 首次小步试转，避免高灵敏度下越过画面另一侧。
                raw_cap = 38 if self._idle_turns == 1 else max(22, round(82 * self._turn_damp))
                cap = min(self.cfg.max_turn_dx_per_step, raw_cap)
                scaled = round(dx * self._turn_damp) if self._turn_damp < 0.99 else dx
                if scaled == 0:
                    scaled = 10 if dx > 0 else -10
                elif abs(scaled) < 10:
                    scaled = 10 if scaled > 0 else -10
                dx = max(-cap, min(cap, scaled))
        elif side or status in ("RETURN_SEA", "SAND_RETURN"):
            if self._travel_last_ts is None or now - self._travel_last_ts > 1.2:
                self._travel_since = now
                self._travel_accum = 0.0
            else:
                if self._travel_since is None:
                    self._travel_since = now
                self._travel_accum += min(0.30, max(0.0, now - self._travel_last_ts))
            self._travel_last_ts = now
            coast_fitted = getattr(obs, "coast_fitted", True)
            centered_sea = (
                obs.has_water
                and coast_fitted
                and obs.water_ratio >= 0.25
                and abs(obs.water_center_norm[0] - 0.53) <= 0.14
                and abs(obs.coast_slope_deg) <= 18.0
            )
            if (now - self._travel_since >= .35) or self._travel_accum >= .35 or centered_sea:
                self._idle_turns = 0
                self._turn_damp = 1.0
            # 仅在持续有效移动 >= 1.5s 后才清零恢复轮次，避免单帧假海面把内陆返海永远重置回第 1 轮。
            if (now - self._travel_since >= 1.5) or self._travel_accum >= 1.5:
                self._recover_rounds = 0
                self._inland_runs = 0
            if side and obs.coast_y_center_norm <= .56 and obs.water_ratio <= .72 and self._travel_accum >= .6:
                self._step_land_streak = 0
        else:
            self._travel_since = None
        if dx:
            self._prior_yaw = dx
        if key != self.cfg.move_forward_key:
            self._forward_until = 0.
            return status, dx, side, key
        # 浅滩空气墙可能一直挡着前进，浪花变化又会使地形帧差失效。
        # 两次靠岸均无进展且海面充足时，改为连续长滑行沿岸推进，不再每 0.48s 停步空顶空气墙。
        y = obs.coast_y_center_norm
        can_slide = (y >= .19 and abs(obs.water_center_norm[0]-.53) <= .145
                     and abs(self._slope) < 18 and not self._receding(obs) and not self._sand_ahead)
        if status == "SAND_RETURN" and self._sand_edge is not None:
            # 纠偏过程中不能沿用上次的长横移，尤其是行进侧已经越过干湿线时。
            ahead = self._sand_edge.right if self.direction == "clockwise" else self._sand_edge.left
            if self._sand_dry or ahead < self._sand_edge.center - .025:
                self._slide_until = 0.
                can_slide = False
        if now < self._slide_until and (y < self._slide_start_y - .025 or obs.water_ratio < .085):
            self._slide_until = 0.
        if not self._forward_until and now >= self._forward_allowed and now >= self._slide_until:
            previous = self._last_approach
            attempts = 0
            if previous is not None and now - previous[0] <= 2.8 and abs(y-previous[1]) <= .038:
                attempts = previous[2]
            if attempts >= 2 and can_slide and obs.water_ratio >= .085:
                slide_dur = 1.85 if obs.water_ratio >= .15 and status != "SAND_RETURN" else .48
                self._slide_until = now + slide_dur
                self._slide_start_y = y
                # 海面充足时保留 1 次空气墙记忆，长滑行结束后最多轻探 1 次即可继续连续横移
                self._last_approach = (now + slide_dur, y, 1) if obs.water_ratio >= .15 else None
            else:
                self._last_approach = (now, y, attempts + 1)
        if now < self._slide_until and y >= .19:
            self._forward_until = 0.
            if can_slide and obs.water_ratio >= .085:
                return "COAST_SLIDE", dx, True, None
            return "CHECK_SEA", dx, False, None
        if self._forward_until > now:
            return status, dx, side, key
        if self._forward_until:
            # 已在上一次指令中按下，至少让出一帧，避免慢帧跨过整个冷却期。
            self._forward_until = 0.
        elif now >= self._forward_allowed:
            short = status == "SAND_RETURN"
            if (short and self._sand_ahead and self._mixed_shore(obs, view, image, now)
                    and self._repeat_approach(Frame(image), now, y, history=self._mixed_pushes)):
                self._mixed_pushes.clear()
                self._mixed_until = now + 1.25
                self._slide_start_y = y
                self._last_approach = None
                self._slide_until = 0.
                logger.info("沙草交界连续靠岸无进展，保持方向沿岸横移")
                return "COAST_SLIDE", 0, True, None
            self._forward_until = now + (self._SAND_STEP_SEC if short else self._FORWARD_SEC)
            self._forward_allowed = self._forward_until + (.38 if short else self._REST_SEC)
            return status, dx, side, key
        # 靠岸冷却期也要松开横移，否则弯岸上每走两步就抵消刚才的靠近。
        return "CHECK_SEA", dx, False, None

    _MAX_SEARCH_STEPS = 9
    _MAX_IDLE_TURNS = 13

    def reset_sea_search(self) -> None:
        self._sand_bend_at = None
        self._mixed_until = 0.
        self._mixed_pushes.clear()
        self._reset_sand()
        self._idle_turns = self._prior_yaw = 0
        self._turn_damp = 1.0
        self._travel_since = None
        self._travel_accum = 0.0
        self._travel_last_ts = None
        self._step_land_streak = 0
        self._clear_search()

    def _clear_search(self) -> None:
        self._seek_steps = self._water_streak = 0
        self._seek_origin = None
        self._left_origin = False
        self._last_water_at = -math.inf
        self._verify_water = False

    def _look_for_sea(self, obs, now: float, limit: int):
        """只在失去海面时调用。跨巡逻节点累计转镜，达上限后交由自动恢复流程接管。"""
        self._returning = True
        self._slide_until = 0.
        self._recent_shore = None
        self._slope = 0.
        self._water_streak = 0
        if self._seek_steps >= self._MAX_SEARCH_STEPS:
            return "RECOVER_SEA", 0, False, None
        if now - self._last_turn < .21:
            return "SEEK_SEA", 0, False, None
        # 信号很弱时只用其方位，绝不依赖它判断可以前进。
        if obs.has_water and abs(obs.water_center_norm[0]-.5) > .12:
            self._last_sea_side = 1 if obs.water_center_norm[0] > .5 else -1
        elif not self._seek_steps and self._prior_yaw and now - self._last_turn < .85:
            # 刚才转镜后丢了水，先退回上一视角，避免继续向陆地转。
            self._last_sea_side = -1 if self._prior_yaw > 0 else 1
        self._last_turn = now
        self._seek_steps += 1
        step = min(limit, max(18, round(16*self.cfg.yaw_px_per_deg)))
        return "SEEK_SEA", self._last_sea_side * step, False, None

    def _check_sweep(self, image: np.ndarray) -> None:
        """画面重新回到初始方向或镜头根本没有移动时，提前结束搜索。"""
        if self._seek_steps >= self._MAX_SEARCH_STEPS:
            return
        current = self._scene_signature(image)
        if self._seek_origin is None:
            self._seek_origin = current
            return
        similarity = self._scene_similarity(self._seek_origin, current)
        if similarity < .65:
            self._left_origin = True
        if (self._left_origin and self._seek_steps >= 8 and similarity > .92
                or not self._left_origin and self._seek_steps >= 6 and similarity > .986):
            self._seek_steps = self._MAX_SEARCH_STEPS

    def _reset_sand(self) -> None:
        self._sand_ahead = False
        self._sand_sample: tuple[float, SandEdge] | None = None
        self._sand_edge: SandEdge | None = None
        self._sand_dry = False
        self._sand_wait_until = 0.

    def _update_sand(self, obs, view, image, now):
        # 只有实机沿海巡钓使用此约束。桥、草地和寻海阶段完全交还原逻辑。
        self._sand_ahead = False
        if (image is None or not self._sand_nearby(view)
                or not obs.has_water or obs.water_ratio < .10 or self._seek_steps):
            self._reset_sand()
            return
        if view.grass >= .12 or view.sand < .20:
            self._reset_sand()
            # 绿色浅滩也会计入草地比例。只在确实看见海面和单侧沙带时处理。
            self._sand_ahead = sand_ahead(image, self.direction == "clockwise")
            return
        edge = detect_sand_edge(image)
        last, self._sand_sample = self._sand_sample, (now, edge) if edge else None
        self._sand_edge = None
        ahead = (edge.right if self.direction == "clockwise" else edge.left) if edge else None
        if edge and last is None and min(edge.center, ahead) < .675 and now > self._sand_wait_until + .45:
            # 首次看到脚下可能已越界时，只刹车一帧，复核后才发方向键。
            self._sand_wait_until = max(self._sand_wait_until, now+.08)
        if (not edge or not last or not 0 < now-last[0] <= .4
                or abs(edge.center-last[1].center) > .065
                or abs(edge.slope_deg-last[1].slope_deg) > 12):
            if now >= self._sand_wait_until:
                self._sand_dry = False
            return
        self._sand_edge = edge
        # 角色落脚点约在屏高 65%。回到湿沙后留出余量，避免在边界反复启停。
        self._sand_dry = edge.center < (.705 if self._sand_dry else .675)
        self._sand_wait_until = now + .18

    def _sand_plan(self, obs, now, right, offset):
        edge = self._sand_edge
        if edge is None:
            # 刚才明确可见的沙线突然被浪盖住，先制动，绝不用旧斜率继续走。
            return ("CHECK_SEA", 0, False, None) if now < self._sand_wait_until else None
        y = obs.coast_y_center_norm
        if abs(offset) > .145 or abs(obs.coast_slope_deg) > 26:
            return None
        ahead = edge.right if right else edge.left
        toward_dry = ahead < .675 and ahead < edge.center-.025
        # 浪峰会把海面边缘推到脚后。已复核的干湿线仍能约束移动方向。
        if not (self._sand_dry or toward_dry) and (
                abs(obs.coast_slope_deg-edge.slope_deg) > 21
                or not .24 <= y <= min(.59, edge.center-.045) or obs.water_ratio > .77):
            return None
        turn = .75*edge.slope_deg + .25*self._slope
        dx = 0
        if abs(turn) > 4.5 and now-self._last_turn >= .14:
            limit = min(42, self.cfg.max_turn_dx_per_step)
            dx = max(-limit, min(limit, round(turn*self.cfg.yaw_px_per_deg)))
            self._last_turn = now
        # 快走出湿沙时先把镜头转到与沙线垂直，再短步靠海，禁止直接按 S 退向陆地。
        if abs(turn) >= 18 or (toward_dry and abs(turn) >= 8):
            return "FACE_SEA", dx, False, None
        if self._sand_dry or toward_dry:
            self._returning = True
            return "SAND_RETURN", dx, False, self.cfg.move_forward_key
        self._returning = False
        self._last_approach = None
        self._slide_until = 0.
        slow = min(ahead, edge.center) < .75 or abs(turn) > 5 or y < .415
        return ("SAND_FOLLOW" if slow else "COAST_RUN"), dx, True, None

    def _coast_plan(self, obs, now: float, view: PierView | None = None) -> tuple[str, int, bool, str | None]:
        limit = self.cfg.max_turn_dx_per_step
        previous_bend, self._sand_bend_at = self._sand_bend_at, None
        if not obs.has_water or obs.water_ratio < .048:
            # 浪花或曝光突变可使单帧水面消失。先松键复核，不沿旧方向盲走或转镜。
            if not self._seek_steps and now - self._last_water_at < .36:
                self._verify_water = True
                return "CHECK_SEA", 0, False, None
            self._verify_water = False
            return self._look_for_sea(obs, now, limit)
        if self._verify_water:
            self._verify_water = False
            return "CHECK_SEA", 0, False, None
        if obs.water_ratio >= .10:
            self._last_water_at = now

        if self._seek_steps:
            self._water_streak += 1
            # 浅滩浪花闪烁一帧时允许继续之前的横移，靠岸前进仍需复核。
            brief_wave = self._seek_steps == 1 and now < self._slide_until and obs.water_ratio >= .10
            if self._water_streak < 2 and not brief_wave:
                return "CHECK_SEA", 0, False, None
            # 偶尔闪过的边缘亮斑不应让搜索预算重新计数。
            if (obs.water_ratio >= .10 and abs(obs.water_center_norm[0]-.53) <= .19) or self._water_streak >= 4:
                self._clear_search()
                self._last_water_at = now

        offset = obs.water_center_norm[0] - .53
        if abs(offset) > .085:
            self._last_sea_side = 1 if offset > 0 else -1
        self._slope = .36*self._slope + .64*obs.coast_slope_deg
        y = obs.coast_y_center_norm
        # 看行进侧的弯岸，也看最近一段横移中水线是否持续后退。
        # 角色已离岸时停止横移，恢复至较近的位置才放行，避免在边界反复切换。
        recent = self._recent_shore
        if recent is None or now - recent[0] > .95 or y >= recent[1]:
            recent = self._recent_shore = (now, y)
        falling = recent[1] - y >= .045
        bend = self._receding(obs)
        right = self.direction == "clockwise"
        ahead = obs.coast_y_right if right else obs.coast_y_left
        behind = obs.coast_y_left if right else obs.coast_y_right
        if self._sand_ahead and abs(offset) <= .145 and .24 <= y <= .58:
            self._slide_until = 0.
            if abs(offset) <= .08 and abs(obs.coast_slope_deg) < 12 and y < .43:
                self._returning = True
                return "SAND_RETURN", 0, False, self.cfg.move_forward_key
            dx = 0
            if now - self._last_turn >= .14:
                direction = (1 if offset > 0 else -1) if abs(offset) > .08 else (-1 if right else 1)
                dx = direction*min(limit, 38)
                self._last_turn = now
            return "FACE_SEA", dx, False, None
        # 圆凸沙角：前侧水线绕向脚边，后侧仍为较平的沙岸。排除直斜岸、栈桥和草地。
        sign = 1 if right else -1
        if (view is not None and view.sand >= .22 and view.grass < .12
                and not (view.visible or view.dock or view.rail_exit or view.on_deck)
                and obs.coast_fitted and .23 <= obs.water_ratio <= .72
                and .31 <= y <= .56 and offset*sign >= -.035 and obs.coast_slope_deg*sign >= 11
                and ahead is not None and behind is not None and .22 <= behind <= .46
                and ahead >= .48 and ahead-behind >= .14 and ahead-y >= .065
                and (ahead-y)-(y-behind) >= .04):
            self._sand_bend_at = now
            if previous_bend is None or now - previous_bend > .45:
                self._sand_bend_turns = 0
                return "CHECK_SEA", 0, False, None
            if self._sand_bend_turns < 4:
                self._returning = False
                self._slide_until = 0.
                self._last_approach = self._recent_shore = None
                dx = 0
                if now - self._last_turn >= .14:
                    dx = sign * min(limit, 54, max(12, round(abs(obs.coast_slope_deg)*self.cfg.yaw_px_per_deg)))
                    self._last_turn = now
                    self._sand_bend_turns += 1
                return "FACE_SEA", dx, False, None
        # 1) 行进侧岸线已内凹贴近脚边（V 形凹湾），或近岸大浪单帧退潮但侧边浪线仍贴脚时，绝不按 W 往前硬凑
        cove_pinned = (ahead is not None and ahead >= .48 and y >= .32 and obs.water_ratio >= .32)
        nearshore_wave_hold = (
            obs.water_ratio >= .36
            and y >= .32
            and max(obs.coast_y_left or 0., obs.coast_y_right or 0.) >= .47
        )
        # 2) 凹形海滩尽头草地/蘑菇岬角挡住行进侧 (ahead is None) 而水体偏在身后侧时，应原地快转镜头贴湾，绝不按 W 冲上草地
        concave_headland = (
            ahead is None
            and obs.water_ratio >= .10
            and ((behind is not None and behind >= .34) or (right and offset < -.08) or (not right and offset > .08))
        )
        if not concave_headland:
            guided = self._sand_plan(obs, now, right, offset)
            if guided is not None:
                return guided
        if y >= self._NEAR or cove_pinned or nearshore_wave_hold:
            self._returning = False
            self._last_approach = None
            self._slide_until = 0.
        elif (y < self._FAR or falling) and not concave_headland:
            # 注意：行进侧弯岸后退 (bend) 只需停横移转镜贴湾 (FACE_SEA)，绝不能把角色切进 RETURN_SEA 按 W 空顶空气墙！
            self._returning = True
        elif concave_headland:
            self._returning = False

        turn = self._slope
        if abs(offset) > (.08 if self._returning else .12):
            turn = offset * 155
        elif not self._returning and bend:
            cove_turn = (-16.0 if right else 16.0) + offset * 130.0
            turn = min(turn, cove_turn) if right else max(turn, cove_turn)
        elif not self._returning and cove_pinned and ((right and offset > .05) or (not right and offset < -.05)):
            inward_turn = (15.0 if right else -15.0) + offset * 135.0
            turn = max(turn, inward_turn) if right else min(turn, inward_turn)

        hard_face = abs(offset) > (.155 if self._returning else .185) or abs(turn) > 30
        cove_face = not self._returning and (
            (bend and y < .47)
            or (cove_pinned and (abs(offset) > .105 or abs(turn) > 13))
            or (concave_headland and ((right and offset < -.04) or (not right and offset > .04)))
        )
        dx = 0
        turn_interval = .15 if hard_face or cove_face else .115
        if abs(turn) > 4 and now - self._last_turn >= turn_interval:
            dx = round(max(-limit, min(limit, turn * self.cfg.yaw_px_per_deg * 1.2)))
            self._last_turn = now
        if hard_face:
            return "FACE_SEA", dx, False, None
        coast_fitted = getattr(obs, "coast_fitted", True)
        flat_fallback = (not coast_fitted) or (abs(obs.coast_slope_deg) < .05 and y >= .64)
        if y > .59 or obs.water_ratio > .77:
            # 浪头冲到脚下但干沙就在身后，后退会越界。保持沿岸慢行，等水线退去。
            if self._sand_nearby(view):
                return "COAST_SLIDE", dx, True, None
            # 低海面占比或陡斜岸边（常见于码头/桥墩/急弯）禁止按 S 倒退，避免越退越往内陆走。
            if flat_fallback or (obs.water_ratio <= .77 and (obs.water_ratio < .35 or abs(obs.coast_slope_deg) > 22.0)):
                # 检测框内只见纯水、未拟合出真实岸线（y 为 0.68/0.81 兜底值或平斜率高台兜底）
                # 严禁按 S 倒退导致丢海进入 STEP_LAND ↔ 360°寻海死循环，改为沿岸侧移寻找真实岸线。
                return "COAST_SLIDE", dx, True, None
            if self._step_land_streak >= 2:
                # 两次后退后必须看到水线回落并沿岸走出一段，不能只靠等待反复解锁 S。
                return "COAST_SLIDE", dx, True, None
            if now < self._back_allowed:
                return "CHECK_SEA", dx, False, None
            self._back_allowed = now + .75
            self._step_land_streak += 1
            return "STEP_LAND", dx, False, self.cfg.move_back_key
        if self._returning:
            return "RETURN_SEA", dx, False, self.cfg.move_forward_key
        if cove_face:
            # 两侧岸线都在眼前时，顺着斜岸慢走并转镜。前方断岸或正远离海时仍停步。
            if (cove_pinned and not bend and not falling and y >= .42
                    and behind is not None and behind >= .34 and abs(offset) <= .115
                    and abs(self._slope) <= 23 and abs(turn) <= 30):
                return "COAST_SLIDE", dx, True, None
            return "FACE_SEA", dx, False, None
        if obs.water_ratio < .30 or bend or falling or y < .415:
            return "COAST_SLIDE", dx, True, None
        if self._sand_nearby(view) and self._sand_edge is None and (falling or abs(self._slope) > 4):
            return "COAST_SLIDE", dx, True, None
        return "COAST_RUN", dx, True, None

    def _center_sea_damped(self, max_steps: int = 6) -> bool:
        """在可见海面下执行带过冲阻尼的闭环对海微调，快速将海面中心收拢至画面中轴。"""
        inp = self.context.input
        damp = 1.0
        prior_dx = 0
        for _ in range(max_steps):
            if self.context.is_stopped():
                return False
            probe = self.context.grab_frame()
            if probe is None:
                return False
            if self.context.is_live and classify_hud(probe) != Hud.READY:
                return False
            cur = self.context.fish_detector.extract_coastline(probe)
            if not cur.has_water or cur.water_ratio < .08:
                return False
            offset = cur.water_center_norm[0] - .53
            if abs(offset) <= .14 and abs(cur.coast_slope_deg) <= 24.0:
                self._slope = cur.coast_slope_deg
                return True
            raw = offset * 145.0 * self.cfg.yaw_px_per_deg * 0.78
            if abs(raw) < 12.0:
                raw = (12.0 if offset >= 0 else -12.0) if abs(offset) > .08 else (cur.coast_slope_deg * self.cfg.yaw_px_per_deg * 0.7)
            if prior_dx and raw * prior_dx < 0:
                damp = max(0.32, damp * 0.55)
            cap = min(self.cfg.max_turn_dx_per_step, max(20, round(68 * damp)))
            dx = max(-cap, min(cap, round(raw * damp)))
            if abs(dx) < 8:
                return True
            prior_dx = dx
            inp.move_relative(dx, 0)
            if not self.context.wait_interruptible(.16):
                return False
        return False

    @staticmethod
    def _has_real_coast(obs: Any) -> bool:
        """判定是否看见带有真实岸线边缘的海面（排除草岸/高台仅见纯水面、y 落回 0.68/0.81 兜底值且斜率为 0 的假成功）。"""
        if obs is None or not obs.has_water or obs.water_ratio < .10:
            return False
        if not getattr(obs, "coast_fitted", True):
            return False
        if abs(obs.coast_slope_deg) < .05 and obs.coast_y_center_norm >= .64:
            return False
        return True

    def _auto_recover_sea(self, obs: Any, frame: Frame | None) -> bool:
        """全自动对海恢复（彻底取代人工 WAIT_SEA 死等）：
        1. 海面仍在视野内但因陡弯/折返/震荡未对准 -> 移位离开窄角 + 阻尼对海，立即可续巡；
           连续多轮未脱出时保持同一开阔方向拉长侧移，不再每轮左右来回切换原地打转。
        2. 海面完全丢失 -> 先朝反方向执行闭环 360° 巡扫，要求看到真实岸线才判定成功；
           若整圈只见无岸线纯水面则侧移寻找岸线；若被树/礁石/坡地遮挡则短步移出遮挡再扫。
        3. 若镜头无响应或连续 3 轮全向均无海面 -> 退避等待并持续复核海面与鱼影，到期后自动重试。
        """
        self._release_keys()
        self._reset_motion()
        self._reset_progress()
        self._smooth_run_since = None
        if self.context.is_stopped():
            return False

        self._recover_rounds += 1
        self.context.stats.unstuck_recoveries += 1
        self._last_status = self.context.stats.current_state = "RECOVER_SEA"
        self.context.publish_state()
        inp = self.context.input

        # 分支 1：视野内已有可辨识海面（常见于刚遇桥折返、急弯凹角或 4:3 高敏转镜震荡）
        if obs is not None and obs.has_water and obs.water_ratio >= .08:
            logger.info(
                "连续转镜 %d 步未对准(海面=%.0f%% 岸线=%.2f 斜率=%.1f 拟合=%s)，自动执行移位对海恢复(第 %d 轮)",
                self._idle_turns, obs.water_ratio * 100, obs.coast_y_center_norm,
                obs.coast_slope_deg, getattr(obs, "coast_fitted", True), self._recover_rounds,
            )
            # 仅在第 2 轮及每 3 轮换向一次，避免第 2/3/4... 轮左右来回切方向原地拉锯
            if self._recover_rounds >= 2 and (self._recover_rounds - 2) % 3 == 0:
                self.direction = "ccw" if self.direction == "clockwise" else "clockwise"
                logger.info("自动对海恢复第 %d 轮：切换沿开阔侧 %s 持续脱出窄角", self._recover_rounds, self.direction)
            side = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
            # 未拟合出真实岸线或落回平斜率兜底值时绝不按 S 后退，避免高台/草岸退离海面引发死循环
            coast_fitted = getattr(obs, "coast_fitted", True)
            flat_fallback = (not coast_fitted) or (abs(obs.coast_slope_deg) < .05 and obs.coast_y_center_norm >= .64)
            need_back = (not flat_fallback) and (obs.coast_y_center_norm >= .45 or obs.water_ratio >= .48)
            hold_sec = min(1.15, (.56 if need_back else .52) + .22 * max(0, self._recover_rounds - 1))
            beach = self._beach_recovery(frame)
            if beach:
                need_back = False
                hold_sec = .18
            keys = [side, self.cfg.move_back_key] if need_back else [side]
            self.context.character_facing = "unknown"
            if not self._hold_keys(keys, hold_sec, with_sprint=False,
                                   jump_after=None if need_back or beach else .12):
                return False
            if need_back:
                now_b = time.perf_counter()
                self._last_backed_at = now_b
                self._forward_allowed = max(self._forward_allowed, now_b + 1.0)
            self._returning = False
            self._slide_until = 0.
            aligned = self._center_sea_damped(max_steps=6)
            self.reset_sea_search()
            if aligned:
                logger.info("自动移位对海恢复成功，继续沿岸巡逻")
                return True
            # 若移位后海面仍在视野但尚未居中，保留 _recover_rounds 累计，下轮将继续拉长同向侧移
            probe = self.context.grab_frame()
            if probe is None:
                return False
            frame = probe
            obs = self.context.fish_detector.extract_coastline(probe)
            if obs.has_water and obs.water_ratio >= .08:
                return True

        # 分支 2：海面不可见 -> 优先向先前失败的反方向做闭环 360° 巡扫（要求锁定真实岸线）
        logger.info("海面暂失，自动启动 360° 巡扫找海(第 %d 轮)", self._recover_rounds)
        sweep_dir = -self._last_sea_side if (self._recover_rounds % 2 == 1) else self._last_sea_side
        if sweep_dir == 0:
            sweep_dir = 1 if self.direction == "clockwise" else -1
        sweep_step = min(self.cfg.max_turn_dx_per_step, max(42, round(24 * self.cfg.yaw_px_per_deg)))
        origin_sig = self._scene_signature(frame.image) if frame is not None else None
        left_origin = False
        camera_stalled = False
        found_real_coast = False
        saw_open_water = False
        confirm_hits = 0

        for step_i in range(16):
            if self.context.is_stopped():
                return False
            inp.move_relative(sweep_dir * sweep_step, 0)
            if not self.context.wait_interruptible(.17):
                return False
            probe = self.context.grab_frame()
            if probe is None:
                return False
            if self.context.is_live and classify_hud(probe) != Hud.READY:
                return False
            cur_obs = self.context.fish_detector.extract_coastline(probe)
            if self._has_real_coast(cur_obs):
                confirm_hits += 1
                # 停步复核一帧避免天空/树叶瞬闪误判，且复核帧同样必须见到真实岸线
                if confirm_hits == 1:
                    if not self.context.wait_interruptible(.09):
                        return False
                    reprobe = self.context.grab_frame()
                    if reprobe is not None:
                        re_obs = self.context.fish_detector.extract_coastline(reprobe)
                        if self._has_real_coast(re_obs):
                            found_real_coast = True
                            self._last_sea_side = sweep_dir
                            break
                else:
                    found_real_coast = True
                    self._last_sea_side = sweep_dir
                    break
            else:
                confirm_hits = 0
                if cur_obs.has_water and cur_obs.water_ratio >= .10:
                    saw_open_water = True
                    self._last_sea_side = sweep_dir

            cur_sig = self._scene_signature(probe.image)
            if origin_sig is None:
                origin_sig = cur_sig
            else:
                sim = self._scene_similarity(origin_sig, cur_sig)
                if sim < .65:
                    left_origin = True
                if not left_origin and step_i >= 5 and sim > .985:
                    camera_stalled = True
                    break
                if left_origin and step_i >= 10 and sim > .92:
                    break

        if found_real_coast:
            self._center_sea_damped(max_steps=5)
            self._inland_runs = 0
            self.reset_sea_search()
            logger.info("360° 自动寻海成功，已重新对准真实岸线")
            return True

        if saw_open_water and not camera_stalled:
            side = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
            logger.info("360° 巡扫仅见无岸线纯水面，自动侧移 %s 脱离草岸/高台寻找真实岸线", side)
            self.context.character_facing = "unknown"
            if not self._hold_keys([side], .85, with_sprint=False, jump_after=.14):
                return False
            self.reset_sea_search()
            return True

        # 若镜头转动正常但 360° 均未见海（如误退上岸进入树林/坡地/内陆）：
        # 绝不原地左右切方向各走 0.65s 互相抵消；改为沿岛屿外向直线奔跑脱出，每 0.18s 复查海面，一见海立刻刹车！
        if not camera_stalled:
            self._inland_runs += 1
            now_r = time.perf_counter()
            side = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
            if self._inland_runs == 1 and now_r - self._last_backed_at < 15.0:
                hop_keys = [self.cfg.move_forward_key]
                hop_sec = .95
                use_sprint = False
            elif self._inland_runs == 1:
                hop_keys = [side, self.cfg.move_forward_key]
                hop_sec = 1.05
                use_sprint = False
            else:
                # 连续多轮仍未见海：说明已深入岸上内陆。每轮顺时针偏转约 85° 换一个朝向并持续向前跑向海边（环形岛必遇海岸）
                yaw_steps = 3 if self._inland_runs <= 3 else 4
                for _ in range(yaw_steps):
                    inp.move_relative(sweep_dir * sweep_step, 0)
                    if not self.context.wait_interruptible(.10):
                        return False
                hop_keys = [self.cfg.move_forward_key]
                hop_sec = min(3.6, 1.8 + 0.55 * (self._inland_runs - 1))
                use_sprint = bool(self.cfg.use_sprint)
            logger.info(
                "360° 巡扫未见海面(内陆返海第 %d 轮)，自动向 %s 持续移动(最长 %.1fs) 直至重见海面",
                self._inland_runs, "+".join(hop_keys), hop_sec,
            )
            self.context.character_facing = "unknown"
            ok_run, saw_sea = self._inland_escape_run(hop_keys, hop_sec, with_sprint=use_sprint)
            if not ok_run:
                return False
            if saw_sea:
                self._center_sea_damped(max_steps=5)
                self._inland_runs = 0
                self._recover_rounds = 0
                logger.info("内陆返海脱困成功，已重见海面并恢复沿岸巡逻")
            self.reset_sea_search()
            if not saw_sea and self._inland_runs % 5 == 0:
                if not self.context.wait_interruptible(2.0):
                    return False
            return True

        # 镜头完全未响应（可能窗口遮挡/弹窗）：温和退避并持续复核海面，到期后自动重试
        backoff = min(6.0, 2.0 * self._recover_rounds)
        logger.warning(
            "自动寻海第 %d 轮镜头无响应，暂停 %.1fs 并持续复核后自动重试",
            self._recover_rounds, backoff,
        )
        end_t = time.perf_counter() + backoff
        while time.perf_counter() < end_t:
            if self.context.is_stopped():
                return False
            probe = self.context.grab_frame()
            if probe is not None:
                if self.context.is_live and classify_hud(probe) != Hud.READY:
                    return False
                re_obs = self.context.fish_detector.extract_coastline(probe)
                if re_obs.has_water and re_obs.water_ratio >= .10:
                    logger.info("退避复核期间检测到海面(%.0f%%)，立即恢复自动巡逻", re_obs.water_ratio * 100)
                    self._recover_rounds = 0
                    self._inland_runs = 0
                    self.reset_sea_search()
                    return True
            if not self.context.wait_interruptible(.25):
                return False
        self._recover_rounds = min(self._recover_rounds, 2)
        self.reset_sea_search()
        return True

    def _inland_escape_run(
        self,
        keys: list[str],
        max_sec: float,
        *,
        with_sprint: bool = False,
    ) -> tuple[bool, bool]:
        """内陆返海脱困奔跑：分段按住移动并每 0.18s 复查海面，一见海面立即松键停止；若顶墙停滞提前中止换向。"""
        inp = self.context.input
        t0 = time.perf_counter()
        deadline = t0 + max(0.2, max_sec)
        max_iters = max(2, int(math.ceil(max_sec / 0.18)) + 1)
        jumped = False
        anchor_sig: np.ndarray | None = None
        anchor_ts = t0
        saw_sea = False
        try:
            for k in keys:
                inp.key_down(k)
            if with_sprint:
                inp.key_down(self.cfg.sprint_key)
            for step_idx in range(max_iters):
                if self.context.is_stopped() or time.perf_counter() >= deadline:
                    break
                now = time.perf_counter()
                if not jumped and (now - t0 >= .16 or step_idx >= 1):
                    inp.press_key(self.cfg.jump_key, hold_ms=70)
                    jumped = True
                if not self.context.wait_interruptible(min(.18, max(.02, deadline - time.perf_counter()))):
                    return False, False
                probe = self.context.grab_frame()
                if probe is None:
                    break
                if self.context.is_live and classify_hud(probe) != Hud.READY:
                    return False, False
                cur_obs = self.context.fish_detector.extract_coastline(probe)
                if cur_obs.has_water and cur_obs.water_ratio >= .09:
                    saw_sea = True
                    break
                sig = self._scene_signature(probe.image)
                if anchor_sig is None:
                    anchor_sig = sig
                    anchor_ts = time.perf_counter()
                elif time.perf_counter() - anchor_ts >= .95:
                    if self._scene_similarity(anchor_sig, sig) >= .91:
                        logger.info("内陆返海前方遇阻，提前停步换向继续找海")
                        break
                    anchor_sig = sig
                    anchor_ts = time.perf_counter()
            return not self.context.is_stopped(), saw_sea
        finally:
            if with_sprint:
                inp.key_up(self.cfg.sprint_key)
            for k in keys:
                inp.key_up(k)

    def patrol_step_until_fish(self, max_duration_sec: float = 5.5, min_walk_sec: float = 1.0,
                               *, farm=None, scan=True, stationary=False) -> bool:
        """沿海岸线切线方向大步移动寻路找鱼；仅当连续确认看见真实黑鱼影时才停步返回 True。"""
        t_start = time.perf_counter()
        deadline = t_start + max_duration_sec
        inp = self.context.input
        strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
        required_confirm = max(2, self.context.config.fish_shadow.confirm_frames)

        self._reset_motion()
        moving_strafe = False
        sprinting = False
        adjust_key: str | None = None
        first_pier: PierView | None = None
        fish_streak = 0
        missed_confirmation = False
        last_fish_pt: tuple[int, int] | None = None

        try:
            while not self.context.is_stopped() and time.perf_counter() < deadline:
                now = time.perf_counter()
                elapsed = now - t_start
                frame = self.context.grab_frame()
                if frame is None:
                    return False
                if self.context.is_live and classify_hud(frame) != Hud.READY:
                    self._release_keys()
                    self._reset_progress()
                    self.context.stats.current_state = "WAIT_HUD"
                    self.context.publish_state()
                    if self._last_status != "WAIT_HUD":
                        self._last_status = "WAIT_HUD"
                        logger.info("等待持竿主界面，地图或其他界面不操作")
                    return False

                # 首帧停步，复核同一处桥梁后沿来路折返。
                view = None
                if farm is not None:
                    if not stationary and not moving_strafe and farm.off_strip(frame):
                        farm.reason = "strip"
                        return False
                    if moving_strafe and farm.watch(frame, farm.walk_time+now-farm.moving_since):
                        return False
                elif self.context.is_live:
                    view = inspect_pier(frame.image, self.direction == "clockwise", tracking=first_pier is not None)
                    if self._bridge_pending(view, now, moving_strafe and self._last_status in ("COAST_RUN", "COAST_SLIDE")):
                        self._release_keys()
                        self._reset_motion()
                        moving_strafe = sprinting = False
                        adjust_key = last_fish_pt = None
                        fish_streak = 0
                        if first_pier is None:
                            first_pier = view
                            if not self.context.wait_interruptible(.11):
                                return False
                            continue
                        if self._same_bridge(first_pier, view):
                            first_pier = None
                            if not self._turn_back(bridge=True, view=view, frame=frame):
                                return False
                            strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                            continue
                    first_pier = None

                if self.context.is_live and low_stamina_hud(frame) and can_eat(self.context):
                    self._release_keys()
                    self._reset_motion()
                    self._reset_progress()
                    moving_strafe = sprinting = False
                    adjust_key = last_fish_pt = None
                    fish_streak = 0
                    if not eat_food(self.context):
                        return False
                    continue

                # 1. 在走出最小起步步距且不在不可达鱼影跳过冷却期时，持续扫描真实黑鱼/金边鱼影
                skip_cooldown = self.context.is_live and now < getattr(self.context, "skip_fish_until", 0.0)
                if farm is not None and not scan:
                    if not moving_strafe:
                        inp.key_down(strafe_key)
                        moving_strafe = True
                        farm.moving_since = time.perf_counter()
                        self.context.character_facing = "right"
                    self.context.publish_preview(frame, [], stage="RiverScan")
                    if not self.context.wait_interruptible(.04):
                        return False
                    continue
                if farm is not None:
                    from petit_fish.fishing.live import _find_fish
                    fish_res = _find_fish(self.context, frame)
                    farm.select_target(fish_res, frame, last_fish_pt)
                else:
                    fish_res = self.context.fish_detector.detect(
                        frame, max_y_ratio=PATROL_SCAN_BOTTOM if self.context.is_live else 1.,
                        patrol_sides=self.context.is_live)
                obs = self.context.fish_detector.extract_coastline(frame) if farm is None else None
                if (scan and not skip_cooldown and elapsed >= min_walk_sec and fish_res.hit and fish_res.box is not None
                        and (farm is not None or not self.context.is_live or self.can_lock_fish(obs))):
                    pt = fish_res.box.center
                    # 巡逻时暂缓锁定极远且贴边的鱼影，避免先猛转抢镜再丢失回甩；横跑靠近后即可正常锁定。
                    far_edge = (
                        self.context.is_live
                        and pt[1] < frame.height * 0.22
                        and abs(pt[0] / max(1.0, float(frame.width)) - 0.5) > 0.20
                    )
                    if far_edge:
                        fish_streak = 0
                        last_fish_pt = None
                    elif last_fish_pt is None or math.hypot(pt[0] - last_fish_pt[0], pt[1] - last_fish_pt[1]) <= frame.width * 0.08:
                        fish_streak += 1
                    else:
                        fish_streak = 1
                    if not far_edge:
                        last_fish_pt = pt
                        if fish_streak == 1:
                            missed_confirmation = False
                    if not far_edge and self.context.is_live and fish_streak < required_confirm:
                        # 首帧即制动。奔跑到下一帧时目标可能已经滑出视野。
                        self._release_keys()
                        if farm is not None and farm.moving_since is not None:
                            farm.walk_time += time.perf_counter()-farm.moving_since
                            farm.moving_since = None
                        moving_strafe = sprinting = False
                        self._reset_motion()
                        adjust_key = None
                        if not self.context.wait_interruptible(.08):
                            return False
                        continue
                    if fish_streak >= required_confirm:
                        self._release_keys()
                        moving_strafe = sprinting = False
                        self._reset_motion()
                        self._reset_progress()
                        adjust_key = None
                        self.reset_sea_search()
                        self.reset_turn_state()
                        self.context.target_fish = fish_res.detail.get("best")
                        if self.context.is_live and self.context.target_fish is not None:
                            self.context.patrol_lock = (frame.timestamp, self.context.target_fish)
                        self.context.publish_preview(frame, fish_res.overlays, stage="RiverFish" if farm else "CoastFishLocked")
                        label = getattr(self.context.target_fish, "label", "fish")
                        if farm is None:
                            logger.info("沿岸锁定 %s %s，%d 帧确认，海面 %.0f%%",
                                        label, pt, fish_streak, obs.water_ratio*100)
                        else:
                            logger.info("渔场锁定 %s %s，%d 帧确认，本帧候选 %d",
                                        label, pt, fish_streak, len(fish_res.detail.get("candidates", [])))
                        return True
                else:
                    # 停步后人物或竿尖可能短暂挡住鱼身。保留一次原位复核，仍须两次实际命中。
                    if (farm is not None and self.context.is_live and not skip_cooldown
                            and fish_streak and not missed_confirmation and not moving_strafe
                            and self.context.config.mode == FishingMode.FARM):
                        missed_confirmation = True
                        if not self.context.wait_interruptible(.07):
                            return False
                        continue
                    fish_streak = 0
                    last_fish_pt = None

                if stationary:
                    # 转角原地复扫沿用上面的多帧锁定。没有可钓目标就立即继续转镜。
                    return False

                if farm is not None:
                    # 由 farm.watch 负责转角和隔堤。不要每帧再做一次海岸分析或修改沿海状态。
                    if not moving_strafe:
                        inp.key_down(strafe_key)
                        farm.moving_since = time.perf_counter()
                        moving_strafe = True
                        self.context.character_facing = "right" if strafe_key == self.cfg.move_right_key else "left"
                        self.context.stats.current_state = "COAST_SLIDE"
                        self.context.publish_state()
                    self.context.publish_preview(frame, fish_res.overlays, stage="RiverScan")
                    if not self.context.wait_interruptible(.025):
                        return False
                    continue

                # 2. 提取实时海面与海岸线几何，采用「面海切线横跑 + 岸线斜率跟转 + 距海自动调节」
                now = time.perf_counter()
                status, turn_dx, want_strafe, want_adjust = self.coast_controls(obs, now, view, frame.image)
                if obs.has_water and obs.coast_y_center_norm >= self._NEAR:
                    self._push_history.clear()
                elif (view is not None and not self._pier_latched and now >= self._pier_cooldown
                      and want_adjust == self.cfg.move_forward_key and adjust_key is None
                      and view.sand >= .24 and view.grass < .12 and obs.water_ratio < .25
                      and self._repeat_approach(frame, now, obs.coast_y_center_norm)):
                    moving_strafe = sprinting = False
                    adjust_key = last_fish_pt = None
                    fish_streak = 0
                    if not self._turn_back(bridge=False):
                        return False
                    strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                    continue
                if status == "SEEK_SEA" and turn_dx:
                    self._check_sweep(frame.image)
                    if self._seek_steps >= self._MAX_SEARCH_STEPS:
                        status, turn_dx = "RECOVER_SEA", 0
                if status == "RECOVER_SEA":
                    moving_strafe = sprinting = False
                    adjust_key = last_fish_pt = None
                    fish_streak = 0
                    if not self._auto_recover_sea(obs, frame):
                        return False
                    strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                    continue
                if status != self._last_status:
                    logger.info("沿岸 %s 海面=%.0f%% 岸线高度=%.2f 斜率=%.1f", status,
                                obs.water_ratio*100, obs.coast_y_center_norm, obs.coast_slope_deg)
                    self._last_status = status
                    self.context.stats.current_state = status
                    self.context.publish_state()
                if status == "STEP_LAND":
                    self._release_keys()
                    moving_strafe = sprinting = False
                    adjust_key = None
                    self._reset_motion()
                    self.context.character_facing = "back"
                    if not self._hold_keys([self.cfg.move_back_key], .13, with_sprint=False):
                        return False
                    continue

                # 更新横向巡航按键并记录角色朝向供抛竿前对齐修正
                if want_strafe and not moving_strafe:
                    inp.key_down(strafe_key)
                    moving_strafe = True
                    self.context.character_facing = "right" if strafe_key == self.cfg.move_right_key else "left"
                elif not want_strafe and moving_strafe:
                    inp.key_up(strafe_key)
                    moving_strafe = False

                want_sprint = (self.cfg.use_sprint and moving_strafe and status == "COAST_RUN"
                               and obs.water_ratio > .36 and abs(self._slope) < 5 and not turn_dx)
                if want_sprint != sprinting:
                    (inp.key_down if want_sprint else inp.key_up)(self.cfg.sprint_key)
                    sprinting = want_sprint

                # 更新靠岸/退岸微调按键
                if want_adjust != adjust_key:
                    if adjust_key is not None:
                        if adjust_key == self.cfg.move_forward_key:
                            self._cancel_forward_timer()
                        inp.key_up(adjust_key)
                    if want_adjust is not None:
                        if want_adjust == self.cfg.move_forward_key:
                            self._start_forward(self._SAND_STEP_SEC if status == "SAND_RETURN" else None)
                        else:
                            inp.key_down(want_adjust)
                        if want_adjust == self.cfg.move_back_key:
                            self.context.character_facing = "back"
                        elif want_adjust == self.cfg.move_forward_key and not moving_strafe:
                            self.context.character_facing = "sea"
                    adjust_key = want_adjust

                if abs(turn_dx) >= 8:
                    inp.move_relative(turn_dx, 0)

                # 只有发出了持续或累计的移动指令，才可能卡墙。停步转镜和钓鱼不计入时长。
                if self.context.input.config.backend != "mock":
                    moving_any = moving_strafe or adjust_key is not None
                    if not moving_any:
                        self._reset_motion()
                        self._smooth_run_since = None
                    else:
                        cur_sig = self._scene_signature(frame.image)
                        if self._anchor_sig is None or self._anchor_time is None:
                            self._anchor_sig = cur_sig
                            self._anchor_time = now
                        elif now - self._anchor_time >= max(1.6, self.cfg.stuck_window_sec):
                            sim = self._scene_similarity(self._anchor_sig, cur_sig)
                            if sim >= .82:
                                logger.info("持续移动 %.1fs 地形相似度 %.2f", now-self._anchor_time, sim)
                                moving_strafe = sprinting = False
                                adjust_key = None
                                if not self._unstuck_hop(obs, frame):
                                    return False
                                strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                                continue
                            self._anchor_sig = cur_sig
                            self._anchor_time = now
                            if self._smooth_run_since is None:
                                self._smooth_run_since = now
                            elif now - self._smooth_run_since >= 4.0 and now - self._last_unstuck_time >= 14.0:
                                self._unstuck_level = 0
                    stalled_sim = self._check_stalled_progress(frame, obs, now, moving_any)
                    if stalled_sim is not None:
                        logger.info("间歇移动 %.1fs (累计按键 %.1fs) 地形相似度 %.2f，触发脱困绕行",
                                    now - (self._progress_time or now), self._progress_move_sec, stalled_sim)
                        moving_strafe = sprinting = False
                        adjust_key = None
                        if not self._unstuck_hop(obs, frame):
                            return False
                        strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                        continue

                overlays = list(fish_res.overlays)
                if self._sand_edge is not None:
                    edge = self._sand_edge
                    for i in range(13):
                        x = round((.25+i/24)*frame.width)
                        y = round((edge.left+(edge.right-edge.left)*i/12)*frame.height)
                        overlays.append(OverlayBox(PixelRect(x-3, y-2, 6, 4), "", (65, 225, 255), 2))
                overlays.append(
                    OverlayBox(
                        PixelRect(10, max(10, frame.height - 46), 440, 34),
                        f"AUTO-PATH [{status}] side={strafe_key.upper() if moving_strafe else '-'} y={obs.coast_y_center_norm:.2f} sea={obs.water_ratio*100:.0f}%",
                        (80, 235, 255),
                        2,
                    )
                )
                self.context.publish_preview(frame, overlays, stage="CoastlinePathing")

                if not self.context.wait_interruptible(.025 if self.context.is_live else .06):
                    return False
        finally:
            self._release_keys()
            if farm is not None and farm.moving_since is not None:
                farm.walk_time += time.perf_counter()-farm.moving_since
                farm.moving_since = None
        return False


class WorldMapPeekLocalizer:
    """《星布谷地》大地图界面（如远航星俯视图）全局定位器。"""

    def __init__(self, config: NavigationConfig, project_root: Path | None = None) -> None:
        self.config = config
        self._map_bgr: np.ndarray | None = None
        self._map_small: np.ndarray | None = None
        self._scale = 0.25
        if config.map_image_path:
            p = resolve_project_path(config.map_image_path, project_root)
            if p.exists():
                img = imread_unicode(p)
                if img is not None:
                    self.set_world_map(img)

    def set_world_map(self, bgr: np.ndarray) -> None:
        self._map_bgr = bgr.copy()
        h, w = bgr.shape[:2]
        self._map_small = cv2.resize(
            bgr,
            (max(32, int(round(w * self._scale))), max(32, int(round(h * self._scale)))),
            interpolation=cv2.INTER_AREA,
        )

    def locate_from_map_screen(self, map_frame: Frame) -> Pose2D | None:
        if self._map_small is None:
            return None
        img = map_frame.image
        h, w = img.shape[:2]
        x1, x2 = int(w * 0.14), int(w * 0.78)
        y1, y2 = int(h * 0.14), int(h * 0.68)
        patch = img[y1:y2, x1:x2]
        if patch.size == 0:
            return None

        ps = cv2.resize(
            patch,
            (max(24, int(round(patch.shape[1] * self._scale))), max(24, int(round(patch.shape[0] * self._scale)))),
            interpolation=cv2.INTER_AREA,
        )
        mh, mw = self._map_small.shape[:2]
        if ps.shape[0] > mh or ps.shape[1] > mw:
            return None

        res = cv2.matchTemplate(self._map_small, ps, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < 0.45:
            return None

        origin_x = max_loc[0] / self._scale - x1
        origin_y = max_loc[1] / self._scale - y1
        return Pose2D(
            x=float(origin_x + w / 2.0),
            y=float(origin_y + h / 2.0),
            yaw_deg=-90.0,
            confidence=round(float(max_val), 3),
            source="world_map_peek",
        )
