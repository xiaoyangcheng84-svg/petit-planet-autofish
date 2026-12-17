"""《星布谷地》无常驻小地图实机专用的双模视觉自动寻路器：
1. 面海切线海岸线自动巡航寻路（CoastlineVisualNavigator）：
   - 面朝海面扫鱼，按岸线斜率转镜，使用左右横移和前后微调控制离岸距离。
   - 首次发现鱼影时制动，复核通过后才锁定。
   - 内置帧差视觉停滞检测，遇到礁石/码头栏杆/树墙卡住时短步绕障并复核海面；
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
from petit_fish.core.types import Frame, OverlayBox, PixelRect, Pose2D
from petit_fish.vision.fishing_hud import Hud, classify_hud, low_stamina_hud
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.pier import PierView, inspect_pier

logger = logging.getLogger("petit_fish.nav.coastline")


class CoastlineVisualNavigator:
    """《星布谷地》实机环岛海岸线纯视觉自动寻路控制器（保持面海视野 + 切线奔跑 + 防撞墙脱困）。"""

    def __init__(self, context: Any, direction: str = "clockwise") -> None:
        self.context = context
        self.cfg = context.config.navigation
        self.direction = direction  # clockwise（面海向右沿海岸 d 走）| ccw（向左 a 走）
        self._unstuck_level = 0
        self._slope = 0.0
        self._last_turn = 0.0
        self._last_status = ""
        self._last_sea_side = 1 if direction == "clockwise" else -1
        self._anchor_sig: np.ndarray | None = None
        self._anchor_time: float | None = None
        self._smooth_run_since: float | None = None
        self._returning = False
        self._forward_until = 0.
        self._forward_allowed = 0.
        self._last_approach: tuple[float, float, int] | None = None
        self._slide_until = 0.
        self._pier_cooldown = 0.
        self._push_history: list[tuple[float, float, np.ndarray]] = []
        self._recent_shore: tuple[float, float] | None = None
        self._slide_start_y = 0.
        self._back_allowed = 0.
        self._seek_steps = 0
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

    def _unstuck_hop(self, obs: Any = None, frame: Frame | None = None) -> bool:
        """只对持续移动却没有位移的情况绕障。每一步都要看到海，避免后退冲入内陆。"""
        self._release_keys()
        self._reset_motion()
        self._smooth_run_since = None
        if obs is None or not obs.has_water or obs.water_ratio < .075:
            logger.info("海面不可见，停止绕障并原地转镜")
            return True
        self.context.stats.unstuck_recoveries += 1
        self.context.publish_state()
        self._unstuck_level += 1
        if self._unstuck_level >= max(2, self.cfg.max_unstuck_attempts):
            self.direction = "ccw" if self.direction == "clockwise" else "clockwise"
            self._unstuck_level = 0
            logger.info("连续受阻，沿原岸反向巡逻 %s", self.direction)
        side = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
        forward = self.cfg.move_forward_key
        # 优先沿海侧绕开障碍。紧贴水边时才允许短暂回撤，绝不背对海面连续冲刺。
        close = obs.coast_y_center_norm >= .34
        keys = [side]
        if self._unstuck_level == 2:
            # 内凹水线处向前会顶住空气墙，于是第二次只横移，近水才稍微退开。
            if close:
                keys.append(self.cfg.move_back_key)
        elif not close and self._unstuck_level != 3 and time.perf_counter() >= self._forward_allowed:
            keys.append(forward)
            self._forward_allowed = time.perf_counter() + self._FORWARD_SEC + self._REST_SEC
        logger.info("遇障短步绕行 %s 海面=%.0f%%", "+".join(keys), obs.water_ratio*100)
        self.context.character_facing = "unknown"
        if not self._hold_keys(keys, .22 if self.cfg.move_back_key in keys else .36, with_sprint=False,
                               jump_after=.09 if self._unstuck_level != 2 else None):
            return False
        if frame is None:
            return True
        probe = self.context.grab_frame()
        if probe is None or classify_hud(probe) != Hud.READY:
            return False
        after = self.context.fish_detector.extract_coastline(probe)
        if (not after.has_water or after.water_ratio < max(.18, obs.water_ratio*.64)
                or after.coast_y_center_norm < .36 or after.coast_y_center_norm < obs.coast_y_center_norm-.05):
            self._returning = True
            logger.info("绕障后水面缩小，停止横移并重新对海")
            return True
        if abs(after.water_center_norm[0] - .53) > .16:
            return True
        return self._hold_keys([side], .34, with_sprint=False)

    def _repeat_approach(self, frame: Frame, now: float, y: float) -> bool:
        """比较每次实际按下前进键时的位置。中途松键、短移和扫描不清空记录。"""
        sig = self._scene_signature(frame.image)
        recent = [(t, level, anchor) for t, level, anchor in self._push_history if now-t < 8.]
        matches = sum(1 for t, level, anchor in recent if now-t > 1.
                      and abs(y-level) < .055 and self._scene_similarity(anchor, sig) >= .80)
        self._push_history = recent[-4:] + [(now, y, sig)]
        return matches >= 2

    def _leave_corner(self, view: PierView) -> bool:
        """栏杆与平台交角里先退出凹角，再转向远离栏杆的一侧。"""
        self._release_keys()
        self._reset_motion()
        self._push_history.clear()
        self._last_approach = self._recent_shore = None
        self._slide_until = self._slope = 0.
        self._returning = True
        self._seek_steps = self._water_streak = 0
        self._seek_origin = None
        self._left_origin = False
        rail = view.rail_exit
        sign = rail or (-1 if self.direction == "clockwise" else 1)
        original_right = self.direction == "clockwise"
        self._last_sea_side = sign
        side = self.cfg.move_right_key if sign > 0 else self.cfg.move_left_key
        self.context.character_facing = "unknown"
        self._last_status = self.context.stats.current_state = "LEAVE_CORNER"
        self.context.stats.unstuck_recoveries += 1
        self.context.publish_state()
        logger.info("退出夹角 原因=%s 离开方向=%s", "近侧桥栏" if view.rail_exit else "短步反复回到原位", side)

        def probe():
            if not self.context.wait_interruptible(.13) or self.context.is_stopped():
                return None
            frame = self.context.grab_frame()
            if frame is None or classify_hud(frame) != Hud.READY:
                return None
            return frame

        def resume_bypass(ramp: PierView, frame: Frame) -> bool:
            logger.info("退出夹角后重新看清桥口，恢复原方向绕行")
            ok = self._bypass_pier(ramp, frame)
            self._pier_cooldown = time.perf_counter() + 5.
            return ok

        # 镜头朝向角落时斜走会撞上另一面墙，先单独松开前进并后退。
        for _ in range(2 if view.rail_exit else 1):
            if view.grass >= .12 or view.sand < .22:
                break
            if self.context.is_stopped() or not self._hold_keys([self.cfg.move_back_key], .34, with_sprint=False):
                return False
            f = probe()
            if f is None:
                return False
            view = inspect_pier(f.image, original_right, tracking=True)
            if view.visible and view.bottom >= .46 and view.sand >= .24 and view.grass < .12:
                return resume_bypass(view, f)
            if not view.rail_exit:
                break

        # 只有已确认的桥边才作较大角度的转向。逐步复核，绝不沿旧方向继续按 W。
        for _ in range(5 if rail else 1):
            if self.context.is_stopped():
                return False
            self.context.input.move_relative(sign * min(76, self.cfg.max_turn_dx_per_step), 0)
            f = probe()
            if f is None:
                return False
            view = inspect_pier(f.image, original_right, tracking=True)
            if view.visible and view.bottom >= .46 and view.sand >= .24 and view.grass < .12:
                return resume_bypass(view, f)
            obs = self.context.fish_detector.extract_coastline(f)
            if not view.rail_exit and obs.has_water and obs.water_ratio >= .18 and abs(obs.water_center_norm[0]-.53) < .17:
                break
        # 仅在无法从原方向识别入口时才改道。
        self.direction = "clockwise" if sign > 0 else "ccw"
        if (not view.rail_exit and not view.visible and view.grass < .12 and view.sand >= .34
                and obs.has_water and obs.water_ratio >= .08 and not self.context.is_stopped()):
            if not self._hold_keys([side], .32, with_sprint=False):
                return False
        now = time.perf_counter()
        self._forward_allowed = max(self._forward_allowed, now + 1.1)
        self._pier_cooldown = now + 1.2
        self.context.skip_fish_until = max(self.context.skip_fish_until, now + 1.1)
        logger.info("退出夹角复核 栏杆=%s 海面=%.0f%%", bool(view.rail_exit), obs.water_ratio*100)
        return True

    def _bypass_pier(self, view: PierView, frame: Frame | None = None) -> bool:
        """坡道位于横移方向时，沿栏杆退到沙滩入口、横穿，再靠近水线。"""
        self._release_keys()
        self._reset_motion()
        self._smooth_run_since = None
        self._slope = 0.
        self._returning = True
        self._recent_shore = self._last_approach = None
        self._slide_until = 0.
        self.context.character_facing = "unknown"
        right = self.direction == "clockwise"
        side = self.cfg.move_right_key if right else self.cfg.move_left_key
        self.context.stats.current_state = "BYPASS_PIER"
        self.context.stats.unstuck_recoveries += 1
        self.context.publish_state()
        self._push_history.clear()
        self._last_status = "BYPASS_PIER"
        logger.info("栈桥绕行开始 方向=%s 板缝角度=%.1f 下沿=%.2f", side, view.angle, view.bottom)

        def probe() -> Frame | None:
            if self.context.is_stopped() or not self.context.wait_interruptible(.135):
                return None
            frame = self.context.grab_frame()
            if frame is None or classify_hud(frame) != Hud.READY:
                return None
            return frame

        def walk(key: str, duration: float) -> Frame | None:
            if self.context.is_stopped() or not self._hold_keys([key], duration, with_sprint=False):
                return None
            return probe()

        # 桥板遮住海面时以沙地和板缝为参照。镜头不再跟随跳动的水域重心。
        away = self.cfg.move_left_key if right else self.cfg.move_right_key
        self._seek_steps = self._water_streak = 0
        self._seek_origin = None
        self._left_origin = False
        self._last_sea_side = -1 if right else 1

        def reverse(reason: str) -> bool:
            self.direction = "ccw" if right else "clockwise"
            logger.info("栈桥折返 %s，沿原岸向 %s 离开", reason, away)
            # 不在栏杆旁接着向前顶。只在有足够沙地时，向刚才来路侧移一步。
            if view.grass < .12 and view.sand >= .38:
                return self._hold_keys([away], .30, with_sprint=False)
            return True

        def sandy(v: PierView) -> bool:
            return v.grass < .12 and v.sand >= .24

        # 首次动作前已连续两帧确认，避免第三次检测偶尔丢失就直接返回巡逻。
        if frame is None:
            frame = probe()
            if frame is None:
                return False
            view = inspect_pier(frame.image, right, tracking=True)
        if not sandy(view) or not view.visible:
            return reverse("入口不可见")
        # 先小幅试转，偶尔看不清板缝时复核一次。角度不可靠时退到沙地
        # 扩大视野，再小步对齐；不能因单帧丢桥就把巡逻方向永久反转。
        backed = crossed = sideways = stagnant = 0
        retries = 0
        for i in range(8):
            if not sandy(view):
                return reverse("已到沙地边缘")
            if view.visible and abs(view.angle) <= 9:
                break
            if not view.visible:
                break
            limit = min(35 if i == 0 or retries else 90, self.cfg.max_turn_dx_per_step)
            dx = round(np.clip(view.angle * self.cfg.yaw_px_per_deg * 1.7, -limit, limit))
            self.context.input.move_relative(dx, 0)
            frame = probe()
            if frame is None:
                return False
            aligned = inspect_pier(frame.image, right, tracking=True)
            if not aligned.visible or abs(aligned.angle) > abs(view.angle) + 4:
                frame = probe()
                if frame is None:
                    return False
                aligned = inspect_pier(frame.image, right, tracking=True)
            if aligned.visible and abs(aligned.angle) <= abs(view.angle) + 4:
                view = aligned
                continue
            self.context.input.move_relative(-dx, 0)
            frame = probe()
            if frame is None:
                return False
            view = inspect_pier(frame.image, right, tracking=True)
            if view.visible and abs(view.angle) <= 16:
                break
            if not sandy(view) or view.sand < .35 or retries >= 2:
                return reverse("无法重新定位坡道")
            logger.info("桥口转镜受限，退一步重新定位，保持方向=%s", side)
            frame = walk(self.cfg.move_back_key, .26)
            if frame is None:
                return False
            backed += 1
            retries += 1
            view = inspect_pier(frame.image, right, tracking=True)
            if not view.visible:
                frame = probe()
                if frame is None:
                    return False
                view = inspect_pier(frame.image, right, tracking=True)
        if view.visible and abs(view.angle) > 16:
            return reverse("多次对齐仍无法确认桥口")
        if not view.visible and not (backed and sandy(view) and view.sand >= .45):
            return reverse("退步后未找到桥口")

        best_bottom = view.bottom
        # 靠近入口时海面可能完全被挡，只有桥板确实在远离才允许继续后退。
        while True:
            if not sandy(view):
                return reverse("已到沙地边缘")
            if view.visible and view.bottom >= .49:
                if crossed:
                    best_bottom = view.bottom
                    crossed = stagnant = 0
                if backed >= 7 or stagnant >= 2 or abs(view.angle) > 16:
                    return reverse("栏杆距离不再缩短")
                frame = walk(self.cfg.move_back_key, .37 if view.bottom >= .65 else .22)
                if frame is None:
                    return False
                backed += 1
                view = inspect_pier(frame.image, right, tracking=True)
                if not view.visible and best_bottom > .60:
                    # 一帧漏检不代表已经走到桥头，原地再看一次。
                    frame = probe()
                    if frame is None:
                        return False
                    view = inspect_pier(frame.image, right, tracking=True)
                if view.visible:
                    if view.bottom > best_bottom + .10:
                        return reverse("入口方向改变")
                    if view.bottom < best_bottom - .035:
                        best_bottom, stagnant = view.bottom, 0
                    else:
                        stagnant += 1
                logger.info("栈桥入口复核 步数=%d 下沿=%.2f 沙地=%.0f%%", backed, view.bottom, view.sand*100)
                continue

            # 栏杆退至人物前方才横移。允许短暂遮挡，不能只凭计时判定越过桥口。
            obs = self.context.fish_detector.extract_coastline(frame)
            sea_ok = obs.has_water and obs.water_ratio >= .048
            if crossed >= 3 and (not view.visible or view.bottom <= .46):
                behind = inspect_pier(frame.image, not right, tracking=True)
                if behind.visible or (crossed >= 6 and sea_ok):
                    break
            if view.sand < .34 or sideways >= 8:
                return reverse("没有确认桥口另一侧")
            if not sea_ok and not view.visible and view.sea < .009:
                # 只允许在刚刚确认过的坡道前穿过很短的遮挡区。
                if view.sand < .50 or crossed >= 3 or not backed:
                    return reverse("桥板和水面同时丢失")
            frame = walk(side, .40 if not view.visible and view.sand >= .50 else .30)
            if frame is None:
                return False
            crossed += 1
            sideways += 1
            view = inspect_pier(frame.image, right, tracking=True)

        # 桥已在身后，用不超过刚才退步的距离短步回到水边；海面重现后交回沿岸控制。
        self._last_sea_side = 1 if right else -1
        self._unstuck_level = 0
        for _ in range(min(backed, 3)):
            if (obs.has_water and obs.water_ratio >= .048) or view.visible or not sandy(view):
                break
            frame = walk(self.cfg.move_forward_key, .20)
            if frame is None:
                return False
            view = inspect_pier(frame.image, right, tracking=True)
            obs = self.context.fish_detector.extract_coastline(frame)
            self._forward_allowed = time.perf_counter() + self._REST_SEC
        logger.info("栈桥绕行结束 后退=%d 横移=%d 海面=%.0f%% 岸线高度=%.2f",
                    backed, sideways, obs.water_ratio*100, obs.coast_y_center_norm)
        return True

    # 限制持续向前的时间。海浪、视角变化或新的扫描节点不能重置冷却。
    _FORWARD_SEC = .48
    _REST_SEC = .82

    def _cancel_forward_timer(self) -> None:
        with self._timer_lock:
            if self._forward_timer is not None:
                self._forward_timer.cancel()
                self._forward_timer = None

    def _start_forward(self) -> None:
        """即使下一帧截图或识别阻塞也松开 W。旧计时器不能松开下一次动作的键。"""
        key = self.cfg.move_forward_key

        def release() -> None:
            with self._timer_lock:
                if self._forward_timer is timer:
                    self._forward_timer = None
                    self.context.input.key_up(key)

        timer = threading.Timer(self._FORWARD_SEC, release)
        timer.daemon = True
        with self._timer_lock:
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
        slope = self._slope if right else -self._slope
        if ahead is None:
            return slope < -9
        return ahead < .345 and ahead < obs.coast_y_center_norm - .045

    def coast_controls(self, obs, now: float) -> tuple[str, int, bool, str | None]:
        """先判岸线距离，再按可见海面决定是否能横移。只有短步靠岸时使用 W。"""
        status, dx, side, key = self._coast_plan(obs, now)
        if key != self.cfg.move_forward_key:
            self._forward_until = 0.
            return status, dx, side, key
        # 浅滩空气墙可能一直挡着前进，浪花变化又会使地形帧差失效。
        # 两次靠岸均无进展时，短时间改为沿岸走。失去水面或视角偏离时仍需停下。
        y = obs.coast_y_center_norm
        can_slide = (y >= .19 and abs(obs.water_center_norm[0]-.53) <= .135
                     and abs(self._slope) < 16 and not self._receding(obs))
        if now < self._slide_until and y < self._slide_start_y - .025:
            self._slide_until = 0.
        if not self._forward_until and now >= self._forward_allowed and now >= self._slide_until:
            previous = self._last_approach
            attempts = 0
            if previous is not None and now - previous[0] <= 2.4 and abs(y-previous[1]) <= .035:
                attempts = previous[2]
            if attempts >= 2 and can_slide and obs.water_ratio >= .085:
                self._slide_until = now + .48
                self._slide_start_y = y
                self._last_approach = None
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
            self._forward_until = now + self._FORWARD_SEC
            self._forward_allowed = self._forward_until + self._REST_SEC
            return status, dx, side, key
        # 靠岸冷却期也要松开横移，否则弯岸上每走两步就抵消刚才的靠近。
        return "CHECK_SEA", dx, False, None

    _MAX_SEARCH_STEPS = 42

    def _look_for_sea(self, obs, now: float, limit: int):
        """只在失去海面时调用。跨巡逻节点累计转镜，避免反复从头开始。"""
        self._returning = True
        self._recent_shore = None
        self._slope = 0.
        self._water_streak = 0
        if self._seek_steps >= self._MAX_SEARCH_STEPS:
            return "WAIT_SEA", 0, False, None
        if now - self._last_turn < .17:
            return "SEEK_SEA", 0, False, None
        # 信号很弱时只用其方位，绝不依赖它判断可以前进。
        if obs.has_water and abs(obs.water_center_norm[0]-.5) > .12:
            self._last_sea_side = 1 if obs.water_center_norm[0] > .5 else -1
        self._last_turn = now
        self._seek_steps += 1
        return "SEEK_SEA", self._last_sea_side * limit, False, None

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

    def _coast_plan(self, obs, now: float) -> tuple[str, int, bool, str | None]:
        limit = self.cfg.max_turn_dx_per_step
        if not obs.has_water or obs.water_ratio < .048:
            return self._look_for_sea(obs, now, limit)

        if self._seek_steps:
            self._water_streak += 1
            # 浅滩浪花闪烁一帧时允许继续之前的横移，靠岸前进仍需复核。
            brief_wave = self._seek_steps == 1 and now < self._slide_until and obs.water_ratio >= .10
            if self._water_streak < 2 and not brief_wave:
                return "CHECK_SEA", 0, False, None
            # 偶尔闪过的边缘亮斑不应让搜索预算重新计数。
            if (obs.water_ratio >= .10 and abs(obs.water_center_norm[0]-.53) <= .19) or self._water_streak >= 4:
                self._seek_steps = 0
                self._seek_origin = None
                self._left_origin = False
                self._water_streak = 0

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
        if y >= self._NEAR:
            self._returning = False
            self._last_approach = None
            self._slide_until = 0.
        elif y < self._FAR or falling or bend:
            self._returning = True
        turn = self._slope
        if abs(offset) > (.08 if self._returning else .14):
            turn = offset * 150
        dx = 0
        if abs(turn) > 4 and now - self._last_turn >= .115:
            dx = round(max(-limit, min(limit, turn * self.cfg.yaw_px_per_deg * 1.15)))
            self._last_turn = now
        if abs(offset) > (.155 if self._returning else .195) or abs(turn) > 32:
            return "FACE_SEA", dx, False, None
        if y > .59 or obs.water_ratio > .77:
            if now < self._back_allowed:
                return "CHECK_SEA", dx, False, None
            self._back_allowed = now + .75
            return "STEP_LAND", dx, False, self.cfg.move_back_key
        if self._returning:
            return "RETURN_SEA", dx, False, self.cfg.move_forward_key
        if bend and y < .46 and abs(turn) > 7 and abs(offset) < .14:
            return "FACE_SEA", dx, False, None
        if obs.water_ratio < .30 or bend or falling or y < .415:
            return "COAST_SLIDE", dx, True, None
        return "COAST_RUN", dx, True, None

    def patrol_step_until_fish(self, max_duration_sec: float = 5.5, min_walk_sec: float = 1.0) -> bool:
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
        pier_streak = 0
        rail_side = 0
        fish_streak = 0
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
                    self.context.stats.current_state = "WAIT_HUD"
                    self.context.publish_state()
                    if self._last_status != "WAIT_HUD":
                        self._last_status = "WAIT_HUD"
                        logger.info("等待持竿主界面，地图或其他界面不操作")
                    return False

                # 栈桥遮挡海面会造成水域重心跳动。先检查行进方向上连续出现的板缝。
                view = None
                if self.context.is_live and now >= self._pier_cooldown:
                    view = inspect_pier(frame.image, self.direction == "clockwise", tracking=bool(pier_streak))
                    # 护栏和坡道同时出现时优先绕行，只有看不清坡道才单独脱困。
                    near_ramp = (view.visible and view.bottom > (.46 if view.rail_exit else .55)
                                 and view.grass < .12 and view.sand >= .24
                                 and (view.sea > .009 or pier_streak > 0 or view.rail_exit != 0))
                    if view.rail_exit and not near_ramp:
                        self._release_keys()
                        self._reset_motion()
                        moving_strafe = sprinting = False
                        adjust_key = last_fish_pt = None
                        fish_streak = pier_streak = 0
                        if rail_side != view.rail_exit:
                            rail_side = view.rail_exit
                            if not self.context.wait_interruptible(.12):
                                return False
                            continue
                        rail_side = 0
                        if not self._leave_corner(view):
                            return False
                        strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                        continue
                    rail_side = 0
                    pier_streak = pier_streak + 1 if near_ramp else 0
                    if pier_streak:
                        # 第一帧就松键。继续横跑或转镜会使窄坡道在复核前移出画面。
                        self._release_keys()
                        self._reset_motion()
                        moving_strafe = sprinting = False
                        adjust_key = last_fish_pt = None
                        fish_streak = 0
                        if pier_streak == 1:
                            if not self.context.wait_interruptible(.11):
                                return False
                            continue
                        pier_streak = 0
                        if not self._bypass_pier(view, frame):
                            return False
                        self._pier_cooldown = time.perf_counter() + 5.
                        strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                        continue

                # 0. 巡逻途中若检测到力气不足（右下角橙红告警 + Z 标），立刻停步按 Z 吃食物补体力
                if (
                    self.context.is_live
                    and self.context.config.settle.auto_eat_food
                    and now >= max(getattr(self.context, "last_eat_time", 0.0) + 5.0, getattr(self.context, "eat_backoff_until", 0.0))
                    and low_stamina_hud(frame)
                ):
                    self._release_keys()
                    moving_strafe = sprinting = False
                    self._reset_motion()
                    adjust_key = None
                    fk = self.context.config.input.food_hotkey
                    logger.info("巡逻途中检测到力气不足，自动按 [%s] 吃食物补充体力", fk.upper())
                    inp.press_action(fk, hold_ms=85)
                    self.context.last_eat_time = time.perf_counter()
                    self.context.stats.stamina_refills += 1
                    self.context.publish_state()
                    if not self.context.wait_interruptible(0.95):
                        return False
                    post = self.context.grab_frame()
                    if post is not None and classify_hud(post) == Hud.UNKNOWN:
                        logger.warning("按 [%s] 后弹出食物选择栏，自动按 Esc 关闭并暂缓自动吃食物 60s", fk.upper())
                        inp.press_key("esc", hold_ms=65)
                        self.context.eat_backoff_until = time.perf_counter() + 60.0
                        if not self.context.wait_interruptible(0.45):
                            return False
                    self._anchor_sig = None
                    self._anchor_time = None
                    continue

                # 1. 在走出最小起步步距且不在不可达鱼影跳过冷却期时，持续扫描真实黑鱼/金边鱼影
                skip_cooldown = self.context.is_live and now < getattr(self.context, "skip_fish_until", 0.0)
                fish_res = self.context.fish_detector.detect(frame, max_y_ratio=.52 if self.context.is_live else 1.)
                obs = self.context.fish_detector.extract_coastline(frame)
                if (not skip_cooldown and elapsed >= min_walk_sec and fish_res.hit and fish_res.box is not None
                        and (not self.context.is_live or self.can_lock_fish(obs))):
                    pt = fish_res.box.center
                    if last_fish_pt is None or math.hypot(pt[0] - last_fish_pt[0], pt[1] - last_fish_pt[1]) <= frame.width * 0.08:
                        fish_streak += 1
                    else:
                        fish_streak = 1
                    last_fish_pt = pt
                    if self.context.is_live and fish_streak < required_confirm:
                        # 首帧即制动。奔跑到下一帧时目标可能已经滑出视野。
                        self._release_keys()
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
                        adjust_key = None
                        self.context.target_fish = fish_res.detail.get("best")
                        if self.context.is_live and self.context.target_fish is not None:
                            self.context.patrol_lock = (frame.timestamp, self.context.target_fish)
                        self.context.publish_preview(frame, fish_res.overlays, stage="CoastFishLocked")
                        logger.info("海岸线自动寻路发现稳定鱼影 (%d 帧确认)！立即停步准备抛竿", fish_streak)
                        return True
                else:
                    fish_streak = 0
                    last_fish_pt = None

                # 2. 提取实时海面与海岸线几何，采用「面海切线横跑 + 岸线斜率跟转 + 距海自动调节」
                now = time.perf_counter()
                status, turn_dx, want_strafe, want_adjust = self.coast_controls(obs, now)
                if obs.has_water and obs.coast_y_center_norm >= self._NEAR:
                    self._push_history.clear()
                elif (view is not None and want_adjust == self.cfg.move_forward_key and adjust_key is None
                      and view.sand >= .24 and view.grass < .12 and obs.water_ratio < .25
                      and self._repeat_approach(frame, now, obs.coast_y_center_norm)):
                    moving_strafe = sprinting = False
                    adjust_key = last_fish_pt = None
                    fish_streak = 0
                    if not self._leave_corner(view):
                        return False
                    strafe_key = self.cfg.move_right_key if self.direction == "clockwise" else self.cfg.move_left_key
                    continue
                if status == "SEEK_SEA" and turn_dx:
                    self._check_sweep(frame.image)
                    if self._seek_steps >= self._MAX_SEARCH_STEPS:
                        status, turn_dx = "WAIT_SEA", 0
                if status != self._last_status:
                    if status == "WAIT_SEA":
                        logger.warning("寻海已停止转镜并松键。将镜头对准海面，确认水域后自动继续")
                    logger.info("沿岸 %s 海面=%.0f%% 岸线高度=%.2f 斜率=%.1f", status,
                                obs.water_ratio*100, obs.coast_y_center_norm, obs.coast_slope_deg)
                    self._last_status = status
                    self.context.stats.current_state = status
                    self.context.publish_state()
                if status in ("WAIT_SEA", "STEP_LAND"):
                    self._release_keys()
                    moving_strafe = sprinting = False
                    adjust_key = None
                    self._reset_motion()
                    if status == "STEP_LAND":
                        self.context.character_facing = "back"
                        if not self._hold_keys([self.cfg.move_back_key], .13, with_sprint=False):
                            return False
                    elif not self.context.wait_interruptible(.28):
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
                            self._start_forward()
                        else:
                            inp.key_down(want_adjust)
                        if want_adjust == self.cfg.move_back_key:
                            self.context.character_facing = "back"
                        elif want_adjust == self.cfg.move_forward_key and not moving_strafe:
                            self.context.character_facing = "sea"
                    adjust_key = want_adjust

                if abs(turn_dx) >= 8:
                    inp.move_relative(turn_dx, 0)

                # 只有发出了持续的移动指令，才可能卡墙。停步转镜和钓鱼不计入时长。
                if self.context.input.config.backend != "mock":
                    if not moving_strafe and adjust_key is None:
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
                            elif now - self._smooth_run_since >= 3.0:
                                self._unstuck_level = 0

                overlays = list(fish_res.overlays)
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
