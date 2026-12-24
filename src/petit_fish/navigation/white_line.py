"""沿铺装白线巡钓。移动由地面白线控制，找鱼时停步，转镜单独记账。"""
from __future__ import annotations

import logging
import math
from time import perf_counter

import cv2
import numpy as np

from petit_fish.core.types import OverlayBox
from petit_fish.vision.fishing_hud import Hud, classify_hud
from petit_fish.vision.ground_line import GroundLine, choose_line, ground_bend, ground_lines
from petit_fish.vision.pond import PondView
from .farm import FarmPatrol, _farm_water, _RecheckHud

log = logging.getLogger("petit_fish.line")


def water_views(image):
    """离线检查铺装两侧的水面分布。行走时由鱼身位置直接决定转向。"""
    tile = cv2.resize(image, (320, 200), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    mask = _farm_water(hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    # 夜间灰砖可能也偏蓝。去掉已识别的白线及其两侧铺装再找水。
    for line in ground_lines(image):
        ys = np.arange(30, 155)
        xs = 160+320*image.shape[0]/image.shape[1]*(line.lateral+(ys/200-.64)*line.slope)
        radius = max(4., 3*line.width*320*image.shape[0]/image.shape[1])
        mask[ys] &= np.abs(np.arange(320)-xs[:, None]) > radius
    front = float(mask[38:90, 112:208].mean())
    sides = {}
    for side, left in ((-1, 15), (1, 207)):
        area = mask[42:141, left:left+98]
        if area.mean() < .105 or (area.mean(axis=0) > .24).sum() < 26:
            continue
        y, x = np.nonzero(area)
        # 夜色中的蓝花常占一侧的小片区域，孤立花丛不足以触发大幅转镜。
        if area.mean() < .30 and np.median(hsv[42:141, left:left+98, 0][area]) > 105:
            continue
        across = abs(left+float(np.median(x))-160)
        ahead = max(8., (128-42-float(np.median(y)))/.75)
        angle = round(np.clip(math.degrees(math.atan2(across, ahead)), 32, 83))
        sides[side] = (float(area.mean()), side*angle)
    return front, sides


class LinePatrol(FarmPatrol):
    """只在确认过的单条白线上走，不导入地图，也不切换到海岸寻路。"""

    def __init__(self, ctx):
        super().__init__(ctx)
        self.path: GroundLine | None = None
        self.steps = self.corrections = self.stalls = 0
        self.bend = None
        self.shifted = False
        self.travel = self.renewed_at = self.focus_at = 0.
        self.forward_at = None
        self.expected = self.miss = None
        self._reset_focus()
        self.turned_at = -10
        self.remaining_turn_dx = 0
        self.after_turn = False

    def _ready(self):
        frame = self.ctx.grab_frame()
        if frame is None or classify_hud(frame) != Hud.READY:
            raise _RecheckHud
        return frame

    def _status(self, name):
        if self.ctx.stats.current_waypoint == name:
            return
        self.ctx.stats.current_waypoint = name
        self.ctx.publish_state()

    def _turn(self, dx, *, looking=False):
        # 临时观察与抛竿共用 aim_turn，只有真正发出的鼠标位移才需恢复。
        ctx = self.ctx
        cap = ctx.config.navigation.max_turn_dx_per_step
        if not looking:
            self.remaining_turn_dx = dx
        check_at = 0.
        while dx:
            if ctx.is_stopped() or ctx.engine.is_paused:
                raise _RecheckHud
            if perf_counter() >= check_at:
                self._ready()
                check_at = perf_counter()+.09
            move = max(-cap, min(cap, dx))
            ctx.input.move_relative(move, 0)
            ctx.character_facing = "unknown"
            dx -= move
            if looking:
                self.aim_turn += move
            else:
                self.remaining_turn_dx = dx
            if not ctx.wait_interruptible(.014 if dx else .10):
                raise _RecheckHud

    def _recenter(self):
        if self.resume_walk:
            self._wait_hud(Hud.READY)
            self.resume_walk = self.high_bank = False
        if self.aim_turn:
            self._status("回到白线")
            self._turn(-self.aim_turn, looking=True)

    def _brake(self):
        if self.forward_at is not None:
            self.ctx.coastline_navigator._cancel_forward_timer()
            self.ctx.input.key_up(self.ctx.config.navigation.move_forward_key)
            self.forward_at = self.signature = None

    def _advance(self, frame):
        ctx = self.ctx
        nav = ctx.coastline_navigator
        if ctx.is_stopped() or ctx.engine.is_paused:
            raise _RecheckHud
        if self.forward_at is None:
            self._status("沿白线前进" if self.bend is None else "接近弯道")
            self.signature = nav._scene_signature(frame.image)
            self.sample_at = self.travel
        elif self.travel-self.sample_at >= .48:
            current = nav._scene_signature(frame.image)
            self.stalls = self.stalls+1 if cv2.absdiff(self.signature, current).mean() < 1.7 else 0
            self.signature, self.sample_at = current, self.travel
            if self.stalls >= 4:
                raise ValueError("沿线移动后地形持续不变，请检查路面障碍物。")
        if self.forward_at is None or perf_counter()-self.renewed_at >= .12:
            nav._start_forward(renew=self.forward_at is not None)
            self.renewed_at = perf_counter()
        self.forward_at = perf_counter()
        ctx.character_facing = "unknown"
        self.steps += 1
        if not ctx.wait_interruptible(max(.002, .04-(perf_counter()-self.frame_start))):
            raise _RecheckHud

    def _locate(self):
        """原地复核，短时缺线不走、不换平行线。"""
        ctx = self.ctx
        # 大角度转镜后画面还会滑动。等视角稳定再接线，直走时不加等待。
        if self.after_turn and not ctx.wait_interruptible(.14):
            raise _RecheckHud
        for attempt in range(8 if self.after_turn else 5):
            if attempt and not ctx.wait_interruptible(.12):
                raise _RecheckHud
            frame = self._ready()
            line = choose_line(ground_lines(frame.image), self.path)
            if self.bend or line is None or line.top > .15:
                bend = ground_bend(frame.image, self.path, self.bend)
                if bend is None and self.bend:
                    # 镜头移动后横段端点可能跳变。只有重新看清与原竖线相连的同侧弯才接回。
                    connected = ground_bend(frame.image, self.path)
                    if (connected and connected.side == self.bend.side
                            and abs(connected.row-self.bend.row) < .10):
                        bend = connected
                if bend:
                    self.bend = bend
                    # 竖线还露着时保留它的真实方向，靠近弯头被遮挡后改跟横线。
                    if line is None:
                        line = GroundLine(bend.stem, 0., bend.row, .64, .025, .2)
                elif self.bend:
                    line = None
            if line is None:
                self._brake()
                self._reset_focus()
                ctx.publish_preview(frame, [], stage="LineSearch")
                continue
            if self.path is None:
                self.path = line
                continue
            self.path = line
            self.after_turn = False
            return frame, line
        raise ValueError("未连续看清同一条白线，请持竿站到线旁，镜头顺着白线向前。")

    def select_target(self, result, frame, previous=None):
        if not result.hit:
            return
        pool = PondView(frame.image)
        # 先排除够不到的鱼，保留同一帧里其他近鱼的机会。
        result.detail["candidates"] = [fish for fish in result.detail["candidates"]
                                       if pool.line_reachable(fish.center)]
        if self.expected is not None:
            # 仅在预测落区内复核原鱼，避免转镜后又从整个鱼群中选一条。
            first = previous is None
            if first:
                previous = (self.expected[0]*frame.width, self.expected[1]*frame.height)
            limit = .21 if first else .10
            result.detail["candidates"] = [c for c in result.detail["candidates"]
                                           if math.dist(c.center, previous) <= frame.height*limit]
            result.detail["candidates"].sort(key=lambda c: math.dist(c.center, previous))
            result.detail["candidates"] = result.detail["candidates"][:1]
        super().select_target(result, frame, previous)

    def _scan(self):
        # 复用渔场的多帧锁定、目标选择和落点检查。原地扫描不会启动横移。
        return self.ctx.coastline_navigator.patrol_step_until_fish(
            1.1, 0., farm=self, stationary=True)

    def _walking_target(self, frame, line):
        """每个行走帧都找鱼。先在原视角连续跟住可达目标，再松键转镜。"""
        ctx = self.ctx
        result = ctx.fish_detector.detect(frame, max_y_ratio=.78, walking=True)
        fish = result.detail.get("candidates", [])
        h, w = frame.height, frame.width
        now = perf_counter()
        if self.focus and now-self.focus_at > .28:
            self._reset_focus()
        ready = []
        if fish:
            water = PondView(frame.image)
            for c in fish:
                if not water.line_reachable(c.center):
                    continue
                if self.miss and self.travel < self.miss[1] and math.dist(c.center, self.miss[0]) < .09*h:
                    continue
                ready.append(c)

        def rank(c):
            delta = math.dist(c.center, self.focus.center)/h if self.focus else 1.
            x, y = c.center
            return (delta > .135, delta if delta <= .135 else math.hypot(.8*(x-w/2), y-.65*h))

        best = min(ready, key=rank, default=None)
        if best:
            same = self.focus and math.dist(best.center, self.focus.center) <= .135*h
            self.hits = self.hits+1 if same else 1
            self.focus, self.focus_at = best, now
        elif self.focus:
            self._reset_focus()
        boxes = line.overlays(frame)
        boxes.extend(OverlayBox(c.box, "TRACK" if c is best else "FISH",
                                (45, 235, 100) if c is best else (230, 170, 60), 2) for c in fish)
        ctx.publish_preview(frame, boxes, stage="LineWalk")
        if best and self.hits >= 2 and now >= ctx.skip_fish_until:
            return best
        return None

    def _reset_focus(self):
        self.focus = None
        self.hits = 0

    def _observe(self, frame, target):
        self._brake()
        self._reset_focus()
        # 由行走帧中的鱼身位置算转角。近鱼稍留在人物旁边，免得被挡住。
        dx = (target.center[0]-frame.width/2)/frame.height
        ahead = (.65-target.center[1]/frame.height)/.75
        radius = math.hypot(dx, ahead)
        angle = math.atan2(dx, ahead)
        if radius < .31:
            leave = math.asin(min(.95, .09*frame.width/frame.height/max(radius, .01)))
            angle = math.copysign(max(0., abs(angle)-leave), angle)
        degrees = round(np.clip(math.degrees(angle), -108, 108)) if abs(dx) > .055 else 0
        self._status("跟踪右侧鱼影" if degrees > 0 else "跟踪左侧鱼影" if degrees < 0 else "复核前方鱼影")
        if degrees:
            self._turn(degrees*20, looking=True)
        turn = math.radians(degrees)
        self.expected = (.5+(dx*math.cos(turn)-ahead*math.sin(turn))*frame.height/frame.width,
                         .65-.75*(ahead*math.cos(turn)+dx*math.sin(turn)))
        try:
            if self._scan():
                return self._lock()
        finally:
            self.expected = None
        self.miss = (target.center, self.travel+.50)
        self._recenter()
        return False

    def _correct(self, line):
        # 先修正行进方向，再小步横移到选定白线，不把两条平行线取平均。
        if abs(line.heading) <= 4 and abs(line.lateral) <= .035:
            self.corrections = 0
            return False
        self.corrections += 1
        if self.corrections > 9:
            raise ValueError("多次校正后仍偏离白线，已停步。")
        self._reset_focus()
        self._status("对准白线")
        if abs(line.heading) > 4:
            self._turn(round(np.clip(line.heading, -14, 14)*20))
        else:
            cfg = self.ctx.config.navigation
            key = cfg.move_right_key if line.lateral > 0 else cfg.move_left_key
            self._step(key, float(np.clip(abs(line.lateral)*.97, .055, .15)))
        return True

    def _confirm_end(self, line):
        """竖线缩短也可能是入弯。停稳后再看两帧，任一帧接上横段就沿弯走。"""
        self._brake()
        for _ in range(2):
            if not self.ctx.wait_interruptible(.07):
                raise _RecheckHud
            _, check = self._locate()
            if self.bend or check.top < .26 or abs(check.top-line.top) >= .04:
                return False
        return True

    def _reverse(self):
        if self.steps-self.turned_at < 2:
            raise ValueError("折返后没有确认新的前进路段，已停步。")
        self.turned_at = self.steps
        self._reset_focus()
        self._status("尽头折返")
        log.info("连续确认白线尽头，未见相连的左右出口，折返")
        self.ctx.stats.waypoints_reached += 1
        self.stalls = 0
        # 转身后同一条白线位于人物另一侧，沿用原方向并翻转透视偏移。
        p = self.path
        self.path = GroundLine(-p.lateral, p.slope-2*.42*p.lateral,
                               p.top, p.bottom, p.width, p.support)
        self.after_turn = True
        self._turn(3600 if self.ctx.stats.waypoints_reached % 2 else -3600)

    def _follow_bend(self, frame):
        bend = self.bend
        if bend.row < .29 and abs(self.path.heading) > 6:
            self._brake()
            self._correct(self.path)
            return
        if bend.row < .52:
            # 等接近 S 形错位段再横移，避免还在直道时就朝出口斜切。
            if not self.shifted and bend.row >= .40 and bend.side*bend.tip > .085:
                self._brake()
                cfg = self.ctx.config.navigation
                self._step(cfg.move_right_key if bend.side > 0 else cfg.move_left_key,
                           min(.14, abs(bend.tip)*.85))
                self.shifted = True
            else:
                self._advance(frame)
            return
        self._brake()
        if not self.ctx.wait_interruptible(.06):
            raise _RecheckHud
        self._locate()
        bend = self.bend
        if bend.row < .50:
            return
        self._reset_focus()
        self._status("白线右转" if bend.side > 0 else "白线左转")
        log.info("白线%s转 90°，出口高度 %.3f，横向偏移 %+.3f",
                 "右" if bend.side > 0 else "左", bend.row, bend.tip)
        # 新方向下，横线比脚下略靠前的距离变成横向偏移。
        offset = -bend.side*min(.15, max(0., .64-bend.row)/.76)
        self.path = GroundLine(offset, 0., .1, .64, .025, .2)
        self.bend = None
        self.shifted = False
        self.stalls = self.corrections = 0
        self.ctx.stats.waypoints_reached += 1
        self.after_turn = True
        self._turn(bend.side*1800)

    def seek(self):
        ctx = self.ctx
        self._reset_focus()
        ctx.patrol_lock = ctx.target_fish = None
        try:
            self._recenter()
            if self.remaining_turn_dx:
                self._turn(self.remaining_turn_dx)
            while not ctx.is_stopped() and not ctx.engine.is_paused:
                if ctx.config.max_duration_min and ctx.stats.elapsed_seconds >= ctx.config.max_duration_min*60:
                    ctx.engine.stop()
                    break
                self.frame_start = perf_counter()
                frame, line = self._locate()
                if self.forward_at is not None:
                    now = perf_counter()
                    self.travel += min(now-self.forward_at, .48)
                    self.forward_at = now
                target = self._walking_target(frame, line)
                if target is not None:
                    if self._observe(frame, target):
                        return True
                    continue
                if self.bend:
                    self._follow_bend(frame)
                    continue
                if abs(line.heading) > 6 or abs(line.lateral) > .055:
                    self._brake()
                if self.forward_at is None and self._correct(line):
                    continue
                if line.top >= .26:
                    if self._confirm_end(line):
                        self._reverse()
                    continue
                self._advance(frame)
        except _RecheckHud:
            self._brake()
            ctx.input.release_all()
            if ctx.is_stopped() or ctx.engine.is_paused:
                return False
            ctx.stats.current_state = "WAIT_HUD"
            ctx.publish_state()
            return ctx.wait_interruptible(.10)
        except ValueError as exc:
            if not ctx.is_stopped() and not ctx.engine.is_paused:
                log.error("走线模式停止，%s", exc)
                ctx.engine.stop()
        finally:
            self._brake()
            ctx.input.release_all()
        return False
