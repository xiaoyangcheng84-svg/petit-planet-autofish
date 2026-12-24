"""实机钓鱼控制。所有判断依赖当前截图，输入接口也可换成离线回放记录器。"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import logging
import json
import math
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from petit_fish.core.types import POND_MODES, FishingMode, Frame, OverlayBox, PixelRect, RecognitionResult, ReelCommand
from petit_fish.fishing.food import (
    FoodRecovery, can_eat, eat_food, food_hud, handle_exhausted, stamina_message, tool_notice,
)
from petit_fish.vision.cast_aim import (
    farm_landed_fish, farm_water_at, follow_shadow, near_farm_body, ring_geometry, sea_cast_clear, solid_ring,
)
from petit_fish.vision.fish_shadow import PATROL_SCAN_BOTTOM
from petit_fish.vision.fishing_hud import (
    Hud, cast_bite_button, cast_marker, catch_banner, classify_hud, empty_meter, low_stamina_hud,
)
from petit_fish.vision.line_color import LineTracker
from petit_fish.vision.pond import PondView

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.live")


def trace_skip(ctx, reason, target, *, expected_x=None, frame=None, **details):
    """记录最终放弃时的现场。只对小块原始画面测色，不影响按竿循环。"""
    ctx.failure_reason = reason
    if frame is None:
        frame = getattr(ctx, "last_frame", None)
    data = dict(reason=reason, mode=ctx.config.mode.value, target=target,
                label=str(getattr(ctx.target_fish, "label", "")), **details)
    if isinstance(frame, Frame) and isinstance(target, (tuple, list)) and len(target) == 2:
        x, y = map(int, target)
        if expected_x is not None:
            data["expected_x"] = round(expected_x)
            x = round(expected_x)
        r = max(10, round(frame.height*.04))
        data["size"] = [frame.width, frame.height]
        data["offset_x"] = round(x/frame.width-.5, 3)
        data["range_estimate"] = round(math.hypot(.8*(x-frame.width*.5)/frame.height, .65-y/frame.height), 3)
        box = ctx.config.fish_shadow.exclude_player_box
        if len(box) == 4:
            a, b, w, h = box
            data["player_roi"] = bool(a <= x/frame.width <= a+w and b <= y/frame.height <= b+h)
        if r <= x < frame.width-r and r <= y < frame.height-r:
            patch = frame.image[y-r:y+r, x-r:x+r]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            ring = np.ones(hsv.shape[:2], bool)
            ring[r//2:-r//2,r//2:-r//2] = False
            surround = np.median(hsv[ring], axis=0)
            data["surround_hsv"] = surround.astype(int).tolist()
            data["delta_hsv"] = (np.median(hsv[~ring], axis=0)-surround).astype(int).tolist()
            if ctx.config.mode in POND_MODES:
                view = PondView(frame.image)
                i,j = round(x*view.scale),round(y*view.scale)
                water = view.surface[max(0,j-10):j+11,max(0,i-12):i+13]
                data["water_ratio"] = round(float(water.mean()), 3)
                data["clear"] = bool(view.clear((x, y)))
            elif ctx.config.mode == FishingMode.PATROL:
                coast = ctx.fish_detector.extract_coastline(frame)
                if isinstance(getattr(coast, "water_ratio", None), (int, float)):
                    data["water_ratio"] = round(coast.water_ratio, 3)
        if getattr(getattr(ctx.config, "debug", None), "collect_samples", False) is True:
            ctx.collect_sample(frame, "skip_" + reason)
    log.info("target_skip %s", json.dumps(data, ensure_ascii=False, default=str, separators=(",", ":")))


def _river(ctx):
    return getattr(ctx, "river", None) if ctx.config.mode in (FishingMode.ROUTE, *POND_MODES) else None


def _scan_limit(ctx: FishingContext) -> float:
    if ctx.config.mode in POND_MODES:
        # 水位低时鱼影可出现在人物两侧。实际可钓范围再由水域和人物遮罩裁剪。
        return .65
    if _river(ctx):
        return .68 if ctx.river.high_bank else .56
    # 定点可钓近处的池鱼，巡逻时仍需躲开脚边的浪花。
    if ctx.config.mode == FishingMode.PATROL:
        return PATROL_SCAN_BOTTOM
    return .62 if ctx.config.mode == FishingMode.FIXED else .51


def _find_fish(ctx: FishingContext, frame: Frame, *, after_step: bool = False) -> RecognitionResult:
    limit = _scan_limit(ctx)
    if ctx.config.mode in POND_MODES:
        return ctx.fish_detector.detect(frame, max_y_ratio=limit, farm=True)
    if _river(ctx):
        return ctx.fish_detector.detect(frame, max_y_ratio=limit, river=True)
    return ctx.fish_detector.detect(frame, max_y_ratio=max(.54, limit) if after_step else limit,
                                    patrol_sides=ctx.config.mode == FishingMode.PATROL)


def scan_ready(ctx: FishingContext, frame: Frame) -> RecognitionResult:
    """只在手持鱼竿的自由移动视角寻鱼。排除脚边浪花。"""
    hud = classify_hud(frame)
    if hud != Hud.READY:
        return RecognitionResult(False, algorithm=hud.name)
    result = _find_fish(ctx, frame)
    if ctx.config.mode in POND_MODES and ctx.river is not None:
        ctx.river.select_target(result, frame)
    return result


def near_side_target(ctx: FishingContext, frame: Frame, point, fish) -> bool:
    """近岸大鱼的下缘可能先进入人物遮罩。转镜、回正、抛竿前复核共用同一标准。"""
    if point[1] > .43*frame.height:
        return ctx.config.mode in (FishingMode.FIXED, FishingMode.PATROL) or bool(_river(ctx))
    if ctx.config.mode != FishingMode.PATROL or fish is None:
        return False
    mask = ctx.config.fish_shadow.exclude_player_box
    return len(mask) == 4 and point[1]+fish.box.h/2 >= mask[1]*frame.height


def align(ctx: FishingContext, target: tuple[int, int], use_current: bool = False) -> tuple[int, int] | None:
    """停步后复核同一目标，实际转镜幅度由上一帧位移修正。丢失目标则放弃本次抛竿。"""
    cfg = ctx.config.navigation
    gain = cfg.yaw_px_per_deg * 90
    farm = ctx.config.mode in POND_MODES
    if farm:
        gain = 1200.
    peeked = False
    previous_dx = 0
    attempts = 0
    hud_misses = 0
    max_steps = 22
    for step in range(max_steps):
        if ctx.is_stopped():
            return None
        if step == 0 and use_current:
            frame = ctx.last_frame
        else:
            if not ctx.wait_interruptible(.070 if previous_dx else .04):
                return None
            frame = ctx.grab_frame()
        if frame is None:
            log.info("停步复核抓帧失败，放弃当前目标")
            return None
        hud = classify_hud(frame)
        if hud != Hud.READY:
            # 容忍极短暂的 Hud.UNKNOWN 闪烁（最多 2 帧），但地图/收线/已抛竿立即退出
            if hud == Hud.UNKNOWN and hud_misses < 2:
                hud_misses += 1
                continue
            log.info("停步复核界面状态变化(%s)，放弃当前目标", hud.name)
            return None
        hud_misses = 0
        expected_x = target[0] - previous_dx * frame.width / gain
        fish = _find_fish(ctx, frame).detail.get("candidates", [])
        # 不同鼠标灵敏度下的镜头位移差异很大。匹配上次位置到预测位置这段区间。
        lo, hi = sorted((expected_x, target[0]))
        pad = frame.width*((.075 if previous_dx else .05) if farm else (.14 if previous_dx else .075))
        valid = [f for f in fish if lo-pad < f.center[0] < hi+pad
                 and abs(f.center[1]-target[1]) < frame.height*.105
                 and (ctx.target_fish is None or f.is_gold == ctx.target_fish.is_gold)]
        # 主检测因浪花、转镜上沿截断或暗核短暂闪烁漏检时，在已锁定轨迹附近用局部跟踪续锁同一条鱼，
        # 不扩大全屏寻鱼范围，也不把上一帧旧坐标当作本帧结果。
        if not valid and ctx.target_fish is not None:
            y_lo = frame.height * .075
            y_hi = frame.height * (0.26 if target[1] <= frame.height * .235 else max(.62, _scan_limit(ctx)))
            # 停步时三个预测横坐标经常完全相同，避免重复处理同一块像素。
            for x in dict.fromkeys((expected_x, (expected_x+target[0])/2, target[0])):
                if not frame.width*.03 < x < frame.width*.97:
                    continue
                if target[1] <= frame.height * .235 and not (frame.width*.24 < x < frame.width*.84):
                    continue
                pt = follow_shadow(frame, (round(x), target[1]), ctx.target_fish.label == "shoal",
                                   river=bool(_river(ctx)), farm=farm)
                if pt is None or not (y_lo <= pt[1] <= y_hi):
                    continue
                if not (lo - pad < pt[0] < hi + pad) or abs(pt[1] - target[1]) >= frame.height * .12:
                    continue
                if pt[0] > frame.width*.60 and pt[1] < frame.height*.117:
                    continue
                box = ctx.target_fish.box
                tracked = PixelRect(pt[0]-box.w//2, pt[1]-box.h//2, box.w, box.h)
                valid.append(replace(ctx.target_fish, box=tracked))
                if target[1] <= frame.height * .235:
                    log.info("转镜时在搜索区上沿重新锁定鱼影 %s", pt)
                else:
                    log.debug("停步复核局部追踪续锁鱼影 %s", pt)
                break
        if not valid:
            if (farm and not peeked and attempts == 1 and target[1] >= .395*frame.height
                    and abs(expected_x/frame.width-.5) < .095 and ctx.config.cast.aim_before_cast):
                # 人物遮住近鱼时把视线移向另一侧，仅凭下一帧重新发现的鱼影续锁。
                previous_dx = min(104,ctx.config.cast.aim_max_step) * (1 if target[0] < frame.width*.5 else -1)
                ctx.input.move_relative(previous_dx,0)
                ctx.river.aim_turn += previous_dx
                ctx.character_facing = "unknown"
                peeked = True
                attempts += 1
                continue
            if attempts >= 4:
                trace_skip(ctx, "drop_5", target, expected_x=expected_x, frame=frame,
                           candidates=len(fish), gain=round(gain), misses=attempts+1)
                log.info("停步复核连续丢影(%d 帧) target=%s expected_x=%.0f gain=%.0f",
                         attempts + 1, target, expected_x, gain)
                return None
            attempts += 1
            continue
        attempts = 0
        best = min(valid, key=lambda f: math.hypot(f.center[0]-expected_x, f.center[1]-target[1]))
        shift = (target[0]-best.center[0])/frame.width
        if previous_dx and shift*previous_dx > 0 and abs(shift) > .008:
            gain = max(65., min(3900., .20*gain + .80*previous_dx/shift))
        elif abs(previous_dx) >= 30 and abs(shift) <= .008:
            gain = min(3900., gain*1.8)
        target = best.center
        ctx.target_fish = best
        error = target[0]/frame.width - .5
        # 将目标收拢到镜头中轴附近，避免角色朝向偏角导致落点圈够不到侧边鱼影。
        # 很近的目标进入角色遮罩会消失，中远距离则保留更大的左右拖动余量。
        tolerance = .075 if target[1] > frame.height*.415 else .033
        near_side = near_side_target(ctx, frame, target, best)
        if near_side:
            # 近鱼若转到画面正中就会被角色遮住，留出侧向拖竿的余量。
            if farm:
                # 角色遮挡范围约为中轴两侧 6.5%，再偏远会碰到抛竿扇区边缘。
                error -= math.copysign(.090, error)
                tolerance = .022
            else:
                error = math.copysign(max(0., abs(error)-.105), error)
                tolerance = .035
        if abs(error) <= tolerance or (not ctx.config.cast.aim_before_cast and abs(error) <= .095):
            if step:
                log.info("抛竿转镜完成 步数=%d 水平偏差=%+.1f%%", step, error*100)
            return target
        if not ctx.config.cast.aim_before_cast:
            log.info("停步复核水平偏差过大(%.1f%%)且未开启转镜，放弃当前目标", error*100)
            return None
        if step == max_steps - 1:
            final_tol = .15 if near_side else max(tolerance * 2.0, .095)
            if abs(error) <= final_tol:
                log.info("抛竿转镜达到步数上限，偏差可接受 步数=%d 水平偏差=%+.1f%%", step, error*100)
                return target
            log.info("停步复核转镜超步数(%d) target=%s 偏差=%+.1f%% gain=%.0f",
                     step + 1, target, error*100, gain)
            return None
        # 初次小步试探，避免高灵敏度时转过头而丢失边缘鱼影。
        # 仅在试探后观测到低灵敏度时放大步幅，每步均重新匹配目标。
        cap = ctx.config.cast.aim_max_step
        bound = min(cap, 14 if not previous_dx else 75 if step == 1 else max(75, gain*.105))
        previous_dx = round(max(-bound, min(bound, error*gain*.78)))
        ctx.input.move_relative(previous_dx, 0)
        if _river(ctx):
            ctx.river.aim_turn += previous_dx
        ctx.character_facing = "unknown"
    return None


def prepare_cast_pose(ctx: FishingContext, target: tuple[int, int]) -> tuple[int, int] | None:
    """实机抛竿前修正角色朝向与站位距离：
    《星布谷地》横移巡逻后角色身体仍朝向侧方，会影响抛竿扇区与射程；
    抛竿前按目标远近微步进并点按前向键，使角色身体正对海面鱼影。
    """
    frame = ctx.last_frame
    if ctx.is_stopped() or frame is None or classify_hud(frame) != Hud.READY:
        return None
    if ctx.config.mode == FishingMode.FIXED or (_river(ctx) and ctx.river.high_bank and ctx.config.mode not in POND_MODES):
        # 高岸的屏幕纵坐标包含落差，不能据此朝岸外迈步。
        return target
    nav_cfg = ctx.config.navigation
    inp = ctx.input
    fh, fw = frame.height, frame.width
    y_ratio = target[1] / max(1.0, float(fh))
    x_ratio = target[0] / max(1.0, float(fw))
    facing = getattr(ctx, "character_facing", "unknown")

    # 横移时鱼刚入镜，斜按 W+D/A 会让落点圈落在沙滩上。转镜负责左右误差，
    # 最后一次动作只允许直走，让角色朝向与镜头方向一致。
    farm = ctx.config.mode in POND_MODES
    # 横移后人物仍朝侧面。低水塘也要回正，不能直接朝着身旁的陆地抛竿。
    if ctx.config.mode == FishingMode.LINE and not PondView(frame.image).line_reachable(target):
        log.info("走线转镜后鱼影超出射程或近岸水面不足，继续沿线前进")
        return None
    # 沿白线只短按前进校正持竿方向，避免为追近鱼离开铺装。
    if ctx.config.mode == FishingMode.FARM:
        # 中央平台的靠岸只由巡岸控制。抛竿前不追远鱼，面向水面时无需再走。
        if math.hypot(.8*(target[0]-.5*fw)/fh, .65-y_ratio) > .44:
            return None
        if facing == "sea":
            return target
    elif y_ratio > .465 and not (farm and ctx.river.high_bank) and ctx.config.mode != FishingMode.LINE:
        inp.key_down(nav_cfg.move_back_key)
        try:
            if not ctx.wait_interruptible(.14):
                return None
        finally:
            inp.key_up(nav_cfg.move_back_key)
    elif facing == "sea" and .32 <= y_ratio and .465 <= x_ratio <= .535:
        return target
    inp.key_down(nav_cfg.move_forward_key)
    try:
        if not ctx.wait_interruptible(.075 if farm else .245 if y_ratio < .32 else .185):
            return None
    finally:
        inp.key_up(nav_cfg.move_forward_key)
    ctx.character_facing = "sea"
    if not ctx.wait_interruptible(.19):
        return None
    post = ctx.grab_frame()
    if post is None or classify_hud(post) != Hud.READY:
        return None
    shoal = bool(ctx.target_fish and ctx.target_fish.label == "shoal")
    tracked = follow_shadow(post, target, shoal, river=bool(_river(ctx)), farm=farm)
    if tracked is not None:
        return tracked
    cands = _find_fish(ctx, post, after_step=True).detail.get("candidates", [])
    near = [
        f for f in cands
        if abs(f.center[0] - target[0]) < fw * 0.14 and abs(f.center[1] - target[1]) < fh * 0.14
        and (ctx.target_fish is None or ctx.target_fish.is_gold == f.is_gold)
    ]
    if near:
        best = min(near, key=lambda f: math.hypot(f.center[0] - target[0], f.center[1] - target[1]))
        ctx.target_fish = best
        return best.center
    log.info("回正后鱼影离开视野，重新扫描")
    return None


def verify_cast_target(ctx: FishingContext, target):
    """按下抛竿键前重新取帧。巡岸时不得只凭转镜期间的局部暗纹续锁。"""
    before, fish = ctx.last_frame, ctx.target_fish
    if before is None or fish is None:
        return None
    patrol = ctx.config.mode == FishingMode.PATROL
    failure = "hud_unknown"
    for delay in (.04, .065):
        if not ctx.wait_interruptible(delay):
            return None
        frame = ctx.grab_frame()
        if frame is None or (frame.width,frame.height) != (before.width,before.height):
            return None
        hud = classify_hud(frame)
        if hud == Hud.UNKNOWN:
            continue
        if hud != Hud.READY or ctx.is_stopped():
            return None
        candidates = _find_fish(ctx,frame,after_step=True).detail.get("candidates", [])
        near = [c for c in candidates if c.is_gold == fish.is_gold
                and math.dist(c.center,target) <= (.06 if patrol else .078)*frame.height]
        failure = "no_local_candidate"
        if patrol:
            if not near:
                continue
            best = min(near, key=lambda c: math.dist(c.center, target))
            limit = .14 if near_side_target(ctx, frame, best.center, best) else .085
            if abs(best.center[0]/frame.width - .5) > limit:
                failure = "sea_offset"
                continue
            if not sea_cast_clear(frame, best.center):
                failure = "sea_landing"
                continue
            # 同帧还应能在鱼身附近继续跟踪，避免单鱼误拆成鱼群后按下就丢影。
            point = follow_shadow(frame, best.center, best.label == "shoal")
            if point is None or math.dist(point, best.center) > .05*frame.height:
                failure = "sea_track"
                continue
            ctx.target_fish = best
            return best.center
        if near:
            fish = min(near, key=lambda c: math.dist(c.center,target))
            point = fish.center
        else:
            point = follow_shadow(frame,target,fish.label=="shoal",river=True,farm=True)
            if point is None or math.dist(point,target) > .048*frame.height:
                continue
        x, y = point
        if not .145 <= y/frame.height <= .65 or abs(x/frame.width-.5) > .155:
            failure = "pond_offset"
            continue
        if not farm_water_at(frame, point):
            failure = "pond_water"
            continue
        pool = PondView(frame.image)
        if not pool.clear(point):
            failure = "barrier_or_occlusion"
            continue
        if ctx.config.mode == FishingMode.LINE and not pool.line_reachable(point):
            failure = "line_range"
            continue
        ctx.target_fish = fish
        return point
    # 只有中央渔场的近岸单鱼在两次常规复核均失败后才补检。沿海、走线沿用原判定。
    locked = ctx.target_fish
    if (ctx.config.mode == FishingMode.FARM and not locked.is_gold
            and locked.label in ("river_blue", "fish_shadow")
            and .40 <= target[1]/before.height <= .56 and .065 <= abs(target[0]/before.width-.5) <= .155):
        anchor = near_farm_body(frame, target) if hud == Hud.READY else None
        if anchor is None:
            anchor = near_farm_body(before, target)
        if anchor is None or not ctx.wait_interruptible(.055):
            trace_skip(ctx, failure, target, frame=frame, near_anchor=anchor is not None)
            return None
        fresh = ctx.grab_frame()
        if (fresh is None or (fresh.width, fresh.height) != (before.width, before.height)
                or classify_hud(fresh) != Hud.READY or ctx.is_stopped()):
            return None
        point = near_farm_body(fresh, target)
        if point is None or math.dist(point, anchor) > .04*fresh.height:
            trace_skip(ctx, "near_track", target, frame=fresh)
            return None
        if not farm_water_at(fresh, point) or not PondView(fresh.image).clear(point):
            trace_skip(ctx, "near_landing", point, frame=fresh)
            return None
        box = locked.box
        ctx.target_fish = replace(locked, box=PixelRect(point[0]-box.w//2, point[1]-box.h//2, box.w, box.h))
        log.info("抛竿前重新确认近岸鱼影 %s", point)
        return point
    trace_skip(ctx, failure, target, frame=frame)
    return None


def _record_cast(ctx, point):
    # 游戏已接受使用工具。旧的进食疑点不能跨越一次成功抛竿叠加。
    ctx.food_recovery = FoodRecovery()
    ctx.cast_failures = 0
    ctx.stats.casts += 1
    ctx.last_cast_point = point
    ctx.last_reel_outcome = "unknown"
    ctx.publish_state()
    ctx.bite_detector.reset(anchor_center=point)
    return True


def _bite_visible(ctx, frame):
    return ctx.bite_detector.detect_hook(frame).hit is True or cast_bite_button(frame)[0]


def _cast_failed(ctx: FishingContext, reason: str, retract_if_cast: bool = False,
                 *, landing_hint=None, observed_sec=0.) -> bool:
    ctx.character_facing = "unknown"
    if retract_if_cast:
        # 甩竿动画中点击会被吞掉。等浮漂落水后再收，核实界面已经返回持竿。
        delay = max(0., 1.36-ctx.config.cast.cast_settle_ms/1000-observed_sec)
        if not ctx.wait_interruptible(delay):
            return False
        for attempt in range(2):
            check = ctx.grab_frame()
            if check is None or classify_hud(check) != Hud.CAST or ctx.is_stopped():
                break
            if _bite_visible(ctx, check):
                log.info("未对准但已出现咬钩提示，交由提竿处理")
                return _record_cast(ctx, None)
            if landing_hint is not None:
                fish = farm_landed_fish(check, landing_hint)
                if fish is not None:
                    log.info("收竿前浮漂旁重新出现鱼身，保留本竿")
                    return _record_cast(ctx, fish)
            log.info("空抛后收竿，第 %d 次", attempt+1)
            ctx.input.press_action(ctx.config.input.cast_button, hold_ms=85)
            for _ in range(10):
                if not ctx.wait_interruptible(.13):
                    return False
                check = ctx.grab_frame()
                if check is None or classify_hud(check) != Hud.CAST:
                    break
            if check is None or classify_hud(check) != Hud.CAST:
                break
    if getattr(ctx, "target_fish", None) is not None:
        trace_skip(ctx, "empty_cast" if retract_if_cast else "no_wait_icon",
                   ctx.target_fish.center, cause=reason)
    ctx.cast_failures += 1
    ctx.target_fish = None
    if ctx.cast_failures >= 2:
        # 连续 2 次够不到该鱼影（超出海岸空气墙射程或角度受阻），绝不暂停停机，标记跳过并继续沿岸巡逻
        log.warning("%s，连续 %d 次无法触达当前鱼影，自动放弃该点并继续沿岸移动", reason, ctx.cast_failures)
        if ctx.config.mode not in POND_MODES:
            ctx.skip_fish_until = time.perf_counter() + 2.4
        ctx.cast_failures = 0
    else:
        log.warning("%s，准备调整朝向/距离重试 (%d/2)", reason, ctx.cast_failures)
    return False


def _track_hint(history, now, current, scale):
    """仅预测下一帧的小范围搜索中心，必须再由该帧鱼身确认。"""
    if len(history) < 3:
        return current
    last, end = history[-1]
    gap = now-last
    if not 0 < gap <= .15:
        return current
    start, point = history[0]
    dt = last-start
    if dt < .06:
        return current
    dx, dy = end[0]-point[0], end[1]-point[1]
    distance = math.hypot(dx, dy)
    if not 18 <= distance/(scale*dt) <= 220:
        return current
    ratio = min(gap/dt, 14*scale/distance)
    return round(end[0]+dx*ratio), round(end[1]+dy*ratio)


def _same_track(history, now, search, point, scale):
    """镜头稳定后，短暂遮挡时不跳到相距很远的邻鱼。"""
    if point is None or len(history) < 3:
        return point
    dt = now-history[-1][0]
    if math.dist(search, point) > max(20., min(45., 260*dt))*scale:
        return None
    return point


def _cast_prediction(history, now, current, scale):
    """只用实测位置估速，提前量不回写到下一帧的跟踪中心。"""
    if history:
        last, prev = history[-1]
        gap = now-last
        dx, dy = current[0]-prev[0], current[1]-prev[1]
        if gap <= 0 or gap > .20 or math.hypot(dx, dy) > max(12, 300*gap)*scale:
            # 遮挡后重现、镜头突然推近或切换目标时，不能用两条鱼的距离估速。
            history.clear()
        elif len(history) >= 2:
            old = history[0][1]
            vx, vy = prev[0]-old[0], prev[1]-old[1]
            if (math.hypot(dx, dy) >= 2*scale and math.hypot(vx, vy) >= 3*scale
                    and dx*vx+dy*vy <= 0):
                history.clear()
            elif any(last-t >= .075 and math.dist(current, p) <= 1.5*scale
                     for t, p in reversed(history)):
                history.clear()
    history.append((now, current))
    while now-history[0][0] > .24:
        history.popleft()
    t0, p0 = history[0]
    dt = now-t0
    if dt < .06:
        return current, False
    vx = (current[0]-p0[0])/(scale*dt)
    vy = (current[1]-p0[1])/(scale*dt)
    speed = math.hypot(vx, vy)
    if not 18 <= speed <= 220:
        return current, speed >= 32
    lead = min(.16, 18/speed)*scale
    return (current[0]+vx*lead, current[1]+vy*lead), speed >= 32


def cast(ctx: FishingContext, target: tuple[int, int]) -> bool:
    """按下后跟踪鱼影与浮漂，拖动到实线圈覆盖鱼影。若被射程/朝向扇区卡住则提前中断并自动收竿恢复。"""
    cfg = ctx.config.cast
    btn = ctx.config.input.cast_button
    initial = ctx.last_frame
    if ctx.is_stopped() or initial is None or ctx.target_fish is None or classify_hud(initial) != Hud.READY:
        return False
    if low_stamina_hud(initial):
        if empty_meter(initial):
            handle_exhausted(ctx)
            return False
        if can_eat(ctx):
            eat_food(ctx)
            ctx.target_fish = None
            return False
    scale = initial.height/800
    river = _river(ctx)
    farm = ctx.config.mode in POND_MODES
    shoal = ctx.target_fish.label == "shoal"
    marker = None
    matched = False
    near_enough = False
    edge_ok = False
    history = deque()
    range_clamped = False
    moves = 0
    previous_drag = None
    response = 1.0
    peak_step = 0
    stall_steps = 0
    no_marker_frames = 0
    unknown_frames = 0
    invalid_since = None
    start = now = time.perf_counter()
    notice = banner = None
    next_notice = .18
    aiming = exhausted = False
    if river:
        river.attempts += 1
    ctx.input.action_down(btn)
    try:
        while not ctx.is_stopped() and time.perf_counter()-start < cfg.max_hold_ms/1000:
            if not ctx.wait_interruptible(.012):
                return False
            frame = ctx.grab_frame()
            if frame is None or (frame.width, frame.height) != (initial.width, initial.height):
                return False
            hud = classify_hud(frame)
            now = time.perf_counter()
            edge_ok = False
            if hud in (Hud.MAP, Hud.REEL):
                return False
            if hud == Hud.CAST:
                aiming = True
            # 没出现浮漂时保留提示。力气耗尽的动画有时会短暂切换鱼竿图标。
            if marker is None and ctx.config.settle.auto_eat_food:
                # 低值仍可能正常抛竿。不能仅凭橙色数字就提前松开，必须确认独立的 0。
                if empty_meter(frame):
                    exhausted = True
                    break
                if banner is None and (now-start >= next_notice or hud == Hud.UNKNOWN):
                    banner = tool_notice(frame)
                    next_notice = now-start+.22
                if not aiming and notice is None and now-start >= .4:
                    notice = frame
            if hud == Hud.UNKNOWN:
                # 短暂动画遮住右下角时，保留原竿两帧。未知界面上不拖动鼠标。
                if farm and aiming and banner is None and unknown_frames < 2:
                    unknown_frames += 1
                    previous_drag = None
                    continue
                if banner is None:
                    return False
                break
            unknown_frames = 0
            if (now-start)*1000 >= cfg.max_hold_ms:
                break
            search = _track_hint(history, now, target, scale) if farm else target
            current = follow_shadow(frame, search, shoal, river=bool(river), farm=farm)
            if farm:
                current = _same_track(history, now, search, current, scale)
            if current is not None:
                target = current
                aim, moving = _cast_prediction(history, now, current, scale)
            if hud != Hud.CAST:
                continue
            found = cast_marker(frame)
            pool = PondView(frame.image) if farm and found else None
            if found is None or (farm and (not farm_water_at(frame,found,marker=True)
                                           or not pool.clear(found,aiming=True))):
                previous_drag = None
                no_marker_frames += 1
                if farm and found is not None:
                    invalid_since = invalid_since or now
                if farm and ((invalid_since is not None and now-invalid_since > .30) or now-start > 1.1):
                    range_clamped = True
                    break
                # 角色朝向严重背离海面时落点圈可能落在陆地视野外，无需苦等 3 秒，提前中断转向重试
                if no_marker_frames >= 16 and (now - start) >= 0.85:
                    range_clamped = True
                    break
                continue
            no_marker_frames = 0
            invalid_since = None
            marker = found
            ring = ring_geometry(frame, marker, high_bank=True) if river else None
            held = (now-start)*1000 >= cfg.min_hold_ms
            if (farm and current is None and ring and held and not ctx.target_fish.is_gold
                    and (not history or now-history[-1][0] >= .15)
                    and math.dist(target, marker) > 100*scale):
                # 密集池塘拉近时，原鱼可能游远。只有本帧实线圈里已有清楚的另一条鱼才就地松手。
                other = follow_shadow(frame, marker, river=True, farm=True)
                if other is not None and farm_water_at(frame, other, marker=True) and pool.clear(other, aiming=True):
                    ox, oy, rx, ry = ring
                    ex = ((other[0]-marker[0])/scale-ox)/rx
                    ey = ((other[1]-marker[1])/scale-oy)/ry
                    if ex*ex + ey*ey <= .8**2:
                        target = other
                        matched = True
                        break
            if farm and current is None and math.dist(target,marker) <= 100*scale:
                # 镜头拉近时，实线圈会盖住原跟踪点。只用此帧圈内的真实鱼身补锁。
                current = follow_shadow(frame,marker,shoal,river=True,farm=True)
                current = _same_track(history, now, search, current, scale)
                if current is not None:
                    history.clear()
                    target = current
                    aim, moving = _cast_prediction(history, now, current, scale)
            if current is None:
                previous_drag = None
                grace = .52 if farm and ring and math.dist(marker, target) < 100*scale else .35
                if now-(history[-1][0] if history else start) >= grace:
                    break
                continue
            if farm and not (farm_water_at(frame,current,marker=True) and pool.clear(current,aiming=True)):
                previous_drag = None
                if now-start > .65:
                    break
                continue
            if farm and aim != current and not pool.clear(aim, aiming=True):
                aim = current
            # 浮漂图标略高于椭圆中心。以标准画面像素计算偏差和拖动幅度。
            ox, oy, rx, ry = ring or (0, 8, 56, 38)
            dx = (aim[0]-marker[0])/scale - ox
            dy = (aim[1]-marker[1])/scale - oy
            dist = math.hypot(dx, dy)
            if moving and not farm:
                rx, ry = min(rx, 46), min(ry, 31)
            inside = (dx/rx)**2 + (dy/ry)**2 <= 1.
            near_enough = (dx/(rx+14))**2 + (dy/(ry+12))**2 <= 1.
            if farm:
                # 预判只引导圈外拖动。当前实测鱼身已入实线圈时，不能再追圈外的预判点。
                ax, ay = (current[0]-marker[0])/scale-ox, (current[1]-marker[1])/scale-oy
                inside = ring is not None and (ax/rx)**2 + (ay/ry)**2 <= 1.
                near_enough = inside
                if not inside and aim != current:
                    # 预测点进圈但鱼身尚在圈外时，继续把落点向鱼身移动。
                    if (dx/rx)**2 + (dy/ry)**2 <= 1.:
                        dx, dy = ax, ay
                        dist = math.hypot(dx, dy)
            is_solid = ring is not None if river else solid_ring(frame, marker)
            edge_ok = near_enough and is_solid and held
            locked = inside and is_solid
            if locked and held:
                matched = True
                break
            # 根据浮漂自身在拖动方向上的位移估计响应。游动的鱼和镜头推近
            # 都会增大鱼漂间距，单靠两者距离无法判断是否到达扇区边界。
            if previous_drag is not None:
                (px, py), mx, my = previous_drag
                length = math.hypot(mx, my)
                advance = ((marker[0]-px)*mx + (marker[1]-py)*my) / (length*scale)
                if moves >= 2 and length >= 10:
                    measured = max(.10, min(3., advance / length))
                    response = .42*response + .58*measured
                if length >= 6 and advance < .8 and now-start > .55:
                    stall_steps += 1
                else:
                    stall_steps = 0
                previous_drag = None
                if stall_steps >= 7:
                    if edge_ok:
                        matched = True
                    else:
                        range_clamped = True
                    break
            if locked:
                continue
            # 两次小步估计速度。低响应时扩大步幅，靠近目标后连续减速。
            limit = min(cfg.drag_max_step, 50 if moves < 2 else 95 if moves < 4 else 180)
            gain = min(cfg.drag_gain / max(.18, response), limit/max(1., dist))
            mx = round(dx*gain) if abs(dx) >= 4 else 0
            my = round(dy*gain) if abs(dy) >= 4 else 0
            if mx or my:
                edge_ok = False
                ctx.input.move_relative(mx, my)
                previous_drag = marker, mx, my
                peak_step = max(peak_step, round(math.hypot(mx, my)))
                moves += 1
            boxes = []
            ring_center = (marker[0]+round(ox*scale), marker[1]+round(oy*scale))
            for (x, y), w, h, label, color in (
                    (target, 21, 15, "Fish", (60, 240, 80)),
                    (ring_center, rx, ry, "Aim", (40, 190, 255))):
                rect = PixelRect(round(x-w*scale), round(y-h*scale), round(2*w*scale), round(2*h*scale))
                boxes.append(OverlayBox(rect.clamp(frame.width, frame.height), label, color, 2))
            ctx.publish_preview(frame, boxes, stage="DragCast")
    finally:
        ctx.input.action_up(btn)
    if ctx.is_stopped():
        return False
    log.info("拖动抛竿 鱼影=%s 浮漂=%s 拖动=%d 次 按住=%.0fms 实线圈覆盖=%s 受限=%s 最大步幅=%d",
             target, marker, moves, (time.perf_counter()-start)*1000, matched, range_clamped, peak_step)
    # 即使未确认，松键也可能触发抛竿动画。先给界面时间切换，避免旧画面导致立即重按。
    if not ctx.wait_interruptible(cfg.cast_settle_ms/1000):
        return False
    if marker is None and (exhausted or banner is not None or (not aiming and notice is not None)):
        post = ctx.grab_frame()
        if post is None or ctx.is_stopped():
            return False
        if food_hud(post):
            zero = empty_meter(post)
            blocked = False
            if not zero:
                banner = banner or tool_notice(post)
                blocked = banner is not None and stamina_message(ctx, banner)
            if not zero and not blocked and not aiming and notice is not None and banner is None:
                blocked = stamina_message(ctx, notice) or stamina_message(ctx, post)
            if zero or blocked:
                log.warning("抛竿被力气不足拦截，已松开鼠标 reason=%s", "empty_meter" if zero else "tool_notice")
                handle_exhausted(ctx, confirmed_notice=blocked)
                return False
            if low_stamina_hud(post) and can_eat(ctx):
                ctx.target_fish = None
                eat_food(ctx)
                return False
            if not aiming:
                log.info("抛竿未响应，未识别到低力气数字或提示条，画面=%dx%d", post.width, post.height)
    if not matched:
        observed_sec = 0.
        # 只接受松手帧看到的鱼和实线圈。丢影后单独检查落水结果。
        if edge_ok:
            chk = ctx.grab_frame()
            if chk is not None and classify_hud(chk) == Hud.CAST:
                log.info("实线圈已贴近或覆盖鱼影，保留本次抛竿等待咬钩")
                matched = True
        if not matched and farm:
            # 观察到真正收竿前，覆盖甩竿动画和落水两段。圈被鱼群挡住时仍可凭新鲜浮漂复核。
            for _ in range(11):
                if not ctx.wait_interruptible(.13):
                    return False
                observed_sec += .13
                landed = ctx.grab_frame()
                if landed is None or ctx.is_stopped():
                    return False
                state = classify_hud(landed)
                if state == Hud.UNKNOWN:
                    continue
                if state != Hud.CAST:
                    break
                fish = farm_landed_fish(landed, marker or target)
                if fish is not None or _bite_visible(ctx, landed):
                    target = fish or marker or target
                    matched = True
                    log.info("落水复核发现浮漂旁有鱼或已咬钩，保留本竿")
                    break
        if not matched:
            if marker is None and moves == 0:
                reason = "抛竿未响应或未见浮漂"
            elif range_clamped:
                reason = "抛竿距离或朝向扇区受限，无法拖到目标"
            elif (now-start)*1000 < cfg.max_hold_ms:
                reason = "追踪中断，未确认实线圈覆盖目标"
            else:
                reason = "瞄准超时，未确认实线圈覆盖目标"
            return _cast_failed(ctx, reason, retract_if_cast=True, observed_sec=observed_sec,
                                landing_hint=(marker or target) if farm else None)
    frame = ctx.grab_frame()
    # 输入未响应时给场景留出恢复时间，避免站在同一条鱼前连续点按。
    until = time.perf_counter() + 2.
    while frame is not None and classify_hud(frame) == Hud.READY and time.perf_counter() < until:
        if not ctx.wait_interruptible(.1):
            return False
        frame = ctx.grab_frame()
    if frame is None or classify_hud(frame) != Hud.CAST:
        return _cast_failed(ctx, "抛竿后未见等待图标")
    return _record_cast(ctx, target)


def reel(ctx: FishingContext) -> bool:
    """提竿一次，只有出现卷轮才持续拉线。白黄线长按、红线短点。"""
    cfg = ctx.config.tension
    btn = ctx.config.input.reel_button
    ctx.tension_controller.reset()
    started = time.perf_counter()
    down = False
    had_reel = False
    tracker = LineTracker()
    missing_since = None
    off_since = None
    last_color = ""
    last_reason = ""
    red_taps = 0
    outcome = "timeout"
    last_hud = Hud.UNKNOWN
    was_gold = bool(ctx.target_fish and getattr(ctx.target_fish, "is_gold", False))
    banner_frames = 0
    poll_sec = max(0.005, cfg.poll_interval_ms / 1000)
    try:
        if ctx.is_stopped():
            return False
        if ctx.last_frame is None or classify_hud(ctx.last_frame) != Hud.REEL:
            ctx.input.action_down(btn)
            down = True
        while not ctx.is_stopped() and time.perf_counter() - started < cfg.max_reel_sec:
            grab_t0 = time.perf_counter()
            frame = ctx.grab_frame()
            if frame is None:
                outcome = "lost_frame"
                break
            now = time.perf_counter()
            grab_dt = max(0.0, now - grab_t0)
            hud = classify_hud(frame)
            last_hud = hud
            if hud == Hud.UNKNOWN and had_reel:
                # 角色、浪花短暂遮住卷轮时先松键观察，保留当前拉线，禁止盲按。
                if down:
                    ctx.input.action_up(btn)
                    down = False
                if missing_since is None:
                    missing_since = now
                if now - missing_since < .48:
                    if not ctx.wait_interruptible(.02):
                        return False
                    continue
            if hud in (Hud.MAP, Hud.UNKNOWN):
                outcome = "lost_hud"
                break
            missing_since = None
            if hud == Hud.REEL:
                had_reel = True
                off_since = None
                reading = tracker.read(frame, reel_confirmed=True)
                sample = reading.sample
                now = time.perf_counter()
                decision = ctx.tension_controller.step_live(sample, now, sea=ctx.config.mode == FishingMode.PATROL)
                hold = decision.command == ReelCommand.HOLD
                if hold != down:
                    (ctx.input.action_down if hold else ctx.input.action_up)(btn)
                    down = hold
                if decision.command == ReelCommand.TAP:
                    # 单次点按在下一次抓屏前完成，避免慢帧把短点拖成长按。
                    ctx.input.action_down(btn)
                    try:
                        if not ctx.wait_interruptible(decision.tap_ms / 1000):
                            return False
                    finally:
                        ctx.input.action_up(btn)
                        ctx.tension_controller.tap_released(time.perf_counter())
                    red_taps += 1
                if reading.color != last_color or (reading.color == "unknown" and last_reason != decision.reason):
                    log.info("卷轮 鱼线=%s 动作=%s 分辨率=%dx%d", reading.color, decision.reason, frame.width, frame.height)
                    last_color = reading.color
                    last_reason = decision.reason
                ctx.stats.last_tension = sample.filtered_tension
                ctx.stats.last_zone = reading.color
                ctx.publish_preview(frame, reading.overlays, stage="Reel " + reading.color)
                ctx.publish_state()
            else:
                if down and (had_reel or (now - started) * 1000 >= ctx.config.bite.hook_hold_ms):
                    ctx.input.action_up(btn)
                    down = False
                if had_reel and off_since is None:
                    off_since = now
                banner_frames = banner_frames + 1 if catch_banner(frame) else 0
                if banner_frames >= 2:
                    outcome = "caught"
                    ctx.publish_preview(frame, [], stage="FishReward")
                    break
                if (
                    hud == Hud.READY
                    or (off_since is not None and now - off_since > 3.0)
                    or (not had_reel and now - started > 5.0)
                ):
                    outcome = "unconfirmed"
                    break
            # 实机抓屏已耗时 ~38ms 时不再额外叠加完整 20ms 空等，提升张力响应帧率；离线/单测抓屏耗时≈0 则维持原轮询步长
            rem_wait = max(0.004 if grab_dt >= poll_sec * 0.75 else 0.005, poll_sec - grab_dt)
            if not ctx.wait_interruptible(rem_wait):
                return False
    finally:
        if down:
            ctx.input.action_up(btn)
        ctx.stats.last_tension = 0.0
        ctx.stats.last_zone = "safe"
        ctx.last_reel_outcome = outcome
        ctx.publish_state()
    log.info("收线结果=%s 卷轮=%s 红线短点=%d 耗时=%.2fs", outcome, had_reel, red_taps, time.perf_counter() - started)
    if outcome == "lost_hud" and (had_reel or ctx.config.mode in POND_MODES) and last_hud == Hud.UNKNOWN:
        # 钓到新鱼时会先切入全屏特写动画 (Hud.UNKNOWN)，随后弹出需点击结束的新鱼对话框；记录时间窗供覆盖层接管。
        ctx.recent_reel_lost_hud_at = time.perf_counter()
        ctx.recent_reel_was_gold = was_gold
    else:
        ctx.recent_reel_lost_hud_at = 0.0
        ctx.recent_reel_was_gold = False
    if outcome != "caught":
        ctx.stats.missed_bites += 1
        ctx.target_fish = None
    return not ctx.is_stopped()
