"""实机钓鱼控制。所有判断依赖当前截图，输入接口也可换成离线回放记录器。"""
from __future__ import annotations

from dataclasses import replace
import logging
import math
import time
from typing import TYPE_CHECKING

from petit_fish.core.types import FishingMode, Frame, OverlayBox, PixelRect, RecognitionResult, ReelCommand
from petit_fish.fishing.food import can_eat, eat_food, food_hud, stamina_message, tool_notice
from petit_fish.vision.cast_aim import follow_shadow, solid_ring
from petit_fish.vision.fish_shadow import PATROL_SCAN_BOTTOM
from petit_fish.vision.fishing_hud import Hud, cast_marker, catch_banner, classify_hud, has_other_tool_hud, low_stamina_hud
from petit_fish.vision.line_color import LineTracker

if TYPE_CHECKING:
    from petit_fish.fishing.actions import FishingContext

log = logging.getLogger("petit_fish.live")


def _scan_limit(ctx: FishingContext) -> float:
    # 定点可钓近处的池鱼，巡逻时仍需躲开脚边的浪花。
    if ctx.config.mode == FishingMode.PATROL:
        return PATROL_SCAN_BOTTOM
    return .62 if ctx.config.mode == FishingMode.FIXED else .51


def _find_fish(ctx: FishingContext, frame: Frame, *, after_step: bool = False) -> RecognitionResult:
    limit = _scan_limit(ctx)
    return ctx.fish_detector.detect(frame, max_y_ratio=max(.54, limit) if after_step else limit,
                                    patrol_sides=ctx.config.mode == FishingMode.PATROL)


def ensure_rod_equipped(ctx: FishingContext, frame: Frame | None = None) -> bool:
    """若当前处于自由移动主界面但手持非鱼竿工具，长按 Tab 并沿鱼竿方向移动鼠标切换回鱼竿。"""
    inp_cfg = ctx.config.input
    if not ctx.is_live or ctx.is_stopped() or not getattr(inp_cfg, "auto_equip_rod", True):
        return False
    probe = frame or ctx.grab_frame()
    if probe is None:
        return False
    if classify_hud(probe) == Hud.READY:
        return True
    if not has_other_tool_hud(probe):
        return False
    now = time.perf_counter()
    if now - float(getattr(ctx, "last_equip_rod_at", 0.0)) < 2.5:
        return False
    # 过滤瞬时动作动画导致的图标短时消失，0.25s 后复核确认仍为其他工具再切轮盘
    if not ctx.wait_interruptible(0.25):
        return False
    recheck = ctx.grab_frame()
    if recheck is None:
        return False
    if classify_hud(recheck) == Hud.READY:
        return True
    if not has_other_tool_hud(recheck):
        return False

    ctx.last_equip_rod_at = time.perf_counter()
    wheel_key = getattr(inp_cfg, "tool_wheel_key", "tab") or "tab"
    dx = int(getattr(inp_cfg, "rod_wheel_dx", 0))
    dy = int(getattr(inp_cfg, "rod_wheel_dy", -180))
    log.info("当前未手持鱼竿，长按 [%s] 并向 (%+d, %+d) 切换鱼竿...", wheel_key.upper(), dx, dy)
    ctx.input.release_all()
    ctx.input.key_down(wheel_key)
    try:
        if not ctx.wait_interruptible(0.28):
            return False
        if dx or dy:
            ctx.input.move_relative(dx, dy)
        if not ctx.wait_interruptible(0.18):
            return False
    finally:
        ctx.input.key_up(wheel_key)

    if not ctx.wait_interruptible(0.55):
        return False
    after = ctx.grab_frame()
    if after is not None and classify_hud(after) == Hud.READY:
        log.info("已自动切换至鱼竿")
        return True
    log.warning("尝试通过 [%s] 轮盘切换鱼竿后仍未识别持竿界面，稍后重试", wheel_key.upper())
    return False


def scan_ready(ctx: FishingContext, frame: Frame) -> RecognitionResult:
    """只在手持鱼竿的自由移动视角寻鱼；若当前手持其他工具则自动按 Tab 切回鱼竿。"""
    hud = classify_hud(frame)
    if hud != Hud.READY:
        if hud == Hud.UNKNOWN and has_other_tool_hud(frame) and ensure_rod_equipped(ctx, frame):
            fresh = ctx.grab_frame()
            if fresh is not None and classify_hud(fresh) == Hud.READY:
                return _find_fish(ctx, fresh)
        return RecognitionResult(False, algorithm=hud.name)
    return _find_fish(ctx, frame)


def align(ctx: FishingContext, target: tuple[int, int], use_current: bool = False) -> tuple[int, int] | None:
    """停步后复核同一目标，实际转镜幅度由上一帧位移修正。丢失目标则放弃本次抛竿。"""
    cfg = ctx.config.navigation
    gain = cfg.yaw_px_per_deg * 90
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
        pad = frame.width*(.14 if previous_dx else .075)
        valid = [f for f in fish if lo-pad < f.center[0] < hi+pad
                 and abs(f.center[1]-target[1]) < frame.height*.105
                 and (ctx.target_fish is None or f.is_gold == ctx.target_fish.is_gold)]
        # 主检测因浪花、转镜上沿截断或暗核短暂闪烁漏检时，在已锁定轨迹附近用局部跟踪续锁同一条鱼，
        # 不扩大全屏寻鱼范围，也不把上一帧旧坐标当作本帧结果。
        if not valid and ctx.target_fish is not None:
            y_lo = frame.height * .075
            y_hi = frame.height * (0.26 if target[1] <= frame.height * .235 else 0.62)
            for x in (expected_x, (expected_x+target[0])/2, target[0]):
                if not frame.width*.03 < x < frame.width*.97:
                    continue
                if target[1] <= frame.height * .235 and not (frame.width*.24 < x < frame.width*.84):
                    continue
                pt = follow_shadow(
                    frame,
                    (round(x), target[1]),
                    ctx.target_fish.label == "shoal",
                    luminous=ctx.target_fish.is_gold,
                )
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
            if attempts >= 4:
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
        near_side = ctx.config.mode in (FishingMode.FIXED, FishingMode.PATROL) and target[1] > frame.height*.43
        if near_side:
            # 近鱼若转到画面正中就会被角色遮住，留出侧向拖竿的余量。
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
    if ctx.config.mode == FishingMode.FIXED:
        return target
    nav_cfg = ctx.config.navigation
    inp = ctx.input
    fh, fw = frame.height, frame.width
    y_ratio = target[1] / max(1.0, float(fh))
    x_ratio = target[0] / max(1.0, float(fw))
    facing = getattr(ctx, "character_facing", "unknown")

    # 横移时鱼刚入镜，斜按 W+D/A 会让落点圈落在沙滩上。转镜负责左右误差，
    # 最后一次动作只允许直走，让角色朝向与镜头方向一致。
    if y_ratio > .465:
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
        if not ctx.wait_interruptible(.245 if y_ratio < .32 else .185):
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
    luminous = bool(ctx.target_fish and ctx.target_fish.is_gold)
    tracked = follow_shadow(post, target, shoal, luminous=luminous)
    if tracked is not None:
        return tracked
    cands = _find_fish(ctx, post, after_step=True).detail.get("candidates", [])
    near = [
        f for f in cands
        if abs(f.center[0] - target[0]) < fw * 0.14 and abs(f.center[1] - target[1]) < fh * 0.14
    ]
    if near:
        best = min(near, key=lambda f: math.hypot(f.center[0] - target[0], f.center[1] - target[1]))
        ctx.target_fish = best
        return best.center
    log.info("回正后鱼影离开视野，重新扫描")
    return None


def _cast_failed(ctx: FishingContext, reason: str, retract_if_cast: bool = False) -> bool:
    ctx.cast_failures += 1
    ctx.target_fish = None
    ctx.character_facing = "unknown"
    if retract_if_cast:
        # 甩竿动画中点击会被吞掉。等浮漂落水后再收，核实界面已经返回持竿。
        delay = max(0., 1.36-ctx.config.cast.cast_settle_ms/1000)
        if not ctx.wait_interruptible(delay):
            return False
        for attempt in range(2):
            check = ctx.grab_frame()
            if check is None or classify_hud(check) != Hud.CAST or ctx.is_stopped():
                break
            if ctx.bite_detector.detect_hook(check).hit:
                log.info("未对准但已出现咬钩提示，交由提竿处理")
                break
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
    if ctx.cast_failures >= 2:
        # 连续 2 次够不到该鱼影（超出海岸空气墙射程或角度受阻），绝不暂停停机，标记跳过并继续沿岸巡逻
        log.warning("%s，连续 %d 次无法触达当前鱼影，自动放弃该点并继续沿岸移动", reason, ctx.cast_failures)
        ctx.skip_fish_until = time.perf_counter() + 2.4
        ctx.cast_failures = 0
    else:
        log.warning("%s，准备调整朝向/距离重试 (%d/2)", reason, ctx.cast_failures)
    return False


def cast(ctx: FishingContext, target: tuple[int, int]) -> bool:
    """按下后跟踪鱼影与浮漂，拖动到实线圈覆盖鱼影。若被射程/朝向扇区卡住则提前中断并自动收竿恢复。"""
    cfg = ctx.config.cast
    btn = ctx.config.input.cast_button
    initial = ctx.last_frame
    if ctx.is_stopped() or initial is None or ctx.target_fish is None or classify_hud(initial) != Hud.READY:
        return False
    if low_stamina_hud(initial) and can_eat(ctx):
        eat_food(ctx)
        ctx.target_fish = None
        return False
    scale = initial.height/800
    shoal = ctx.target_fish.label == "shoal"
    luminous = bool(ctx.target_fish.is_gold)
    marker = None
    matched = False
    near_enough = False
    last_is_solid = False
    range_clamped = False
    moves = 0
    previous_drag = None
    response = 1.0
    peak_step = 0
    stall_steps = 0
    no_marker_frames = 0
    start = now = time.perf_counter()
    last_seen = start
    notice = banner = None
    next_notice = .18
    aiming = exhausted = False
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
            if hud in (Hud.MAP, Hud.REEL):
                return False
            if hud == Hud.CAST:
                aiming = True
            # 没出现浮漂时保留提示。力气耗尽的动画有时会短暂切换鱼竿图标。
            if marker is None and ctx.config.settle.auto_eat_food:
                if low_stamina_hud(frame) and can_eat(ctx):
                    exhausted = True
                    break
                if banner is None and (now-start >= next_notice or hud == Hud.UNKNOWN):
                    banner = tool_notice(frame)
                    next_notice = now-start+.22
                if not aiming and notice is None and now-start >= .4:
                    notice = frame
            if hud == Hud.UNKNOWN:
                if banner is None:
                    return False
                break
            if (now-start)*1000 >= cfg.max_hold_ms:
                break
            current = follow_shadow(frame, target, shoal, luminous=luminous)
            if current is not None:
                target = current
                last_seen = now
            if hud != Hud.CAST:
                continue
            found = cast_marker(frame)
            if found is None:
                previous_drag = None
                no_marker_frames += 1
                # 角色朝向严重背离海面时落点圈可能落在陆地视野外，无需苦等 3 秒，提前中断转向重试
                if no_marker_frames >= 16 and (now - start) >= 0.85:
                    range_clamped = True
                    break
                continue
            no_marker_frames = 0
            marker = found
            # 浮漂图标略高于椭圆中心。以标准画面像素计算偏差和拖动幅度。
            dx = (target[0]-marker[0])/scale
            dy = (target[1]-marker[1])/scale - 8
            dist = math.hypot(dx, dy)
            inside = (dx/56)**2 + (dy/38)**2 <= 1.
            near_enough = (dx/70)**2 + (dy/50)**2 <= 1.
            is_solid = solid_ring(frame, marker)
            last_is_solid = is_solid
            locked = inside and now-last_seen < .20 and is_solid
            if locked and (now-start)*1000 >= cfg.min_hold_ms:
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
                    if near_enough and is_solid and now-last_seen < .20 and (now-start)*1000 >= cfg.min_hold_ms:
                        matched = True
                    else:
                        range_clamped = True
                    break
            if current is None or locked:
                continue
            # 两次小步估计速度。低响应时扩大步幅，靠近目标后连续减速。
            limit = min(cfg.drag_max_step, 50 if moves < 2 else 95 if moves < 4 else 180)
            gain = min(cfg.drag_gain / max(.18, response), limit/max(1., dist))
            mx = round(dx*gain) if abs(dx) >= 4 else 0
            my = round(dy*gain) if abs(dy) >= 4 else 0
            if mx or my:
                ctx.input.move_relative(mx, my)
                previous_drag = marker, mx, my
                peak_step = max(peak_step, round(math.hypot(mx, my)))
                moves += 1
            boxes = []
            ring_center = (marker[0], marker[1]+round(8*scale))
            for (x, y), w, h, label, color in (
                    (target, 21, 15, "Fish", (60, 240, 80)),
                    (ring_center, 56, 38, "Aim", (40, 190, 255))):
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
    if marker is None and (exhausted or banner is not None or (not aiming and notice is not None)) and can_eat(ctx):
        post = ctx.grab_frame()
        if post is None:
            return False
        if food_hud(post):
            low = exhausted or low_stamina_hud(post)
            if not low:
                banner = banner or tool_notice(post)
                low = banner is not None and stamina_message(ctx, banner)
            if not low and not aiming and notice is not None:
                low = stamina_message(ctx, notice) or stamina_message(ctx, post)
            if low:
                log.info("抛竿时检测到力气不足，已松开鼠标，先补充力气再重新找鱼")
                ctx.target_fish = None
                eat_food(ctx)
                return False
            if not aiming:
                log.info("抛竿未响应，未识别到低力气数字或提示条，画面=%dx%d", post.width, post.height)
    if not matched:
        # 若浮漂已是实线圈且紧贴鱼影吸引半径边缘（例如近岸最小射程边界），且成功进入已抛竿状态，允许等待咬钩
        if near_enough and last_is_solid and marker is not None and now-last_seen < .20:
            chk = ctx.grab_frame()
            if chk is not None and classify_hud(chk) == Hud.CAST:
                log.info("实线圈已贴近鱼影吸引圈边缘，保留本次抛竿等待咬钩")
                matched = True
        if not matched:
            reason = "抛竿距离或朝向扇区受限，无法拖到目标" if range_clamped else "瞄准超时，未确认实线圈覆盖目标"
            return _cast_failed(ctx, reason, retract_if_cast=True)
    frame = ctx.grab_frame()
    # 输入未响应时给场景留出恢复时间，避免站在同一条鱼前连续点按。
    until = time.perf_counter() + 2.
    while frame is not None and classify_hud(frame) == Hud.READY and time.perf_counter() < until:
        if not ctx.wait_interruptible(.1):
            return False
        frame = ctx.grab_frame()
    if frame is None or classify_hud(frame) != Hud.CAST:
        return _cast_failed(ctx, "抛竿后未见等待图标")
    ctx.cast_failures = 0
    ctx.stats.casts += 1
    ctx.last_cast_point = target
    ctx.last_reel_outcome = "unknown"
    ctx.publish_state()
    ctx.bite_detector.reset(anchor_center=target)
    return True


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
                decision = ctx.tension_controller.step_live(sample, now)
                hold = decision.command == ReelCommand.HOLD
                if hold != down:
                    (ctx.input.action_down if hold else ctx.input.action_up)(btn)
                    down = hold
                if decision.command == ReelCommand.TAP:
                    # 单次点按在下一次抓屏前完成，避免慢帧把短点拖成长按。
                    ctx.input.action_down(btn)
                    try:
                        if not ctx.wait_interruptible(cfg.red_tap_ms / 1000):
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
    if outcome == "lost_hud" and had_reel and last_hud == Hud.UNKNOWN:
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
