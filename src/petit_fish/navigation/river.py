"""沿绘制的岸线横移。大地图用于低频位置校正，镜头方位独立估算。"""
from __future__ import annotations

import logging
import math
import time

import cv2
import numpy as np

from petit_fish.core.config import resolve_project_path
from petit_fish.core.types import FishingMode, PixelRect, Pose2D
from petit_fish.vision.fish_shadow import segment_river
from petit_fish.vision.fishing_hud import Hud, classify_hud
from petit_fish.vision.roi import imread_unicode
from .localizer import wrap_angle_deg
from .river_map import RiverMap, StartMap, offscreen_player, player_marker

log = logging.getLogger("petit_fish.river")


class ShorePath:
    """按绘制方向定义左右岸。反走时对调横移键，镜头仍朝原来那片水。"""

    def __init__(self, route):
        points = route.positions
        settings = route.info.river
        self.closed = settings.travel == "circuit"
        self.repeat = settings.travel != "once"
        if len(points) < (3 if self.closed else 2):
            raise ValueError("环绕鱼塘至少画三个点，沿河岸至少画两个点。")
        self.legs = list(zip(points, points[1:]))
        if self.closed:
            self.legs.append((points[-1], points[0]))
        for a, b in self.legs:
            if math.hypot(a.x-b.x, a.y-b.y) <= max(a.arrive_radius or 4, b.arrive_radius or 4)*1.5:
                raise ValueError("相邻路点太近。环线会自动闭合，末点请勿重复点击起点。")
        # 图像坐标 y 向下，顺时针绕池时水在行进方向右侧。
        signed = sum(a.x*b.y-b.x*a.y for a, b in self.legs)
        if settings.water_side in ("inside", "outside"):
            if not self.closed or abs(signed) < 1:
                raise ValueError("请画出围绕水面的环线，或指定水在路线左侧或右侧。")
            self.side = 1 if signed > 0 else -1
            if settings.water_side == "outside":
                self.side *= -1
        else:
            self.side = 1 if settings.water_side == "right" else -1
        self.index = None
        self.direction = 1

    @staticmethod
    def distance(pose, leg):
        a, b = leg
        dx, dy = b.x-a.x, b.y-a.y
        t = ((pose.x-a.x)*dx+(pose.y-a.y)*dy)/(dx*dx+dy*dy)
        t = max(0., min(1., t))
        return math.hypot(pose.x-a.x-t*dx, pose.y-a.y-t*dy)

    def locate(self, pose):
        if self.index is None:
            self.index = min(range(len(self.legs)), key=lambda i: self.distance(pose, self.legs[i]))
        a, b = self.legs[self.index]
        if self.distance(pose, (a, b)) > max(12., (b.arrive_radius or 4)*3):
            raise ValueError("角色离绘制的岸线过远，请走到线上再启动。")
        return (a, b) if self.direction == 1 else (b, a)

    def advance(self):
        self.index += self.direction
        if 0 <= self.index < len(self.legs):
            return True
        if not self.repeat:
            return False
        if self.closed:
            self.index = 0
        else:
            self.direction *= -1
            self.index += self.direction
        return True


def shore_tilt(frame, config):
    """只在近似横贯视野的直岸上测镜头偏角，桥板和孤立短边不作依据。"""
    if frame is None or not isinstance(frame.image, np.ndarray):
        return None
    small = cv2.resize(frame.image, (960,600), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    water, _ = segment_river(hsv, (960,600), PixelRect(0,0,960,600), config)
    gray = cv2.cvtColor(cv2.GaussianBlur(small, (5,5), 0), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 95) & cv2.dilate(water, np.ones((27,27), np.uint8))
    edges[:105] = edges[430:] = 0
    edges[:, :40] = edges[:, 910:] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 40, minLineLength=90, maxLineGap=12)
    if lines is None:
        return None
    votes = []
    for x, y, u, v in lines.reshape(-1,4):
        angle = -math.degrees(math.atan2(v-y, .75*(u-x)))
        if abs(angle) <= 35:
            votes.append((angle, x, u))
    if len(votes) < 2:
        return None
    angles, left, right = np.asarray(votes).T
    support = np.abs(angles[:,None]-angles) < 7.
    weights = right-left
    best = support[np.argmax(support @ weights)]
    if (weights[best].sum() < .60*weights.sum() or right[best].max()-left[best].min() < 300
            or best.sum() < 2):
        return None
    return float(np.median(angles[best]))


def flank_water(frame, config):
    """镜头沿岸看时，先把位于屏幕一侧的窄河转到前方。"""
    if frame is None or not isinstance(frame.image, np.ndarray):
        return 0
    view = cv2.resize(frame.image, (480,300), interpolation=cv2.INTER_AREA)
    mask, _ = segment_river(cv2.cvtColor(view, cv2.COLOR_BGR2HSV), (480,300),
                            PixelRect(0,0,480,300), config)
    left, center, right = [(mask[74:198,x:x+65] > 0).mean() for x in (96,208,319)]
    if center < .40 and max(left,right) > .42 and min(left,right) < .11:
        return -1 if left > right else 1
    return 0


def view_rotation(before, after):
    """由静止时地表的旋转估计实际转镜量，屏蔽人物和 HUD。"""
    if before is None or after is None:
        return None
    def gray(frame):
        small = cv2.resize(frame.image, (640,400), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    src, dst = gray(before), gray(after)
    mask = np.zeros_like(src)
    mask[80:360,60:580] = 255
    mask[145:,250:390] = 0
    p = cv2.goodFeaturesToTrack(src, 160, .004, 10, mask=mask)
    if p is None or len(p) < 16:
        return None
    q, ok, err = cv2.calcOpticalFlowPyrLK(src,dst,p,None,winSize=(25,25))
    good = (ok[:,0] > 0) & (err[:,0] < 16)
    if good.sum() < 16:
        return None
    mat, keep = cv2.estimateAffine2D(p[good],q[good])
    if mat is None or keep.sum() < max(14, good.sum()*.45):
        return None
    a, b = mat[0,:2]
    c, d = mat[1,:2]
    if not (.82 < a < 1.18 and .82 < d < 1.18 and b*c < 0 and .12 < abs(c/b) < 2.5):
        return None
    # 俯视投影沿纵轴压缩，两个交叉项的乘积可抵消其一阶影响。
    angle = math.degrees(math.asin(min(1.,math.sqrt(-b*c))))
    return math.copysign(angle, b) if 1.2 < angle < 24 else None


class ShoreMotion:
    """河岸和中央渔场共用的持竿横移与鱼影复核。"""

    def _wait_hud(self, hud):
        # 等连续两帧，跳过开关地图的淡入淡出动画。
        consecutive = 0
        for _ in range(26):
            if not self.ctx.wait_interruptible(.09):
                return None
            frame = self.ctx.grab_frame()
            if frame is None:
                return None
            consecutive = consecutive+1 if classify_hud(frame) == hud else 0
            if consecutive >= 2:
                return frame
        return None

    def _ready(self):
        frame = self.ctx.grab_frame()
        if frame is None or classify_hud(frame) != Hud.READY:
            raise ValueError("钓鱼后未回到持竿状态，暂停恢复视角。")
        return frame

    def _restore_view(self):
        # 钓鱼管线只记转镜的水平输入，不包含长按拖动浮漂的鼠标位移。
        ctx = self.ctx
        cap = ctx.config.navigation.max_turn_dx_per_step
        if self.resume_walk and self._wait_hud(Hud.READY) is None:
            raise ValueError("收竿后没有回到持竿状态，已停止。")
        while self.aim_turn and not ctx.is_stopped() and not ctx.engine.is_paused:
            self._ready()
            dx = max(-cap, min(cap, -self.aim_turn))
            ctx.input.move_relative(dx, 0)
            self.aim_turn += dx
            if not ctx.wait_interruptible(.055):
                return

    def _walk(self, key, seconds, scan, sprint=False):
        """边走边看。初次见鱼立即松键，停稳后在原位置附近多帧复核。"""
        from petit_fish.fishing.live import _find_fish

        ctx = self.ctx
        start = time.perf_counter()
        candidate = None
        scan_after = max(ctx.skip_fish_until, start + (.12 if self.resume_walk else 0.))
        self.resume_walk = False
        ctx.input.key_down(key)
        ctx.character_facing = "side"
        try:
            if sprint:
                ctx.input.key_down(ctx.config.navigation.sprint_key)
            if self.pending_jump:
                if not ctx.wait_interruptible(.045):
                    return False
                self.pending_jump = False
                ctx.input.press_key(ctx.config.navigation.jump_key, hold_ms=75)
                scan = False
            while time.perf_counter()-start < seconds:
                if not ctx.wait_interruptible(.035):
                    return False
                if not scan or time.perf_counter() < scan_after:
                    continue
                frame = ctx.grab_frame()
                if frame is None or classify_hud(frame) != Hud.READY:
                    raise ValueError("巡岸中持竿画面丢失。")
                result = _find_fish(ctx, frame)
                if result.hit:
                    candidate = result.detail["best"]
                    break
                ctx.publish_preview(frame, result.overlays, stage="RiverScan")
        finally:
            if sprint:
                ctx.input.key_up(ctx.config.navigation.sprint_key)
            ctx.input.key_up(key)
            self.walk_time = time.perf_counter() - start
        if candidate is None:
            return False
        return self._confirm_fish(candidate)

    def _confirm_fish(self, candidate):
        from petit_fish.fishing.live import scan_ready
        ctx = self.ctx
        # 河床石块、桥影也可能有很高的暗部对比度。停稳后复核位移。
        weak = not candidate.is_gold and candidate.label != "river_blue"
        settled = None
        motion = 0.
        for i in range(max(5 if weak else 2, ctx.config.fish_shadow.confirm_frames-1)):
            if not ctx.wait_interruptible(.075):
                return False
            frame = ctx.grab_frame()
            if frame is None:
                return False
            result = scan_ready(ctx, frame)
            near = [c for c in result.detail.get("candidates", []) if c.is_gold == candidate.is_gold
                    and math.dist(c.center, candidate.center) < frame.width*.085]
            if not near:
                return False
            candidate = min(near, key=lambda c: math.dist(c.center, candidate.center))
            if i == 1:
                settled = candidate.center
            if settled:
                motion = max(motion, math.dist(settled, candidate.center))
                if motion >= frame.width*.003 and i+1 >= ctx.config.fish_shadow.confirm_frames:
                    break
        if weak and motion < frame.width*.002:
            ctx.skip_fish_until = time.perf_counter()+.60
            self.resume_walk = True
            return False
        log.info("河鱼锁定 %s 位置=%s 移动=%.1f", candidate.label, candidate.center, motion)
        ctx.patrol_lock = (frame.timestamp, candidate)
        ctx.target_fish = candidate
        ctx.stats.spots_visited += 1
        ctx.publish_state()
        ctx.publish_preview(frame, result.overlays, stage="RiverFish")
        return True


class RiverDriver(ShoreMotion):
    def __init__(self, ctx, route):
        self.ctx = ctx
        self.route = route
        self.settings = route.info.river
        self.base = imread_unicode(resolve_project_path(route.info.map_image, ctx.project_root))
        if self.base is None:
            raise ValueError("找不到河鱼底图，请重新导入截图。")
        h, w = self.base.shape[:2]
        if not all(0 <= p.x < w and 0 <= p.y < h for p in route.positions):
            raise ValueError("路线中有点位超出底图，请重新绘制。")
        self.path = ShorePath(route)
        self.high_bank = False
        self.resume_walk = False
        self.map = (RiverMap(self.base, self.settings.calibration) if self.settings.calibration
                    else StartMap(self.base, route.positions))
        if isinstance(self.map, StartMap):
            self.path.index = 0
        self.speed = {}
        self.pending_jump = route.positions[0].action == "jump" and self.path.index == 0
        self.target = None
        self.reading_map = False
        self.camera = None
        self.px_per_degree = None
        self.pose = None
        self.last_fix = None
        self.walked = 0.
        self.leg_time = 0.
        self.aim_turn = 0
        self.initial_pace = True
        self.measured = []
        self.turn_since_fix = 0.
        self.short_hops = 0
        self.run_measured = False
        self.recovering = False
        self.previous_error = None
        self.by_time = self.settings.walk_px_s is not None and self.settings.calibration is None
        self.one_lap = False
        self.lap_start = None
        self.lap_complete = False
        self.map_reads = self.attempts = 0
        self.map_time = self.max_offset = 0.
        self.initial_yaw = None
        self.pan_home = None
        self.pan_vector = None

    def _auto_pose(self):
        ctx = self.ctx
        # 避开地图刚打开时的暗场，橙色箭头在淡入过程中尚未达到正常亮度。
        if not ctx.wait_interruptible(.19):
            raise ValueError("定位已中断。")
        frame = ctx.grab_frame()
        if frame is None or classify_hud(frame) != Hud.MAP:
            raise ValueError("地图已关闭，停止本次定位。")
        w, h = frame.width, frame.height
        home = cv2.resize(frame.image,(96,60),interpolation=cv2.INTER_AREA)
        if self.pan_home is not None and np.mean(cv2.absdiff(home,self.pan_home)>25) < .065:
            x,y,tx,ty = self.pan_vector
        else:
            marker = player_marker(frame.image)
            hint = offscreen_player(frame.image) if marker is None else None
            if hint is None:
                try:
                    expected = self.map.register(frame.image)
                except ValueError:
                    # 角色在地图上缘时已经能看到橙色箭头，渔场主体仍在画面外。
                    if marker is None or marker[0][1] >= .32*h:
                        if self.one_lap:
                            ctx.archiver.save_snapshot("MapLost", frame.image)
                        raise
                    hint = marker[0]
                else:
                    pose = self.map.locate(frame.image)
                    if pose is not None:
                        return pose
            if hint is not None:
                expected = hint
            x = int(max(.18*w, min(.82*w, expected[0])))
            y = int(max(.18*h, min(.70*h, expected[1])))
            tx, ty = w*.5, h*.45
            if hint is not None and hint[1] < .32*h:
                tx, ty = w*(.5 + (hint[0]/w-.5)*.13), min(h*.71,y+h*.49)
            if abs(x-w*.5) < w*.10 and abs(y-h*.45) < h*.10:
                raise ValueError("看不到角色，请站在起点附近并确保橙色标记无遮挡。")
        check = ctx.grab_frame()
        if check is None or classify_hud(check) != Hud.MAP or ctx.is_stopped() or ctx.engine.is_paused:
            raise ValueError("地图已关闭，取消拖动。")
        ctx.input.mouse_down("left", x, y)
        try:
            for i in range(1, 6):
                if not ctx.wait_interruptible(.04):
                    raise ValueError("地图移动已中断。")
                ctx.input.move_client(round(x+(tx-x)*i/5), round(y+(ty-y)*i/5))
        finally:
            ctx.input.mouse_up("left")
        if not ctx.wait_interruptible(.28):
            raise ValueError("定位已中断。")
        frame = self._wait_hud(Hud.MAP)
        pose = None
        if frame is not None:
            if self.one_lap:
                ctx.archiver.save_snapshot("MapFix", frame.image)
            self.map.register(frame.image)
            pose = self.map.locate(frame.image)
            if pose is None and ctx.wait_interruptible(.21):
                frame = ctx.grab_frame()
                if frame is not None and classify_hud(frame) == Hud.MAP:
                    self.map.register(frame.image)
                    pose = self.map.locate(frame.image)
        if pose is None:
            raise ValueError("地图内未找到角色，请站在岸线起点并确认大地图能看见完整渔场。")
        self.pan_home = home
        self.pan_vector = x,y,tx,ty
        return pose

    def _peek(self):
        ctx = self.ctx
        frame = ctx.grab_frame()
        hud = classify_hud(frame) if frame is not None else Hud.UNKNOWN
        if hud not in (Hud.READY, Hud.MAP):
            raise ValueError("请先拿出鱼竿并关闭其他菜单。")
        self.reading_map = True
        try:
            if hud == Hud.READY:
                ctx.input.press_key(self.settings.map_key)
            frame = self._wait_hud(Hud.MAP)
            if frame is None:
                raise ValueError("未确认大地图打开，请检查地图键和界面缩放。")
            try:
                pose = self._auto_pose() if isinstance(self.map, StartMap) else self.map.locate(frame.image)
            finally:
                if not ctx.is_stopped() and not ctx.engine.is_paused:
                    check = ctx.grab_frame()
                    if check is not None and classify_hud(check) == Hud.MAP:
                        ctx.input.press_key(self.settings.close_key)
            if self._wait_hud(Hud.READY) is None:
                raise ValueError("关图后未确认持竿待机，请检查关闭键。")
        finally:
            self.reading_map = False
        ctx.navigator.last_pose = pose
        ctx.stats.player_pos = (pose.x, pose.y)
        ctx.stats.player_yaw = pose.yaw_deg
        ctx.publish_state()
        return pose

    def _publish_pose(self, x, y, estimated=True):
        ctx = self.ctx
        self.pose = Pose2D(x, y, self.camera, source="river_estimate" if estimated else "river_map")
        ctx.navigator.last_pose = self.pose
        ctx.stats.player_pos = (x,y)
        ctx.stats.player_yaw = self.camera
        ctx.publish_state()

    def _turn(self, degrees):
        """在 3D 画面完成整次转镜。侧移会改变身体箭头，但不会改变镜头方向。"""
        ctx = self.ctx
        cfg = ctx.config.navigation
        requested = degrees
        before = ctx.grab_frame()
        if before is None or classify_hud(before) != Hud.READY:
            raise ValueError("转镜前未能确认持竿画面。")
        for _ in range(32):
            if abs(degrees) <= 3.5:
                self.turn_since_fix += abs(requested-degrees)
                log.info("巡岸转镜 %.1f° 镜头=%.1f 灵敏度=%.2f", requested-degrees,
                         self.camera, self.px_per_degree or cfg.yaw_px_per_deg)
                return
            if ctx.is_stopped() or ctx.engine.is_paused:
                return
            gain = self.px_per_degree or cfg.yaw_px_per_deg
            # 起始灵敏度未知，先给足可观测位移，再用画面估算每度对应的鼠标量。
            cap = min(cfg.max_turn_dx_per_step*2, max(16, round(8*gain)) if self.px_per_degree else 38)
            dx = round(max(-cap, min(cap, degrees*gain)))
            if abs(dx) > cfg.max_turn_dx_per_step:
                ctx.input.move_relative(dx//2, 0)
                if not ctx.wait_interruptible(.018):
                    return
                ctx.input.move_relative(dx-dx//2, 0)
            else:
                ctx.input.move_relative(dx, 0)
            ctx.character_facing = "unknown"
            if not ctx.wait_interruptible(.115):
                return
            after = ctx.grab_frame()
            if after is None or classify_hud(after) != Hud.READY:
                raise ValueError("转镜时失去持竿画面。")
            delta = view_rotation(before, after)
            if delta is not None and dx*delta > 0 and 1 <= dx/delta <= 40:
                # 实机俯视投影的视差使光流比实际水平旋转量略小。
                delta *= 1.13
                self.px_per_degree = dx/delta if self.px_per_degree is None else .6*gain+.4*dx/delta
            else:
                delta = dx/gain
            self.camera = wrap_angle_deg(self.camera + delta)
            degrees -= delta
            before = after
        raise ValueError("转镜未完成，请检查游戏灵敏度。")

    def _fix_position(self):
        started = time.perf_counter()
        ctx = self.ctx
        if self.by_time:
            frame = ctx.grab_frame()
            if frame is None or classify_hud(frame) != Hud.READY:
                raise ValueError("请拿出鱼竿，关掉地图，站在起点面向水面。")
            p = self.route.positions[0]
            pose = Pose2D(p.x, p.y, 0., source="river_estimate")
        else:
            pose = self._peek()
        if self.last_fix is None:
            # 截图像素随大地图缩放及分辨率变化。用短程实测修正初始速度。
            if isinstance(self.map, StartMap):
                scale = self.map.scale or 1.
                height = ctx.last_frame.height if self.map.last_view is not None else 1600
            else:
                scale = self.map.cal.scale
                height = self.map.cal.frame_height
            self.speed = {False: 100*height/1600/scale, True: 165*height/1600/scale}
            if self.one_lap:
                self._start_lap(pose)
            a, b = self.path.legs[0] if self.one_lap else self.path.locate(pose)
            if self.by_time:
                self.speed = {False: self.settings.walk_px_s, True: self.settings.walk_px_s*1.65}
                self.initial_pace = False
                self.run_measured = True
            self.camera = wrap_angle_deg(math.degrees(math.atan2(b.y-a.y,b.x-a.x))
                                         + self.path.side*self.path.direction*90)
            if self.initial_yaw is not None:
                self.camera = self.initial_yaw
            flank = flank_water(ctx.last_frame, ctx.config.fish_shadow) if self.initial_yaw is None else 0
            if flank:
                # 只在一侧有大面积水、前方无水时尝试一次。
                self.camera = wrap_angle_deg(self.camera-flank*90)
                self._turn(flank*90)
                if flank_water(ctx.last_frame, ctx.config.fish_shadow):
                    raise ValueError("水面仍在画面侧方，请将镜头转向水面后开始。")
            tilt = shore_tilt(ctx.last_frame, ctx.config.fish_shadow)
            if self.initial_yaw is None and tilt is not None and abs(tilt) > 8:
                self.camera = wrap_angle_deg(self.camera+tilt)
                log.info("起点岸线偏角 %.1f°，横移前先回正", tilt)
        elif self.measured:
            dx, dy = pose.x-self.last_fix.x, pose.y-self.last_fix.y
            moved = math.hypot(dx, dy)
            px = sum(m[0] for m in self.measured)
            py = sum(m[1] for m in self.measured)
            expected = math.hypot(px, py)
            straight = expected >= .90*sum(math.hypot(m[0],m[1]) for m in self.measured)
            if straight and expected > 10:
                if moved < max(3., .08*expected):
                    raise ValueError("沿岸移动受阻，请检查桥头或标记下台阶位置。")
                # 已知正在横移时才参考箭头。不得把身体转向直接当成镜头转向。
                delta = wrap_angle_deg(math.degrees(math.atan2(dy,dx)-math.atan2(py,px)))
                heading = wrap_angle_deg(pose.yaw_deg - math.degrees(math.atan2(py,px)))
                if self.walked >= .6 and abs(wrap_angle_deg(heading-delta)) < 17:
                    delta = .65*heading+.35*delta
                if abs(delta) < 40:
                    self.camera = wrap_angle_deg(self.camera+delta)
                modes = {m[2] for m in self.measured}
                if len(modes) == 1 and .33 < moved/expected < 2.5:
                    mode = modes.pop()
                    factor = .25+.75*moved/expected
                    if self.attempts and self.initial_pace:
                        factor = max(.82, factor)
                    self.speed[mode] *= factor
                    if mode:
                        self.run_measured = True
                    if self.initial_pace and not mode:
                        self.speed[True] *= factor
            self.initial_pace = False
        self.last_fix = pose
        self.walked = 0.
        self.turn_since_fix = 0.
        self.measured.clear()
        self._publish_pose(pose.x, pose.y, self.by_time)
        if self.by_time:
            log.info("按起点估算位置，走速 %.1f 像素/秒。本轮不开地图，遇到障碍请按 F10。", self.speed[False])
            return
        self.map_reads += 1
        self.map_time += time.perf_counter()-started
        offset = min(self.path.distance(pose,leg) for leg in self.path.legs)
        self.max_offset = max(self.max_offset, offset)
        log.info("河鱼定位 x=%.1f y=%.1f 镜头估计=%.1f 角色箭头=%.1f 走速=%.1f 跑速=%.1f 耗时=%.2f秒 偏差=%.1f",
                 pose.x, pose.y, self.camera, pose.yaw_deg, self.speed[False], self.speed[True],
                 time.perf_counter()-started, offset)

    def _start_lap(self, pose):
        """按真实站位拆开当前段，只改变这次试跑的内存路线。"""
        legs = self.path.legs
        i = min(range(len(legs)),key=lambda j:self.path.distance(pose, legs[j]))
        a, b = legs[i]
        if self.path.distance(pose, (a,b)) > max(30.,self.speed[False]*.4):
            raise ValueError("当前位置离岸线太远，未开始绕圈。")
        length = math.hypot(b.x-a.x,b.y-a.y)
        t = ((pose.x-a.x)*(b.x-a.x)+(pose.y-a.y)*(b.y-a.y))/length**2
        if min(t,1-t)*length <= 26:
            i = (i+int(t>.5))%len(legs)
            self.path.legs = legs[i:]+legs[:i]
        else:
            mid = b.model_copy(update=dict(x=a.x+t*(b.x-a.x),y=a.y+t*(b.y-a.y),id=0,action=""))
            self.path.legs = [(mid,b)]+legs[i+1:]+legs[:i]+[(a,mid)]
        self.path.index = 0
        self.pending_jump = self.path.legs[0][0].action == "jump"
        self.lap_start = pose
        log.info("单圈起点实测 (%.1f,%.1f)，从 %d → %d 接入",pose.x,pose.y,a.id,b.id)

    def _need_fix(self):
        if self.by_time:
            return self.pose is None
        if self.pose is None or self.initial_pace:
            return self.pose is None or self.walked >= 1.05
        if self.recovering and self.walked >= .65:
            return True
        if not self.run_measured and self.walked >= .85 and all(m[2] for m in self.measured):
            return True
        # 长直岸线沿用低频校正。密集回折时，防止累计数个拐角的误差。
        if self.walked >= 4.0 or (self.walked >= 1.65 and self.turn_since_fix >= 110):
            return True
        if self.walked < 1.8:
            return False
        a, b = self.path.legs[self.path.index]
        facing = math.degrees(math.atan2(b.y-a.y, b.x-a.x)) + self.path.side*90
        return abs(wrap_angle_deg(facing-self.camera)) >= 50

    def _sharp_turn(self):
        path = self.path
        idx = path.index+path.direction
        if not path.closed and not 0 <= idx < len(path.legs):
            return False
        a,b = path.legs[path.index]
        c,d = path.legs[idx%len(path.legs)]
        return abs(wrap_angle_deg(math.degrees(math.atan2(d.y-c.y,d.x-c.x)-math.atan2(b.y-a.y,b.x-a.x)))) > 50

    def _leg(self):
        # 保持当前段，防止窄河两侧距离相近时跳到对岸。
        path = self.path
        if path.index is None:
            path.locate(self.pose)
        a, b = path.legs[path.index]
        if path.direction < 0:
            a, b = b, a
        tolerance = max(12., (b.arrive_radius or 4)*3, self.speed[False]*.32)
        distance = path.distance(self.pose,(a,b))
        if distance > max(tolerance, self.speed[False]*.78):
            raise ValueError("偏离岸线过远，已停止移动。请核对起点和镜头方向。")
        if self.pose.source == "river_map":
            if distance > tolerance:
                # 只在同一岸段内渐进回正，不跳到隔水的另一条岸线。
                if self.previous_error is not None and distance > self.previous_error*.9:
                    raise ValueError("偏离岸线过远或未能回正，已停止移动。请核对起点和镜头方向。")
                self.recovering = True
                self.previous_error = distance
                log.info("距岸线 %.1f，减速向当前岸段回正", distance)
            else:
                self.recovering = False
                self.previous_error = None
        return a, b

    def _advance(self):
        ctx = self.ctx
        ctx.stats.waypoints_reached += 1
        ctx.publish_state()
        if self.one_lap and self.path.index == len(self.path.legs)-1:
            gap = math.hypot(self.pose.x-self.lap_start.x, self.pose.y-self.lap_start.y)
            self.lap_complete = self.pose.source == "river_map" and gap <= max(30., self.speed[False]*.4)
            log.info("回到起始岸段，距出发点 %.1f 像素，闭环确认=%s", gap, self.lap_complete)
            ctx.engine.stop()
            return False
        if not self.path.advance():
            log.info("本次岸线巡钓已走到终点")
            ctx.engine.stop()
            return False
        a, _ = self.path.legs[self.path.index]
        self.pending_jump = a.action == "jump" and self.path.direction == 1
        self.leg_time = 0.
        return True

    def seek(self):
        """跨抛竿保留进度，长直段和连续拐角按不同间隔校正。"""
        ctx = self.ctx
        cfg = ctx.config.navigation
        fishing = ctx.config.mode == FishingMode.ROUTE
        ctx.patrol_lock = None
        ctx.target_fish = None
        try:
            self._restore_view()
            while not ctx.is_stopped() and not ctx.engine.is_paused:
                if ctx.config.max_duration_min and ctx.stats.elapsed_seconds >= ctx.config.max_duration_min*60:
                    ctx.engine.stop()
                    return False
                if self.leg_time > cfg.waypoint_timeout_sec:
                    raise ValueError("巡岸超时，请检查前方是否有障碍。")
                if self._need_fix():
                    self._fix_position()
                a, b = self._leg()
                self.high_bank = self.path.legs[self.path.index][1].high_bank
                self.target = b
                ctx.stats.current_waypoint = f"{a.id} → {b.id}"
                ctx.publish_state()
                dx, dy = b.x-self.pose.x, b.y-self.pose.y
                dist = math.hypot(dx,dy)
                radius = b.arrive_radius or 4.
                dot = dx*(b.x-a.x)+dy*(b.y-a.y)
                close = (dist < min(self.speed[False]*(.27 if self.pose.source=="river_map" else .14), .35*math.hypot(b.x-a.x,b.y-a.y))
                         and b.action != "jump" and not self.pending_jump)
                if dist <= radius or dot <= 0 or close:
                    last = self.one_lap and self.path.index == len(self.path.legs)-1
                    if self.measured and (last or (self.walked >= 1.3 and self._sharp_turn())):
                        self._fix_position()
                        continue
                    self.short_hops += 1
                    if self.short_hops > len(self.path.legs)+1:
                        raise ValueError("连续路点无法区分，请拉开相邻点间距。")
                    if not self._advance():
                        return False
                    continue
                side = self.path.side*self.path.direction
                # 接近直线上的辅助点时，不能为横向的几像素误差原地大转弯。
                length = math.hypot(b.x-a.x,b.y-a.y)
                if not self.recovering and dot/length < self.speed[False]*.9 and not self._sharp_turn():
                    dx, dy = b.x-a.x, b.y-a.y
                if self.recovering:
                    length = math.hypot(b.x-a.x,b.y-a.y)
                    back = max(0., dot/length-self.speed[False]*.85)
                    dx -= back*(b.x-a.x)/length
                    dy -= back*(b.y-a.y)/length
                desired = math.degrees(math.atan2(dy,dx)) + side*90
                err = wrap_angle_deg(desired-self.camera)
                if abs(err) > max(9., cfg.yaw_deadband_deg):
                    self._turn(err)
                if ctx.is_stopped() or ctx.engine.is_paused:
                    return False
                # 首段只用走速。长直段才跑，末段提前减速。
                sprint = bool(not self.initial_pace and not self.recovering and self.settings.auto_run and cfg.use_sprint
                              and not self.high_bank and not self.pending_jump
                              and dist > max(radius*6,self.speed[False]*1.35))
                pace = self.speed[sprint]
                limit = 1.05 if self.initial_pace else 1.6
                if self.recovering:
                    limit = .75
                if sprint and not self.run_measured:
                    limit = min(limit, 1.05)
                duration = min(limit,max(.06,(dist-radius*.35)/pace))
                if sprint:
                    duration = min(duration,(dist-self.speed[False]*.40)/pace)
                jumped = self.pending_jump
                if jumped:
                    duration = max(.25,min(.35,duration))
                key = cfg.move_left_key if side == 1 else cfg.move_right_key
                scan = fishing and not (self.one_lap and (ctx.stats.catches >= 2 or self.attempts >= 6))
                found = self._walk(key, duration, scan, sprint)
                self.short_hops = 0
                elapsed = self.walk_time
                self.walked += elapsed
                self.leg_time += elapsed
                direction = math.radians(self.camera-side*90)
                step = min(dist, elapsed*pace)
                mx, my = math.cos(direction)*step, math.sin(direction)*step
                if not self.by_time:
                    self.measured.append((mx,my,sprint))
                self._publish_pose(self.pose.x+mx,self.pose.y+my)
                log.info("巡岸 %s %s%s %.2f秒 预计=(%.0f,%.0f)", ctx.stats.current_waypoint,
                         key, "+跑" if sprint else "", elapsed, self.pose.x, self.pose.y)
                if found:
                    self.resume_walk = True
                    return True
                if elapsed < duration*.8:
                    # 初筛后未能稳定复现的倒影，离开一小段再扫描。
                    ctx.skip_fish_until = max(ctx.skip_fish_until, time.perf_counter()+.48)
                if not ctx.wait_interruptible(.68 if jumped else .12):
                    return False
        except ValueError as exc:
            if not ctx.is_stopped() and not ctx.engine.is_paused:
                log.error("河鱼路线停止，%s", exc)
                ctx.engine.stop()
        finally:
            ctx.input.release_all()
        return False
