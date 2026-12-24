"""可交互合成《星布谷地》世界跑图 + 自动钓鱼物理仿真器。

完整模拟游戏闭环物理过程：
1. 真实世界地图（优先加载拼接好的「远航星」实景全岛地图 assets/maps/yuanhangxing_island.png）+ 角色物理位置/朝向 + 可碰撞礁石障碍物
2. 右上角实时渲染北朝上小地图（从世界地图实时裁剪 + 白身金尖方向箭头），供纯视觉定位与朝向解算
3. 响应 w/a/s/d/shift/space 移动、绕障、与鼠标相对增量转镜
4. 到达水边/钓点后刷新实机风格光滑深青海面 + 黑色普通鱼影 & 金边发光稀有鱼影
5. 力度条绿区抛竿 -> 浮漂下沉+水花+叹号咬钩 -> 红线张力博弈（无脑长按必断线）-> 结算弹窗跳过
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
import threading
import time

import cv2
import numpy as np

from petit_fish.core.config import get_project_root, resolve_project_path
from petit_fish.vision.roi import imread_unicode, imwrite_unicode


@dataclass
class _SimFish:
    x: float
    y: float
    vx: float
    vy: float
    rx: int
    ry: int
    is_gold: bool


def generate_synthetic_coast_map(width: int = 1280, height: int = 800, seed: int = 2026) -> np.ndarray:
    """当未提供实景岛屿拼图时，生成高纹理特征的海岸大地图用于小地图定位与路线演练。"""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    # 深海与浅海
    canvas[:] = (135, 118, 42)
    cv2.rectangle(canvas, (0, 220), (width, height), (168, 158, 72), -1)
    # 温暖金色沙滩海岸
    pts_beach = np.array(
        [[0, 355], [260, 345], [520, 385], [760, 355], [1040, 345], [width, 370], [width, height], [0, height]],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts_beach], (138, 184, 226))
    # 内陆绿草坡与石板路（提供丰富独一无二的局部地图纹理，杜绝模板匹配歧义）
    pts_grass = np.array(
        [[0, 480], [220, 465], [460, 505], [720, 470], [990, 485], [width, 470], [width, height], [0, height]],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts_grass], (62, 162, 92))
    # 3 座木码头地标
    for dx in (340, 740, 980):
        cv2.rectangle(canvas, (dx - 28, 300), (dx + 28, 430), (68, 118, 168), -1)
        cv2.rectangle(canvas, (dx - 28, 300), (dx + 28, 430), (42, 76, 110), 3)
    # 散落色彩独特的花丛、石块与树木地标，让全岛每处小地图纹理唯一
    for _ in range(95):
        cx = int(rng.integers(30, width - 30))
        cy = int(rng.integers(475, height - 30))
        rad = int(rng.integers(10, 26))
        col = tuple(int(c) for c in rng.integers(35, 225, size=3))
        cv2.circle(canvas, (cx, cy), rad, col, -1)
        cv2.circle(canvas, (cx, cy), rad, (25, 45, 30), 2)
    for _ in range(40):
        cx = int(rng.integers(40, width - 40))
        cy = int(rng.integers(240, 345))
        cv2.rectangle(canvas, (cx - 10, cy - 8), (cx + 10, cy + 8), (75, 130, 155), -1)
    # 细微地形等高线与小路
    cv2.polylines(
        canvas,
        [np.array([[120, 620], [340, 540], [560, 580], [820, 545], [1080, 600]], dtype=np.int32)],
        False,
        (170, 195, 212),
        16,
    )
    return canvas


class MockPetitPlanetEnv:
    """线程安全的《星布谷地》全岛跑图 + 自动钓鱼物理仿真器。"""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        seed: int = 42,
        fast_mode: bool = False,
        world_map_path: str | Path | None = None,
        start_pos: tuple[float, float] | None = None,
        start_yaw: float = -90.0,
        obstacles: list[tuple[float, float, float]] | None = None,
        show_minimap: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.fast_mode = fast_mode
        self.show_minimap = show_minimap
        self._rng = random.Random(seed)
        self._lock = threading.RLock()

        # 加载世界大地图底图（优先使用拼接好的真实「远航星」全岛地图）
        self.world_map = self._load_or_build_world_map(world_map_path)
        self.map_h, self.map_w = self.world_map.shape[:2]

        # 角色 2D 世界物理状态
        if start_pos is not None:
            self.player_x, self.player_y = float(start_pos[0]), float(start_pos[1])
        else:
            # 默认出生在远航星南岸木码头或海岸起点附近
            self.player_x = self.map_w * 0.31
            self.player_y = self.map_h * 0.77
        self.player_yaw: float = float(start_yaw)
        self.yaw_px_per_deg: float = 3.0
        self.obstacles: list[tuple[float, float, float]] = list(obstacles or [])
        self._pressed_keys: set[str] = set()

        # 钓鱼状态机
        self.phase: str = "IDLE"  # IDLE | CHARGING | WAITING | BITING | REELING | SETTLEMENT
        self.cursor_x: int = width // 2
        self.cursor_y: int = int(height * 0.44)
        self.holding_left: bool = False

        self.phase_started_at: float = time.perf_counter()
        self._last_tick: float = time.perf_counter()

        self.power_pos: float = 0.0
        self.power_dir: float = 1.0
        self.bobber_x: float = width * 0.5
        self.bobber_y: float = height * 0.44
        self.bite_delay: float = 0.45 if fast_mode else 1.25
        self.hooked_gold: bool = False

        self.reel_progress: float = 0.0
        self.tension: float = 0.0
        self.thrashing: bool = False
        self.sim_catches: int = 0
        self.sim_gold_catches: int = 0
        self.sim_line_breaks: int = 0
        self.sim_green_casts: int = 0
        self.sim_distance_walked: float = 0.0
        self._dist_since_spawn: float = 0.0

        self._fishes: list[_SimFish] = []
        self._spawn_fishes()

    def _load_or_build_world_map(self, explicit_path: str | Path | None) -> np.ndarray:
        candidates: list[Path] = []
        if explicit_path is not None:
            candidates.append(Path(explicit_path))
        root = get_project_root()
        candidates.append(resolve_project_path("assets/maps/yuanhangxing_island.png", root))
        candidates.append(resolve_project_path("assets/maps/sim_coast_map.png", root))

        for p in candidates:
            if p.exists():
                img = imread_unicode(p)
                if img is not None:
                    return img

        synth = generate_synthetic_coast_map()
        try:
            imwrite_unicode(resolve_project_path("assets/maps/sim_coast_map.png", root), synth)
        except Exception:
            pass
        return synth

    def _spawn_fishes(self) -> None:
        self._fishes.clear()
        w, h = self.width, self.height
        # 将鱼群生成在光滑深青海面内部（避开左上任务栏与下方岸边草地）
        specs = [
            (w * 0.36, h * 0.34, 28, 13, False),
            (w * 0.60, h * 0.38, 34, 15, True),
            (w * 0.48, h * 0.28, 25, 12, False),
        ]
        for bx, by, rx, ry, is_gold in specs:
            jx = self._rng.uniform(-40, 40)
            jy = self._rng.uniform(-18, 18)
            vx = self._rng.choice([-1, 1]) * self._rng.uniform(16, 30)
            vy = self._rng.uniform(-6, 6)
            self._fishes.append(_SimFish(bx + jx, by + jy, vx, vy, rx, ry, is_gold))

    def handle_input(self, event_name: str, payload: dict[str, object]) -> None:
        """接收 MockInputController 的键鼠事件，实时驱动跑图移动与钓鱼物理。"""
        with self._lock:
            now = time.perf_counter()
            self._step_physics(now)

            if event_name == "move_client":
                self.cursor_x = int(payload.get("x", self.cursor_x))
                self.cursor_y = int(payload.get("y", self.cursor_y))
            elif event_name == "move_relative":
                dx = int(payload.get("dx", 0))
                if dx != 0:
                    self.player_yaw = (self.player_yaw + dx / self.yaw_px_per_deg + 180.0) % 360.0 - 180.0
                    # 大幅巡逻转镜后刷新水域鱼群
                    if abs(dx) >= 110 and self.phase == "IDLE":
                        self._spawn_fishes()
            elif event_name == "mouse_down" and payload.get("button") == "left":
                self.holding_left = True
                if self.phase == "IDLE":
                    self.phase = "CHARGING"
                    self.phase_started_at = now
                    self.power_pos = 0.08
                    self.power_dir = 1.0
                elif self.phase == "BITING":
                    self.phase = "REELING"
                    self.phase_started_at = now
                    self.reel_progress = 0.08
                    self.tension = 0.16
                    self.thrashing = False
                elif self.phase == "SETTLEMENT" and (now - self.phase_started_at) >= 0.35:
                    self._close_settlement(now)
            elif event_name == "mouse_up" and payload.get("button") == "left":
                self.holding_left = False
                if self.phase == "CHARGING":
                    if 0.58 <= self.power_pos <= 0.86:
                        self.sim_green_casts += 1
                    self.bobber_x = float(np.clip(self.cursor_x, self.width * 0.24, self.width * 0.78))
                    self.bobber_y = float(np.clip(self.cursor_y, self.height * 0.22, self.height * 0.52))
                    self.hooked_gold = self._is_near_gold(self.bobber_x, self.bobber_y)
                    self.bite_delay = self._rng.uniform(0.32, 0.55) if self.fast_mode else self._rng.uniform(1.0, 1.8)
                    self.phase = "WAITING"
                    self.phase_started_at = now
            elif event_name == "key_down":
                key = str(payload.get("key", "")).lower()
                self._pressed_keys.add(key)
                if self.phase == "SETTLEMENT" and key in {"space", "enter", "return", "f", "e"}:
                    self._close_settlement(now)
            elif event_name == "key_up":
                key = str(payload.get("key", "")).lower()
                self._pressed_keys.discard(key)

    def _is_near_gold(self, x: float, y: float) -> bool:
        for f in self._fishes:
            if f.is_gold and math.hypot(f.x - x, f.y - y) <= 130:
                return True
        return False

    def _close_settlement(self, now: float) -> None:
        self.phase = "IDLE"
        self.phase_started_at = now
        self._spawn_fishes()

    def _collides(self, nx: float, ny: float) -> bool:
        if nx < 70 or nx > self.map_w - 70 or ny < 70 or ny > self.map_h - 70:
            return True
        for ox, oy, rad in self.obstacles:
            if math.hypot(nx - ox, ny - oy) < rad:
                return True
        return False

    def _step_physics(self, now: float) -> None:
        dt = min(0.08, max(0.001, now - self._last_tick))
        self._last_tick = now

        # 1. 角色 2D 世界物理跑图（响应 WASD + Shift + 真实障碍物碰撞）
        if self.phase == "IDLE":
            fwd = (1.0 if "w" in self._pressed_keys else 0.0) - (1.0 if "s" in self._pressed_keys else 0.0)
            strafe = (1.0 if "d" in self._pressed_keys else 0.0) - (1.0 if "a" in self._pressed_keys else 0.0)
            if fwd != 0.0 or strafe != 0.0:
                base_speed = 290.0 if self.fast_mode else 165.0
                if "shift" in self._pressed_keys:
                    base_speed *= 1.45
                rad = math.radians(self.player_yaw)
                # 前方单位向量 (cos, sin)，右方单位向量 (-sin, cos)
                vx = fwd * math.cos(rad) - strafe * math.sin(rad)
                vy = fwd * math.sin(rad) + strafe * math.cos(rad)
                norm = math.hypot(vx, vy)
                if norm > 1e-4:
                    step_dist = base_speed * dt
                    nx = self.player_x + (vx / norm) * step_dist
                    ny = self.player_y + (vy / norm) * step_dist
                    if not self._collides(nx, ny):
                        moved = math.hypot(nx - self.player_x, ny - self.player_y)
                        self.sim_distance_walked += moved
                        self._dist_since_spawn += moved
                        self.player_x, self.player_y = nx, ny
                        if self._dist_since_spawn >= 150.0:
                            self._dist_since_spawn = 0.0
                            self._spawn_fishes()

        # 2. 更新水面鱼影游动边界（限制在光滑深青海面区）
        x_min, x_max = self.width * 0.28, self.width * 0.76
        y_min, y_max = self.height * 0.22, self.height * 0.46
        for f in self._fishes:
            if self.phase == "WAITING":
                dx = self.bobber_x - f.x
                dy = self.bobber_y - f.y
                dist = math.hypot(dx, dy)
                if 16 < dist < 240:
                    f.x += (dx / dist) * 45.0 * dt
                    f.y += (dy / dist) * 45.0 * dt
                    continue
            f.x += f.vx * dt
            f.y += f.vy * dt
            if f.x < x_min or f.x > x_max:
                f.vx *= -1
                f.x = float(np.clip(f.x, x_min, x_max))
            if f.y < y_min or f.y > y_max:
                f.vy *= -1
                f.y = float(np.clip(f.y, y_min, y_max))

        elapsed = now - self.phase_started_at

        if self.phase == "CHARGING":
            speed = 1.65 if self.fast_mode else 1.05
            self.power_pos += self.power_dir * speed * dt
            if self.power_pos >= 1.0:
                self.power_pos = 1.0
                self.power_dir = -1.0
            elif self.power_pos <= 0.0:
                self.power_pos = 0.0
                self.power_dir = 1.0
        elif self.phase == "WAITING":
            if elapsed >= self.bite_delay:
                self.phase = "BITING"
                self.phase_started_at = now
        elif self.phase == "BITING":
            bite_window = 1.8 if self.fast_mode else 2.6
            if elapsed >= bite_window:
                self.phase = "IDLE"
                self.phase_started_at = now
        elif self.phase == "REELING":
            cycle = 0.85 if self.fast_mode else 1.55
            self.thrashing = math.sin(elapsed * math.pi * 2.0 / cycle) > 0.15
            speed_mul = 2.0 if self.fast_mode else 1.0
            gold_mul = 1.28 if self.hooked_gold else 1.0

            if self.holding_left:
                gain = (0.34 if not self.thrashing else 0.16) * speed_mul
                self.reel_progress = min(1.0, self.reel_progress + gain * dt)
                t_rate = (0.36 if not self.thrashing else 1.18 * gold_mul) * speed_mul
                self.tension += t_rate * dt
            else:
                self.reel_progress = max(0.0, self.reel_progress - 0.04 * speed_mul * dt)
                self.tension = max(0.0, self.tension - 0.88 * speed_mul * dt)

            if self.tension >= 1.0:
                self.sim_line_breaks += 1
                self.holding_left = False
                self.phase = "IDLE"
                self.phase_started_at = now
                self._spawn_fishes()
            elif self.reel_progress >= 1.0:
                self.sim_catches += 1
                if self.hooked_gold:
                    self.sim_gold_catches += 1
                self.holding_left = False
                self.phase = "SETTLEMENT"
                self.phase_started_at = now

    def _draw_minimap(self, canvas: np.ndarray) -> None:
        """在右上角 minimap_roi=[0.81, 0.03, 0.165, 0.29] 内渲染真实北朝上小地图与白身金尖方向箭头。"""
        h, w = canvas.shape[:2]
        rx = int(round(0.81 * w))
        ry = int(round(0.03 * h))
        rw = int(round(0.165 * w))
        rh = int(round(0.29 * h))
        side = min(rw, rh)
        ox = rx + (rw - side) // 2
        oy = ry + (rh - side) // 2

        span = 220
        half = span // 2
        px, py = int(round(self.player_x)), int(round(self.player_y))

        # 从全岛世界大地图截取 [px-half : px+half, py-half : py+half]（越界用深海色填充）
        patch = np.full((span, span, 3), (46, 36, 12), dtype=np.uint8)
        sx1, sy1 = max(0, px - half), max(0, py - half)
        sx2, sy2 = min(self.map_w, px + half), min(self.map_h, py + half)
        dx1, dy1 = sx1 - (px - half), sy1 - (py - half)
        dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
        if sx2 > sx1 and sy2 > sy1:
            patch[dy1:dy2, dx1:dx2] = self.world_map[sy1:sy2, sx1:sx2]

        # 顺便在小地图里画出碰撞障碍物提示（若有）
        for ob_x, ob_y, ob_r in self.obstacles:
            lx = int(round(ob_x - (px - half)))
            ly = int(round(ob_y - (py - half)))
            if -ob_r <= lx <= span + ob_r and -ob_r <= ly <= span + ob_r:
                cv2.circle(patch, (lx, ly), int(ob_r), (65, 70, 90), -1)

        mini = cv2.resize(patch, (side, side), interpolation=cv2.INTER_AREA)

        # 绘制中心带深色描边的修长白色玩家朝向箭头（与实机游戏小地图指针一致，免疫任意亮色沙滩背景）
        c = side // 2
        rad = math.radians(self.player_yaw)
        tip = (int(round(c + math.cos(rad) * 20)), int(round(c + math.sin(rad) * 20)))
        left_wing = (int(round(c + math.cos(rad + 2.48) * 11)), int(round(c + math.sin(rad + 2.48) * 11)))
        right_wing = (int(round(c + math.cos(rad - 2.48) * 11)), int(round(c + math.sin(rad - 2.48) * 11)))
        poly = np.array([tip, left_wing, (c, c), right_wing], dtype=np.int32)
        cv2.polylines(mini, [poly], True, (22, 28, 38), 3, cv2.LINE_AA)
        cv2.fillPoly(mini, [poly], (252, 253, 255))
        # 金色高亮尖端置于尖端正前位置
        tip_dot = (int(round(c + math.cos(rad) * 18)), int(round(c + math.sin(rad) * 18)))
        cv2.circle(mini, tip_dot, 3, (20, 215, 255), -1, cv2.LINE_AA)

        # 圆形遮罩贴到主画面右上角
        circle_mask = np.zeros((side, side), dtype=np.uint8)
        cv2.circle(circle_mask, (c, c), c - 2, 255, -1)
        roi = canvas[oy : oy + side, ox : ox + side]
        roi[circle_mask > 0] = mini[circle_mask > 0]
        cv2.circle(canvas, (ox + c, oy + c), c - 2, (210, 232, 248), 3, cv2.LINE_AA)

    def render_frame(self) -> np.ndarray:
        """渲染当前时刻的 1280x720 (BGR) 仿真游戏画面（含光滑深青海面 + 岸边草坡 + 鱼影 + 小地图）。"""
        with self._lock:
            now = time.perf_counter()
            self._step_physics(now)

            w, h = self.width, self.height
            # 1. 还原实机高饱和光滑青蓝海面（H≈99, S≈250, V≈128）
            img = np.full((h, w, 3), (126, 102, 2), dtype=np.uint8)

            # 岸边绿色草坡（画面下半部分，模拟实机草地与岸线分界）
            coast_y = int(h * 0.56)
            pts_land = np.array(
                [
                    [0, coast_y + 45],
                    [int(w * 0.35), coast_y + 10],
                    [int(w * 0.72), coast_y - 18],
                    [w, coast_y - 8],
                    [w, h],
                    [0, h],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [pts_land], (122, 148, 72))
            # 添加草地颗粒纹理（体现与光滑海面的纹理方差差异）
            rng_tex = np.random.default_rng(7)
            noise = rng_tex.integers(-14, 15, size=(h - coast_y + 20, w, 1), dtype=np.int16)
            land_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(land_mask, [pts_land], 255)
            sub = img[coast_y - 20 :, :].astype(np.int16) + noise
            sub = np.clip(sub, 0, 255).astype(np.uint8)
            m_sub = land_mask[coast_y - 20 :, :] > 0
            img[coast_y - 20 :][m_sub] = sub[m_sub]

            # 2. 绘制实机风格黑色鱼影 + 金边稀有鱼影（在光滑深青海面内部）
            if self.phase in {"IDLE", "CHARGING", "WAITING"}:
                for f in self._fishes:
                    cx, cy = int(f.x), int(f.y)
                    angle = math.degrees(math.atan2(f.vy, f.vx))
                    if f.is_gold:
                        pulse = int(4 + 3 * math.sin(now * 5.0))
                        cv2.ellipse(
                            img,
                            (cx, cy),
                            (f.rx + 10 + pulse, f.ry + 8 + pulse),
                            angle,
                            0,
                            360,
                            (25, 215, 255),
                            6,
                            cv2.LINE_AA,
                        )
                    # 实机鱼影色（深青黑 V≈88，对比周围海面 V≈126）
                    cv2.ellipse(img, (cx, cy), (f.rx, f.ry), angle, 0, 360, (82, 60, 2), -1, cv2.LINE_AA)
                    tail_dir = -1 if f.vx >= 0 else 1
                    pts = np.array(
                        [
                            [cx + tail_dir * f.rx, cy],
                            [cx + tail_dir * (f.rx + 14), cy - 9],
                            [cx + tail_dir * (f.rx + 14), cy + 9],
                        ],
                        dtype=np.int32,
                    )
                    cv2.fillPoly(img, [pts], (82, 60, 2))

            # 3. 蓄力抛竿力度条
            if self.phase == "CHARGING":
                bx1, by1 = int(w * 0.40), int(h * 0.74)
                bx2, by2 = int(w * 0.60), int(h * 0.78)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (48, 52, 60), -1)
                gx1 = int(bx1 + (bx2 - bx1) * 0.60)
                gx2 = int(bx1 + (bx2 - bx1) * 0.84)
                cv2.rectangle(img, (gx1, by1 + 2), (gx2, by2 - 2), (65, 215, 75), -1)
                px = int(bx1 + (bx2 - bx1) * self.power_pos)
                cv2.rectangle(img, (px - 3, by1 - 4), (px + 3, by2 + 4), (250, 252, 255), -1)

            # 4. 浮漂、水花与咬钩金色叹号
            if self.phase in {"WAITING", "BITING"}:
                bob_x = int(self.bobber_x)
                sway = int(math.sin(now * 6.0) * 2)
                bob_y = int(self.bobber_y) + (18 if self.phase == "BITING" else sway)
                cv2.line(img, (w // 2, int(h * 0.76)), (bob_x, bob_y), (220, 230, 235), 1, cv2.LINE_AA)
                cv2.circle(img, (bob_x, bob_y - 4), 8, (45, 50, 238), -1, cv2.LINE_AA)
                cv2.circle(img, (bob_x, bob_y + 4), 7, (240, 245, 250), -1, cv2.LINE_AA)

                if self.phase == "BITING":
                    rad = int(26 + (now * 80) % 24)
                    cv2.circle(img, (bob_x, bob_y), rad, (250, 252, 255), 5, cv2.LINE_AA)
                    cv2.circle(img, (bob_x, bob_y), max(8, rad - 12), (242, 248, 255), 4, cv2.LINE_AA)
                    for k in range(10):
                        ang = k * (math.pi / 5.0) + now * 4.0
                        sx = int(bob_x + math.cos(ang) * (rad + 8))
                        sy = int(bob_y + math.sin(ang) * (rad * 0.65))
                        cv2.circle(img, (sx, sy), 6, (255, 255, 255), -1, cv2.LINE_AA)
                    ex, ey = int(w * 0.50), int(h * 0.30)
                    cv2.circle(img, (ex, ey), 26, (20, 205, 255), -1, cv2.LINE_AA)
                    cv2.rectangle(img, (ex - 5, ey - 16), (ex + 5, ey + 4), (255, 255, 255), -1)
                    cv2.circle(img, (ex, ey + 13), 5, (255, 255, 255), -1)

            # 5. 红线拉扯张力条
            if self.phase == "REELING":
                px1, py1 = int(w * 0.35), int(h * 0.60)
                px2, py2 = int(w * 0.65), int(h * 0.63)
                cv2.rectangle(img, (px1, py1), (px2, py2), (42, 48, 56), -1)
                fill_p = int(px1 + (px2 - px1) * self.reel_progress)
                cv2.rectangle(img, (px1 + 2, py1 + 2), (fill_p, py2 - 2), (235, 210, 65), -1)

                tx1, ty1 = int(w * 0.34), int(h * 0.67)
                tx2, ty2 = int(w * 0.66), int(h * 0.72)
                cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (38, 42, 48), -1)
                fill_t = int(tx1 + (tx2 - tx1) * min(1.0, self.tension))
                line_color = (225, 235, 240) if self.tension < 0.28 else (30, 35, 245)
                cv2.rectangle(img, (tx1 + 2, ty1 + 2), (max(tx1 + 4, fill_t), ty2 - 2), line_color, -1)

                line_thick = 2 if self.tension < 0.35 else int(4 + self.tension * 10)
                cv2.line(img, (int(w * 0.50), int(h * 0.82)), (int(self.bobber_x), int(self.bobber_y)), line_color, line_thick, cv2.LINE_AA)

            # 6. 渔获结算弹出卡片
            if self.phase == "SETTLEMENT":
                cx1, cy1 = int(w * 0.32), int(h * 0.22)
                cx2, cy2 = int(w * 0.68), int(h * 0.68)
                cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (222, 238, 250), -1)
                cv2.rectangle(img, (cx1, cy1), (cx2, cy2), (40, 195, 245), 6)
                cv2.circle(img, (w // 2, cy1 + 54), 34, (30, 200, 252), -1, cv2.LINE_AA)
                label = "GOLD CATCH!" if self.hooked_gold else "CAUGHT FISH!"
                cv2.putText(img, label, (cx1 + 85, cy1 + 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (55, 70, 95), 3, cv2.LINE_AA)
                cv2.putText(img, "Press SPACE to continue", (cx1 + 80, cy2 - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (75, 95, 120), 2, cv2.LINE_AA)

            # 7. 右上角实时渲染全岛小地图（用于视觉定位与自动寻路闭环）
            if self.show_minimap:
                self._draw_minimap(img)

            return img
