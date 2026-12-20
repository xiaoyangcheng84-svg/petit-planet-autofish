"""配置模型与 MAA 风格 Resource Overlay 深度合并加载器。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
import yaml

from petit_fish.core.types import FishTargetFilter, FishingMode, NormalizedROI


class HSVRange(BaseModel):
    """OpenCV HSV 阈值区间（H: 0~179, S: 0~255, V: 0~255）。"""

    lower: list[int] = Field(..., min_length=3, max_length=3)
    upper: list[int] = Field(..., min_length=3, max_length=3)


class WindowConfig(BaseModel):
    """目标游戏窗口匹配配置。"""

    title_keywords: list[str] = Field(default_factory=lambda: ["星布谷地", "Petit Planet"])
    process_names: list[str] = Field(default_factory=lambda: ["PetitPlanet.exe"])
    class_names: list[str] = Field(default_factory=lambda: ["UnityWndClass"])
    exclude_processes: list[str] = Field(
        default_factory=lambda: [
            "antigravity.exe",
            "code.exe",
            "cursor.exe",
            "chrome.exe",
            "msedge.exe",
            "firefox.exe",
            "explorer.exe",
            "python.exe",
            "pythonw.exe",
            "cmd.exe",
            "powershell.exe",
            "pwsh.exe",
            "windowsterminal.exe",
            "notepad.exe",
        ]
    )
    require_foreground: bool = True
    auto_activate: bool = True


class CaptureConfig(BaseModel):
    """截屏采集层配置（参考 BGI 多后端适配）。"""

    backend: str = Field(default="auto", description="auto | print_window | bitblt | dxgi | mss | simulator")
    target_fps: int = Field(default=30, ge=5, le=120)
    reference_width: int = 1920
    reference_height: int = 1080


class InputConfig(BaseModel):
    """输入模拟层配置。"""

    backend: str = Field(default="send_input", description="send_input | post_message | mock")
    cast_button: str = Field(default="left", description="left | right | key:<name>")
    reel_button: str = Field(default="left", description="left | right | key:<name>")
    confirm_key: str = Field(default="space", description="跳过图鉴/结算弹窗按键或 left")
    food_hotkey: str = Field(default="z", description="补充体力快捷键")
    auto_equip_rod: bool = Field(default=True, description="未手持鱼竿时自动按 Tab 轮盘切换至鱼竿")
    tool_wheel_key: str = Field(default="tab", description="打开工具轮盘按键")
    rod_wheel_dx: int = Field(default=0, description="工具轮盘鱼竿方向水平偏移（默认正上方）")
    rod_wheel_dy: int = Field(default=-180, description="工具轮盘鱼竿方向垂直偏移（默认正上方）")
    humanize: bool = True
    jitter_ms: tuple[int, int] = (12, 38)
    aim_cursor_steps: int = Field(default=6, ge=1, le=30)


class HotkeyConfig(BaseModel):
    """全局热键配置。"""

    toggle_run: str = "F9"
    emergency_stop: str = "F10"
    capture_snapshot: str = "F8"
    toggle_overlay: str = "F7"


class FishShadowConfig(BaseModel):
    """鱼影检测配置（支持实机防反光光滑海面分割 + 严格实心黑鱼影/金边光效 + 连续帧确认 + 可选 YOLO ONNX）。"""

    roi: list[float] = Field(default_factory=lambda: [0.04, 0.14, 0.92, 0.54])
    filter_mode: FishTargetFilter = FishTargetFilter.GOLD_FIRST
    use_water_mask: bool = True
    water_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[88, 130, 78], upper=[114, 255, 220]))
    water_max_texture_std: float = 5.6
    exclude_player_box: list[float] = Field(default_factory=lambda: [0.43, 0.44, 0.14, 0.30])
    min_area_ratio: float = 0.00022
    max_area_ratio: float = 0.038
    dark_v_max: int = 165
    dark_contrast_delta: int = 12
    core_dark_delta: int = 16
    confirm_frames: int = Field(default=2, ge=1, le=5)
    gold_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[16, 110, 150], upper=[36, 255, 255]))
    gold_ring_ratio_threshold: float = 0.035
    onnx_model_path: str = ""
    onnx_conf_threshold: float = 0.35
    onnx_gold_class_ids: list[int] = Field(default_factory=lambda: [1])


class CastConfig(BaseModel):
    """瞄准与抛竿配置。"""

    use_power_bar: bool = True
    power_bar_roi: list[float] = Field(default_factory=lambda: [0.38, 0.72, 0.24, 0.08])
    green_zone_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[46, 145, 155], upper=[78, 255, 255]))
    pointer_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[0, 0, 215], upper=[179, 55, 255]))
    fixed_hold_ms: int = Field(default=680, ge=100, le=3000)
    min_hold_ms: int = 240
    max_hold_ms: int = 3000
    drag_gain: float = Field(default=0.58, gt=0, le=3)
    drag_max_step: int = Field(default=160, ge=5, le=180)
    aim_max_step: int = Field(default=260, ge=14, le=400)
    aim_before_cast: bool = True
    cast_settle_ms: int = 550


class BiteConfig(BaseModel):
    """多特征融合咬钩检测配置（内置实机黄色鱼钩气泡模板 + 水花/下沉融合）。"""

    roi: list[float] = Field(default_factory=lambda: [0.22, 0.20, 0.56, 0.52])
    local_window_ratio: float = 0.14
    splash_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[0, 0, 210], upper=[179, 55, 255]))
    indicator_roi: list[float] = Field(default_factory=lambda: [0.045, 0.14, 0.91, 0.65])
    indicator_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[14, 140, 180], upper=[34, 255, 255]))
    indicator_template: str = "assets/templates/real_bite_hook.png"
    motion_threshold: float = 16.0
    splash_ratio_threshold: float = 0.035
    bobber_drop_px: float = 10.0
    fused_threshold: float = 0.62
    confirm_frames: int = Field(default=2, ge=1, le=6)
    max_wait_sec: float = 10.5
    recast_on_timeout: bool = True
    hook_hold_ms: int = 160


class TensionConfig(BaseModel):
    """红线张力识别与泄力控制参数（参考 BGI 高频滞回/脉宽控制 + 实机绿色收线按钮状态检测）。"""

    roi: list[float] = Field(default_factory=lambda: [0.34, 0.38, 0.32, 0.44])
    reel_active_roi: list[float] = Field(default_factory=lambda: [0.91, 0.86, 0.085, 0.13])
    reel_active_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[32, 95, 110], upper=[62, 255, 255]))
    red_hsv_low: HSVRange = Field(default_factory=lambda: HSVRange(lower=[0, 125, 120], upper=[10, 255, 255]))
    red_hsv_high: HSVRange = Field(default_factory=lambda: HSVRange(lower=[168, 125, 120], upper=[179, 255, 255]))
    full_scale_ratio: float = 0.025
    ema_alpha: float = Field(default=0.45, gt=0.05, le=1.0)
    prediction_horizon_sec: float = 0.14
    warn_enter: float = 0.34
    warn_exit: float = 0.24
    danger_enter: float = 0.62
    danger_exit: float = 0.36
    pulse_on_min_ms: int = 95
    pulse_on_max_ms: int = 190
    pulse_off_min_ms: int = 38
    pulse_off_max_ms: int = 85
    max_continuous_hold_ms: int = 6000
    forced_relief_ms: int = 110
    red_tap_ms: int = Field(default=45, ge=20, le=120)
    red_gap_ms: int = Field(default=75, ge=60, le=500)
    poll_interval_ms: int = 20
    max_reel_sec: float = 45.0
    finish_quiet_sec: float = 3.2


class SettleConfig(BaseModel):
    """渔获结算、新图鉴跳过、体力检测配置。"""

    popup_roi: list[float] = Field(default_factory=lambda: [0.25, 0.12, 0.50, 0.78])
    popup_keywords: list[str] = Field(
        default_factory=lambda: ["获得", "图鉴", "新发现", "确认", "收下", "点击继续", "Caught", "New"]
    )
    popup_template: str = ""
    enable_ocr: bool = False
    post_catch_clicks: int = 2
    post_catch_delay_ms: int = 650
    stamina_roi: list[float] = Field(default_factory=lambda: [0.03, 0.04, 0.18, 0.07])
    stamina_low_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[0, 140, 140], upper=[12, 255, 255]))
    auto_eat_food: bool = True
    auto_claim_daily: bool = True


class PatrolConfig(BaseModel):
    """海岸线/运河简易步进巡逻参数。"""

    enabled: bool = False
    direction: Literal["clockwise", "ccw"] = "clockwise"
    move_keys_cycle: list[str] = Field(default_factory=lambda: ["d", "d", "a", "a"])
    step_duration_ms: int = 850
    turn_camera_dx: int = 140
    scans_before_move: int = 3


class NavigationConfig(BaseModel):
    """BGI 风格自动寻路与小地图视觉定位配置。"""

    route_path: str = "assets/routes/coastal_dock_loop.json"
    map_image_path: str = "assets/maps/sim_coast_map.png"
    localizer_backend: str = Field(default="auto", description="auto | map_match | odometry | beacon")
    minimap_roi: list[float] = Field(default_factory=lambda: [0.81, 0.03, 0.165, 0.29])
    minimap_world_span: float = Field(default=220.0, description="小地图单边对应的世界地图像素跨度")
    player_arrow_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[0, 0, 225], upper=[179, 55, 255]))
    arrow_tip_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[15, 140, 190], upper=[38, 255, 255]))
    beacon_roi: list[float] = Field(default_factory=lambda: [0.08, 0.08, 0.84, 0.56])
    beacon_hsv: HSVRange = Field(default_factory=lambda: HSVRange(lower=[92, 130, 175], upper=[122, 255, 255]))
    yaw_px_per_deg: float = Field(default=3.0, gt=0.2, le=40.0, description="镜头旋转每度对应的鼠标水平增量像素")
    yaw_deadband_deg: float = Field(default=7.5, ge=1.0, le=30.0)
    turn_only_deg: float = Field(default=58.0, ge=20.0, le=150.0)
    max_turn_dx_per_step: int = Field(default=90, ge=10, le=400)
    arrive_radius: float = Field(default=22.0, ge=4.0, le=120.0)
    slow_radius: float = Field(default=56.0, ge=10.0, le=200.0)
    move_forward_key: str = "w"
    move_back_key: str = "s"
    move_left_key: str = "a"
    move_right_key: str = "d"
    sprint_key: str = "shift"
    jump_key: str = "space"
    interact_key: str = "f"
    use_sprint: bool = True
    control_interval_ms: int = Field(default=45, ge=15, le=250)
    waypoint_timeout_sec: float = Field(default=35.0, ge=5.0, le=300.0)
    stuck_window_sec: float = Field(default=1.6, ge=0.4, le=10.0)
    stuck_min_dist: float = Field(default=7.0, ge=1.0, le=80.0)
    max_unstuck_attempts: int = Field(default=4, ge=1, le=12)
    default_spot_catches: int = Field(default=2, ge=1, le=50)
    loop_route: bool = True


class DebugConfig(BaseModel):
    """日志与排障归档配置（参考 MAA maa.log + on_error 留档）。"""

    log_dir: str = "logs"
    save_error_frames: bool = True
    save_hit_frames: bool = False
    draw_overlay: bool = True
    show_stats_overlay: bool = Field(default=True, description="在屏幕上显示置顶透明统计浮窗（钓获/抛竿/效率）")
    log_level: str = "INFO"
    auto_cleanup: bool = True
    max_error_files: int = Field(default=60, ge=0, description="on_error 最多保留的截图数，0 表示不限")
    max_snapshot_files: int = Field(default=60, ge=0, description="snapshots 最多保留的截图数，0 表示不限")
    max_log_days: int = Field(default=0, ge=0, description="日志文件最长保留天数，0 表示不清理日志（仅自动清理照片）")
    max_archive_mb: int = Field(default=300, ge=0, description="logs 目录总容量上限(MB)，0 表示不限")


class AppConfig(BaseModel):
    """应用总配置。"""

    profile: str = "default_1080p"
    mode: FishingMode = FishingMode.PATROL
    pipeline_path: str = "assets/pipelines/fishing_patrol.json"
    max_catches: int = Field(default=0, ge=0, description="0 表示不限制")
    max_duration_min: int = Field(default=0, ge=0, description="0 表示不限制")
    window: WindowConfig = Field(default_factory=WindowConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    input: InputConfig = Field(default_factory=InputConfig)
    hotkeys: HotkeyConfig = Field(default_factory=HotkeyConfig)
    fish_shadow: FishShadowConfig = Field(default_factory=FishShadowConfig)
    cast: CastConfig = Field(default_factory=CastConfig)
    bite: BiteConfig = Field(default_factory=BiteConfig)
    tension: TensionConfig = Field(default_factory=TensionConfig)
    settle: SettleConfig = Field(default_factory=SettleConfig)
    patrol: PatrolConfig = Field(default_factory=PatrolConfig)
    navigation: NavigationConfig = Field(default_factory=NavigationConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    @field_validator("pipeline_path")
    @classmethod
    def _clean_path(cls, value: str) -> str:
        return value.strip()

    def roi_of(self, values: list[float]) -> NormalizedROI:
        if len(values) != 4:
            raise ValueError(f"ROI 需要 4 个浮点值 [x, y, w, h]，实际为: {values}")
        return NormalizedROI(values[0], values[1], values[2], values[3])


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归深度合并字典（MAA Resource Overlay 机制）。"""
    result = deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = deepcopy(val)
    return result


def is_frozen() -> bool:
    """判断当前是否运行在 PyInstaller 打包后的独立可执行文件中。"""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """获取只读打包资源目录（冻结态为 _MEIPASS，开发态为项目根目录）。"""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parents[3]


def get_project_root() -> Path:
    """获取运行时软件根目录（冻结态为 .exe 同级目录，开发态为项目根目录）。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def resolve_project_path(path_str: str | Path, root: Path | None = None) -> Path:
    """将相对路径解析为绝对路径：优先读写软件根目录，缺失时回退打包内置目录。"""
    p = Path(path_str)
    if p.is_absolute():
        return p
    primary = (root or get_project_root()) / p
    if primary.exists() or root is not None:
        return primary
    fallback = get_bundle_root() / p
    return fallback if fallback.exists() else primary


def load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def list_profiles(root: Path | None = None) -> list[str]:
    profiles_dir = resolve_project_path("config/profiles", root)
    if not profiles_dir.exists():
        return []
    return sorted(p.stem for p in profiles_dir.glob("*.yaml"))


def load_config(
    settings_path: str | Path = "config/settings.yaml",
    profile_override: str | None = None,
    extra_overrides: dict[str, Any] | None = None,
    root: Path | None = None,
) -> AppConfig:
    """加载基础 settings.yaml，按顺序叠加 profile 预设和运行时覆写参数。"""
    base_root = root or get_project_root()
    raw = load_yaml_file(resolve_project_path(settings_path, base_root))
    profile_name = profile_override or raw.get("profile", "default_1080p")

    profile_path = resolve_project_path(f"config/profiles/{profile_name}.yaml", base_root)
    if profile_path.exists():
        profile_data = load_yaml_file(profile_path)
        raw = deep_merge(raw, profile_data)

    raw["profile"] = profile_name
    if extra_overrides:
        raw = deep_merge(raw, extra_overrides)

    return AppConfig.model_validate(raw)


def save_profile_overlay(
    profile_name: str,
    overlay_data: dict[str, Any],
    root: Path | None = None,
) -> Path:
    """保存或更新一个场景 Profile 覆盖文件。"""
    base_root = root or get_project_root()
    profile_path = resolve_project_path(f"config/profiles/{profile_name}.yaml", base_root)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_yaml_file(profile_path)
    merged = deep_merge(existing, overlay_data)
    with profile_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(merged, fh, allow_unicode=True, sort_keys=False)
    return profile_path
