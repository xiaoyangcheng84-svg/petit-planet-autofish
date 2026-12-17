"""BGI 兼容路线 JSON 协议（支持 path / fish_spot / beacon / wait / teleport 路点及钓点参数）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from petit_fish.core.config import resolve_project_path


class RouteInfo(BaseModel):
    """路线元信息。"""

    author: str = "PetitAutoFish"
    description: str = ""
    map_name: str = "sim_coast_map"
    map_image: str = "assets/maps/sim_coast_map.png"
    loop: bool = True
    version: str = "1.0"


class Waypoint(BaseModel):
    """单个路径点定义（兼容 BetterGI Pathing 风格）。"""

    id: int = 1
    x: float
    y: float
    name: str = ""
    type: Literal["path", "fish_spot", "beacon", "wait", "teleport"] = "path"
    move_mode: Literal["walk", "run", "dash"] = "run"
    action: str = ""
    action_params: dict[str, Any] = Field(default_factory=dict)
    arrive_radius: float | None = None
    face_yaw: float | None = Field(default=None, description="到达该点后自动对齐的目标朝向角(度，东=0，南=90，北=-90)")
    max_catches: int | None = Field(default=None, description="若为钓点，在此处最多钓几条后前往下个点")


class NavigationRoute(BaseModel):
    """完整寻路路线文件模型。"""

    name: str
    info: RouteInfo = Field(default_factory=RouteInfo)
    positions: list[Waypoint] = Field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> NavigationRoute:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        # 兼容部分 BGI 导出中 actionParams 驼峰字段名
        for pos in data.get("positions", []):
            if "actionParams" in pos and "action_params" not in pos:
                raw_ap = pos.pop("actionParams")
                pos["action_params"] = raw_ap if isinstance(raw_ap, dict) else {"raw": raw_ap}
        route = cls.model_validate(data)
        if not route.positions:
            raise ValueError(f"寻路路线不包含任何路径点: {p}")
        return route

    def to_file(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return p


def list_routes(root: Path | None = None) -> list[str]:
    routes_dir = resolve_project_path("assets/routes", root)
    if not routes_dir.exists():
        return []
    return sorted(f"assets/routes/{p.name}" for p in routes_dir.glob("*.json"))
