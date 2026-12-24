"""MAA Pipeline JSON 协议数据模型校验。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from petit_fish.core.config import HSVRange


class PipelineNode(BaseModel):
    """单个 Pipeline 节点定义（对齐 MaaFramework Pipeline Protocol 概念）。"""

    description: str = ""
    recognition: Literal["DirectHit", "TemplateMatch", "ColorMatch", "OCR", "Custom"] = "DirectHit"
    custom_recognition: str = ""
    custom_recognition_param: dict[str, Any] = Field(default_factory=dict)

    # 内置识别参数
    roi: list[float] | None = None
    template: str = ""
    threshold: float = 0.75
    hsv_ranges: list[HSVRange] = Field(default_factory=list)
    min_ratio: float = 0.01
    expected: list[str] = Field(default_factory=list)

    # 动作定义
    action: Literal["DoNothing", "Click", "KeyPress", "Custom"] = "DoNothing"
    custom_action: str = ""
    custom_action_param: dict[str, Any] = Field(default_factory=dict)
    target_key: str = "space"
    click_button: str = "left"

    # 流转与调度参数
    next: list[str] = Field(default_factory=list)
    on_error: list[str] = Field(default_factory=list)
    timeout_ms: int = Field(default=5000, ge=0)
    rate_limit_ms: int = Field(default=60, ge=5)
    pre_delay_ms: int = Field(default=0, ge=0)
    post_delay_ms: int = Field(default=0, ge=0)
    max_hit: int = Field(default=0, ge=0, description="0 表示不限制命中次数")


class PipelineSpec(BaseModel):
    """完整 Pipeline 任务图。"""

    schema_version: str = Field(default="1.0", alias="$schema_version")
    name: str
    description: str = ""
    entry: str
    nodes: dict[str, PipelineNode]

    model_config = {"populate_by_name": True}

    @classmethod
    def from_file(cls, path: Path) -> PipelineSpec:
        data = json.loads(path.read_text(encoding="utf-8"))
        spec = cls.model_validate(data)
        if spec.entry not in spec.nodes:
            raise ValueError(f"Pipeline 入口节点不存在: {spec.entry}")
        for node_name, node in spec.nodes.items():
            for nxt in node.next + node.on_error:
                if nxt not in spec.nodes:
                    raise ValueError(f"节点 {node_name} 引用了不存在的下游节点: {nxt}")
        return spec
