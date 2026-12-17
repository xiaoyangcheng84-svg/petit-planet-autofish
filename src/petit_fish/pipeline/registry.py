"""MAA CustomRecognition / CustomAction 注册中心。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from petit_fish.core.types import Frame, RecognitionResult


class CustomRecognition(ABC):
    """自定义识别器接口（类似 MaaFramework CustomRecognition）。"""

    @abstractmethod
    def analyze(self, context: Any, frame: Frame, param: dict[str, Any]) -> RecognitionResult:
        pass


class CustomAction(ABC):
    """自定义动作器接口（类似 MaaFramework CustomAction）。"""

    @abstractmethod
    def run(self, context: Any, reco: RecognitionResult, param: dict[str, Any]) -> bool:
        """执行动作，返回 True 表示正常完成，False 表示触发失败流转。"""


class ComponentRegistry:
    """管理全部已注册的自定义识别器与自定义动作器。"""

    def __init__(self) -> None:
        self._recognitions: dict[str, CustomRecognition] = {}
        self._actions: dict[str, CustomAction] = {}

    def register_recognition(self, name: str, impl: CustomRecognition) -> None:
        self._recognitions[name] = impl

    def register_action(self, name: str, impl: CustomAction) -> None:
        self._actions[name] = impl

    def get_recognition(self, name: str) -> CustomRecognition:
        if name not in self._recognitions:
            raise KeyError(f"未注册的自定义识别器: {name}")
        return self._recognitions[name]

    def get_action(self, name: str) -> CustomAction:
        if name not in self._actions:
            raise KeyError(f"未注册的自定义动作: {name}")
        return self._actions[name]
