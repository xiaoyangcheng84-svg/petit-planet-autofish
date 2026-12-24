"""独立的自动做菜任务，供共用会话调度。"""
from .task import CookConfig, CookTask

__all__ = ["CookConfig", "CookTask"]
