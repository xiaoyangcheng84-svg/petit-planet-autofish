"""轻量线程安全事件总线，用于核心引擎向 GUI/Overlay/日志推送实时状态。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable


@dataclass
class Event:
    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


EventHandler = Callable[[Event], None]


class EventBus:
    """发布-订阅事件总线。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            if handler not in self._subscribers[topic]:
                self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            handlers = self._subscribers.get(topic)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def publish(self, topic: str, **payload: Any) -> None:
        event = Event(topic=topic, payload=payload)
        with self._lock:
            handlers = list(self._subscribers.get(topic, ())) + list(self._subscribers.get("*", ()))
        for handler in handlers:
            try:
                handler(event)
            except Exception:
                # 事件消费者异常不应中断钓鱼主循环
                pass
