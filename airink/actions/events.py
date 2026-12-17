from __future__ import annotations
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Tuple


class EventType(Enum):
    MOVE = auto()
    LEFT_DOWN = auto()
    LEFT_UP = auto()
    RIGHT_CLICK = auto()
    WHEEL = auto()
    HWHEEL = auto()
    PEN_DOWN = auto()
    PEN_MOVE = auto()
    PEN_UP = auto()
    PAUSE = auto()
    RESUME = auto()
    EMERGENCY_STOP = auto()


@dataclass
class PointerEvent:
    type: EventType
    timestamp: float = field(default_factory=time.time)
    x: float = 0.0
    y: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    pressure: float = 1.0
    wheel_delta: int = 0
    source_mode: str = "mouse"
    meta: Optional[dict] = None

    @classmethod
    def move(cls, x: float, y: float) -> "PointerEvent":
        return cls(type=EventType.MOVE, x=x, y=y)

    @classmethod
    def left_down(cls, x: float, y: float) -> "PointerEvent":
        return cls(type=EventType.LEFT_DOWN, x=x, y=y)

    @classmethod
    def left_up(cls, x: float, y: float) -> "PointerEvent":
        return cls(type=EventType.LEFT_UP, x=x, y=y)

    @classmethod
    def right_click(cls, x: float, y: float) -> "PointerEvent":
        return cls(type=EventType.RIGHT_CLICK, x=x, y=y)

    @classmethod
    def wheel(cls, delta: int, x: float = 0.0, y: float = 0.0) -> "PointerEvent":
        return cls(type=EventType.WHEEL, x=x, y=y, wheel_delta=delta)

    @classmethod
    def pen_down(cls, x: float, y: float, pressure: float = 1.0) -> "PointerEvent":
        return cls(type=EventType.PEN_DOWN, x=x, y=y, pressure=pressure)

    @classmethod
    def pen_move(cls, x: float, y: float, pressure: float = 1.0) -> "PointerEvent":
        return cls(type=EventType.PEN_MOVE, x=x, y=y, pressure=pressure)

    @classmethod
    def pen_up(cls, x: float, y: float) -> "PointerEvent":
        return cls(type=EventType.PEN_UP, x=x, y=y)

    @classmethod
    def pause(cls) -> "PointerEvent":
        return cls(type=EventType.PAUSE)

    @classmethod
    def resume(cls) -> "PointerEvent":
        return cls(type=EventType.RESUME)

    @classmethod
    def emergency_stop(cls) -> "PointerEvent":
        return cls(type=EventType.EMERGENCY_STOP)