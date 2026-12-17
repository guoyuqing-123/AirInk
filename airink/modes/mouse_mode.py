from __future__ import annotations
from typing import Optional, List

import numpy as np

from ..actions.events import PointerEvent
from ..actions.win_input import WinInputExecutor
from ..mapping.cursor_mapper import CursorMapper
from .base import BaseMode
from ..vision.gesture_fsm import FSMResult


class MouseMode(BaseMode):
    def __init__(self, cfg: dict, mapper: CursorMapper, executor: WinInputExecutor):
        super().__init__(cfg, mapper, executor)
        self.fsm.set_mode("mouse")

    def tick(self, landmarks: Optional[List[np.ndarray]], now: float, cam_size: tuple) -> FSMResult:
        result, events = self.process(landmarks[0] if landmarks else None, now, cam_size)
        self.dispatch(events)
        return result