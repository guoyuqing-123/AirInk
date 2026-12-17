from __future__ import annotations
from typing import Optional, List

import numpy as np

from ..actions.events import PointerEvent
from ..actions.win_input import WinInputExecutor
from ..mapping.cursor_mapper import CursorMapper
from .base import BaseMode
from ..vision.gesture_fsm import FSMResult


class DrawMode(BaseMode):
    def __init__(self, cfg: dict, mapper: CursorMapper, executor: WinInputExecutor):
        super().__init__(cfg, mapper, executor)
        self.fsm.set_mode("draw")
        self._local_canvas = None

    def set_local_canvas(self, canvas):
        self._local_canvas = canvas

    def tick(self, landmarks: Optional[List[np.ndarray]], now: float, cam_size: tuple) -> FSMResult:
        result, events = self.process(landmarks[0] if landmarks else None, now, cam_size)

        if self._local_canvas and not self._paused:
            self._dispatch_to_canvas(events)
        else:
            self.dispatch(events)
        return result

    def _dispatch_to_canvas(self, events: List[PointerEvent]):
        for e in events:
            if e.type.name.startswith("PAUSE") or e.type.name == "EMERGENCY_STOP":
                self.executor.submit(e)
                continue
            if self._local_canvas:
                self._local_canvas.handle_ink_event(e)