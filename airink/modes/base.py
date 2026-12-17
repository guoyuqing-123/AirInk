from __future__ import annotations
import time
import logging
from typing import Optional, List

import numpy as np

from ..actions.events import PointerEvent
from ..actions.win_input import WinInputExecutor
from ..mapping.smoother import build_smoother
from ..mapping.cursor_mapper import CursorMapper
from ..vision.gesture_fsm import GestureFSM, FSMResult
from ..vision.features import index_tip, IDX_INDEX_TIP

logger = logging.getLogger(__name__)


class BaseMode:
    """Shared orchestration for both mouse and draw modes."""

    def __init__(self, cfg: dict, mapper: CursorMapper, executor: WinInputExecutor):
        self.cfg = cfg
        self.mapper = mapper
        self.executor = executor
        self.fsm = GestureFSM(cfg)
        self.smoother = build_smoother(cfg.get("mapping", {}))
        self._paused = True

    def set_paused(self, paused: bool):
        self._paused = paused
        self.fsm.set_paused(paused)
        self.executor.set_paused(paused)
        if paused:
            self.smoother.reset()

    @property
    def is_paused(self) -> bool:
        return self._paused

    def set_mode(self, mode: str):
        self.fsm.set_mode(mode)
        self.smoother.reset()

    def process(self, landmarks: Optional[np.ndarray], now: float, cam_size: tuple) -> tuple[FSMResult, List[PointerEvent]]:
        """One frame → map → smooth → fsm → dispatch events."""
        events: List[PointerEvent] = []
        if landmarks is not None and landmarks.ndim == 2 and landmarks.shape[0] >= 21:
            lm = landmarks
            cam_x, cam_y = lm[IDX_INDEX_TIP, 0], lm[IDX_INDEX_TIP, 1]
            sx, sy = self.mapper.map(cam_x, cam_y)
            sx_s, sy_s = self.smoother.filter(sx, sy)
            result = self.fsm.process(lm, (sx_s, sy_s), now)
            events.extend(result.events)
        else:
            result = self.fsm.process(None, self.fsm._last_pos, now)
            events.extend(result.events)
        return result, events

    def dispatch(self, events: List[PointerEvent]):
        if self._paused:
            return
        for e in events:
            self.executor.submit(e)

    def reset(self):
        self.smoother.reset()
        self.fsm.set_paused(True)
        self._paused = True