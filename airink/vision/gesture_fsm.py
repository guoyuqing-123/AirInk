from __future__ import annotations
import time
import logging
from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np

from ..actions.events import PointerEvent, EventType
from .features import (
    classify_gesture, index_tip, pinch_ratio, palm_length,
    IDX_INDEX_TIP, IDX_MIDDLE_TIP,
)

logger = logging.getLogger(__name__)


class MouseState(Enum):
    NO_HAND = auto()
    HOVER = auto()
    PINCH_ARMED = auto()
    CLICK = auto()
    DRAG = auto()
    TWO_FINGER = auto()
    V_ARMED = auto()
    RIGHT_CLICK = auto()
    PAUSED = auto()
    LOST = auto()


class DrawState(Enum):
    NO_HAND = auto()
    HOVER = auto()
    PEN_ARMED = auto()
    PEN_DOWN = auto()
    ANCHOR_WAIT = auto()
    PAUSED = auto()
    LOST = auto()


@dataclass
class FSMResult:
    events: List[PointerEvent]
    current_state: str
    gesture_name: str
    right_click_progress: float = 0.0
    scroll_delta: int = 0
    pen_pressure: float = 0.0
    last_cursor_pos: Tuple[float, float] = (0.0, 0.0)


class GestureFSM:
    """Mouse-mode gesture state machine with anti-mistouch hysteresis & cooldowns."""

    def __init__(self, cfg: dict):
        g = cfg.get("gestures", {})
        self.pinch_enter = g.get("pinch_enter", 0.30)
        self.pinch_exit = g.get("pinch_exit", 0.45)
        self.click_max_ms = g.get("click_max_ms", 220)
        self.click_max_px = g.get("click_max_px", 6)
        self.drag_hold_ms = g.get("drag_hold_ms", 220)
        self.double_click_ms = g.get("double_click_ms", 350)
        self.right_click_hold_ms = g.get("right_click_hold_ms", 350)
        self.scroll_enter_ms = g.get("scroll_enter_ms", 150)
        self.scroll_gain = g.get("scroll_gain", 400)
        self.confirm_frames = g.get("confirm_frames", 2)
        self.cooldown_ms = g.get("cooldown_ms", 150)
        self.lost_hand_ms = g.get("lost_hand_ms", 250)
        self.palm_pause_ms = g.get("palm_pause_ms", 150)

        self.mode = cfg.get("mode", "mouse")

        self._state: MouseState | DrawState = (
            MouseState.NO_HAND if self.mode == "mouse" else DrawState.NO_HAND
        )
        self._prev_confirm: int = 0
        self._enter_time: float = 0.0
        self._pinch_start_pos: Tuple[float, float] = (0.0, 0.0)
        self._last_pos: Tuple[float, float] = (0.0, 0.0)
        self._last_move_time: float = time.time()
        self._last_click_time: float = 0.0
        self._last_click_pos: Tuple[float, float] = (0.0, 0.0)
        self._cool_down_until: float = 0.0
        self._palm_detected_since: Optional[float] = None
        self._lost_hand_since: Optional[float] = None
        self._v_hold_since: Optional[float] = None
        self._two_finger_since: Optional[float] = None
        self._prev_gesture_conf: dict = {}
        self._anchor_since: Optional[float] = None
        self._anchor_pos: Optional[Tuple[float, float]] = None
        self._anchor_wait_ms = cfg.get("anchor_wait_ms", 80)

    @property
    def state_name(self) -> str:
        return self._state.name

    def set_paused(self, paused: bool):
        if self.mode == "mouse":
            if paused:
                self._state = MouseState.PAUSED
            elif self._state == MouseState.PAUSED:
                self._state = MouseState.NO_HAND
        else:
            if paused:
                self._state = DrawState.PAUSED
            elif self._state == DrawState.PAUSED:
                self._state = DrawState.NO_HAND

    def set_mode(self, mode: str):
        self.mode = mode
        if mode == "mouse":
            self._state = MouseState.NO_HAND
        else:
            self._state = DrawState.NO_HAND

    def process(self, landmarks: Optional[np.ndarray],
                cursor_pos: Tuple[float, float],
                now: float) -> FSMResult:
        """Process one frame. Returns FSMResult with events + debug info."""
        events: List[PointerEvent] = []
        gesture_name = "无"
        right_progress = 0.0
        scroll_delta = 0
        pen_pressure = 0.0

        # PAUSED state - only responds to resume (hand reappears as pointing)
        if self.mode == "mouse" and self._state == MouseState.PAUSED:
            if landmarks is not None and classify_gesture(landmarks, self.pinch_enter, self.pinch_exit).get("is_pointing"):
                self._state = MouseState.HOVER
            return FSMResult(events, self._state.name, "暂停", 0.0, 0, pen_pressure, self._last_pos)
        if self.mode == "draw" and self._state == DrawState.PAUSED:
            if landmarks is not None and classify_gesture(landmarks, self.pinch_enter, self.pinch_exit).get("is_pointing"):
                self._state = DrawState.HOVER
            return FSMResult(events, self._state.name, "暂停", 0.0, 0, pen_pressure, self._last_pos)

        # No hand
        if landmarks is None:
            if self._lost_hand_since is None:
                self._lost_hand_since = now
            if self.mode == "mouse":
                if self._state in (MouseState.PINCH_ARMED, MouseState.CLICK, MouseState.DRAG):
                    events.append(PointerEvent.left_up(*cursor_pos))
                self._state = MouseState.NO_HAND
            else:
                if self._state in (DrawState.PEN_ARMED, DrawState.PEN_DOWN, DrawState.ANCHOR_WAIT):
                    events.append(PointerEvent.pen_up(*cursor_pos))
                self._state = DrawState.NO_HAND
            self._palm_detected_since = None
            self._v_hold_since = None
            self._two_finger_since = None
            self._anchor_since = None
            self._anchor_pos = None
            self._prev_gesture_conf = {}
            return FSMResult(events, self._state.name, "无", 0.0, 0, 0.0, self._last_pos)

        self._lost_hand_since = None
        self._last_pos = cursor_pos

        conf = classify_gesture(landmarks, self.pinch_enter, self.pinch_exit)
        pinch = conf["pinch_ratio"]
        pen_pressure = self._pinch_to_pressure(pinch)

        # Palm open → PAUSE any state
        if conf["is_palm_open"]:
            if self._palm_detected_since is None:
                self._palm_detected_since = now
            if now - self._palm_detected_since >= self.palm_pause_ms / 1000.0:
                if self.mode == "mouse":
                    if self._state in (MouseState.PINCH_ARMED, MouseState.CLICK, MouseState.DRAG):
                        events.append(PointerEvent.left_up(*cursor_pos))
                        events.append(PointerEvent.pause())
                    self._state = MouseState.PAUSED
                else:
                    if self._state in (DrawState.PEN_ARMED, DrawState.PEN_DOWN, DrawState.ANCHOR_WAIT):
                        events.append(PointerEvent.pen_up(*cursor_pos))
                        events.append(PointerEvent.pause())
                    self._state = DrawState.PAUSED
                self._palm_detected_since = now
                return FSMResult(events, self._state.name, "张开手掌-暂停", 0.0, 0, pen_pressure, self._last_pos)
        else:
            self._palm_detected_since = None

        if self.mode == "mouse":
            result = self._process_mouse(conf, pinch, cursor_pos, now, events, gesture_name, right_progress, scroll_delta)
        else:
            result = self._process_draw(conf, pinch, cursor_pos, now, events, gesture_name, pen_pressure)

        self._prev_gesture_conf = conf
        return result

    def _process_mouse(self, conf: dict, pinch: float, cursor_pos: Tuple[float, float],
                       now: float, events: List[PointerEvent], gesture_name: str,
                       right_progress: float, scroll_delta: int) -> FSMResult:
        state = self._state
        cooldown = now < self._cool_down_until

        # Always emit cursor move if pointer/hand visible
        if conf["is_pointing"] or conf["is_pinch_loose"] or conf["is_two_finger"] or conf["is_v_hold"]:
            events.append(PointerEvent.move(*cursor_pos))

        if state == MouseState.NO_HAND:
            if conf["is_pointing"]:
                self._state = MouseState.HOVER
                self._enter_time = now
                gesture_name = "点指-悬停"
            else:
                gesture_name = "等待手势"

        elif state == MouseState.HOVER:
            if conf["is_pinch"] and not cooldown:
                self._state = MouseState.PINCH_ARMED
                self._enter_time = now
                self._pinch_start_pos = cursor_pos
                gesture_name = "捏合-蓄力"
            elif conf["is_v_hold"] and not cooldown:
                self._state = MouseState.V_ARMED
                self._v_hold_since = now
                gesture_name = "V字-右键确认"
            elif conf["is_two_finger"]:
                self._state = MouseState.TWO_FINGER
                self._two_finger_since = now
                gesture_name = "双指并拢-滚动"
            elif conf["is_fist"]:
                gesture_name = "握拳-无动作"
            elif conf["is_pointing"]:
                gesture_name = "点指-悬停"
            else:
                gesture_name = "未知"

        elif state == MouseState.PINCH_ARMED:
            if conf["is_pinch"]:
                hold_ms = (now - self._enter_time) * 1000
                moved = _px_dist(cursor_pos, self._pinch_start_pos)
                if hold_ms >= self.drag_hold_ms or moved >= self.click_max_px:
                    self._state = MouseState.DRAG
                    events.append(PointerEvent.left_down(*self._pinch_start_pos))
                    gesture_name = "拖拽中"
                else:
                    gesture_name = f"捏合蓄力{int(hold_ms)}ms"
            elif conf["is_palm_open"]:
                gesture_name = "张开手掌-等待暂停"
            else:
                hold_ms = (now - self._enter_time) * 1000
                moved = _px_dist(cursor_pos, self._pinch_start_pos)
                if hold_ms < self.click_max_ms and moved < self.click_max_px:
                    double_ok = (now - self._last_click_time) * 1000 < self.double_click_ms
                    if double_ok and _px_dist(cursor_pos, self._last_click_pos) < 20:
                        pass
                    events.append(PointerEvent.left_down(*self._pinch_start_pos))
                    events.append(PointerEvent.left_up(*cursor_pos))
                    self._last_click_time = now
                    self._last_click_pos = self._pinch_start_pos
                    self._cool_down_until = now + self.cooldown_ms / 1000.0
                    gesture_name = "单击"
                else:
                    gesture_name = "捏合释放(超时/位移过大)"
                self._state = MouseState.HOVER

        elif state == MouseState.DRAG:
            if conf["is_palm_open"]:
                gesture_name = "张开手掌-等待暂停"
            elif not conf["is_pinch_loose"]:
                events.append(PointerEvent.left_up(*cursor_pos))
                self._state = MouseState.HOVER
                self._cool_down_until = now + self.cooldown_ms / 1000.0
                gesture_name = "拖拽结束"
            else:
                gesture_name = "拖拽中"

        elif state == MouseState.TWO_FINGER:
            if not conf["is_two_finger"]:
                self._state = MouseState.HOVER
                self._two_finger_since = None
                gesture_name = "滚动结束"
            else:
                if self._two_finger_since is None:
                    self._two_finger_since = now
                    self._scroll_anchor = cursor_pos[1]
                stable_ms = (now - self._two_finger_since) * 1000
                if stable_ms >= self.scroll_enter_ms:
                    dy_px = self._scroll_anchor - cursor_pos[1]
                    if abs(dy_px) > 1:
                        delta = int(np.sign(dy_px) * min(120 * 3, abs(dy_px) / 120.0 * self.scroll_gain))
                        events.append(PointerEvent.wheel(delta))
                        self._scroll_anchor = cursor_pos[1]
                        scroll_delta = delta
                    gesture_name = "滚动中"

        elif state == MouseState.V_ARMED:
            if not conf["is_v_hold"]:
                self._state = MouseState.HOVER
                self._v_hold_since = None
                gesture_name = "V字取消"
            else:
                held_ms = (now - self._v_hold_since) * 1000 if self._v_hold_since else 0
                right_progress = min(1.0, held_ms / self.right_click_hold_ms)
                if held_ms >= self.right_click_hold_ms:
                    events.append(PointerEvent.right_click(*cursor_pos))
                    self._state = MouseState.HOVER
                    self._v_hold_since = None
                    self._cool_down_until = now + self.cooldown_ms / 1000.0
                    gesture_name = "右键"
                else:
                    gesture_name = f"V字确认 {int(held_ms)}ms"

        return FSMResult(events, self._state.name, gesture_name, right_progress, scroll_delta, 0.0, self._last_pos)

    def _process_draw(self, conf: dict, pinch: float, cursor_pos: Tuple[float, float],
                      now: float, events: List[PointerEvent], gesture_name: str,
                      pen_pressure: float) -> FSMResult:
        state = self._state

        if conf["is_pointing"] or conf["is_pinch_loose"]:
            events.append(PointerEvent.move(*cursor_pos))

        if state == DrawState.NO_HAND:
            if conf["is_pointing"]:
                self._state = DrawState.HOVER
                gesture_name = "笔尖-悬停"
            else:
                gesture_name = "等待手势"

        elif state == DrawState.HOVER:
            if conf["is_pinch"]:
                self._state = DrawState.PEN_ARMED
                self._enter_time = now
                self._pinch_start_pos = cursor_pos
                gesture_name = "准备落笔"
            elif conf["is_pointing"]:
                gesture_name = "笔尖-悬停"
            else:
                gesture_name = "等待手势"

        elif state == DrawState.PEN_ARMED:
            if conf["is_pinch"]:
                # Start anchor wait
                if self._anchor_since is None:
                    self._anchor_since = now
                    self._anchor_pos = cursor_pos
                held_ms = (now - self._anchor_since) * 1000
                if held_ms >= self._anchor_wait_ms:
                    events.append(PointerEvent.pen_down(*self._anchor_pos, pressure=pen_pressure))
                    self._state = DrawState.PEN_DOWN
                    gesture_name = "落笔中"
            else:
                self._state = DrawState.HOVER
                self._anchor_since = None
                self._anchor_pos = None
                gesture_name = "取消落笔"

        elif state == DrawState.PEN_DOWN:
            if not conf["is_pinch_loose"]:
                events.append(PointerEvent.pen_up(*cursor_pos))
                self._state = DrawState.HOVER
                self._anchor_since = None
                self._anchor_pos = None
                gesture_name = "抬笔"
            else:
                events.append(PointerEvent.pen_move(*cursor_pos, pressure=pen_pressure))
                gesture_name = "绘制中"

        return FSMResult(events, self._state.name, gesture_name, 0.0, 0, pen_pressure, self._last_pos)

    @staticmethod
    def _pinch_to_pressure(pinch: float) -> float:
        if pinch <= 0.2:
            return 1.0
        if pinch >= 0.5:
            return 0.15
        return 1.0 - (pinch - 0.2) / 0.3 * 0.85


def _px_dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))