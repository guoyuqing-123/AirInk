from __future__ import annotations
import ctypes
from ctypes import wintypes
import queue
import sys
import threading
import time
import logging
from typing import Optional

from .events import PointerEvent, EventType
from ..system.dpi import get_virtual_screen_rect

logger = logging.getLogger(__name__)


MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    class _INPUT(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    _anonymous_ = ("_input",)
    _fields_ = [("type", wintypes.DWORD), ("_input", _INPUT)]


class WinInputExecutor:
    """Threaded Windows input executor using SendInput."""

    def __init__(self):
        self._queue: queue.Queue[PointerEvent] = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._left_down = False
        self._paused = True
        self._emergency = False
        self._target_down = False
        self._last_pos = (0, 0)

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="WinInput")
        self._thread.start()

    def stop(self):
        self._running = False
        self.flush()
        self._force_release_all()
        if self._thread:
            self._thread.join(timeout=1.0)

    def set_paused(self, paused: bool):
        self._paused = paused
        if paused:
            self._force_release_all()

    def set_emergency(self, emergency: bool):
        self._emergency = emergency
        if emergency:
            self._force_release_all()

    def submit(self, event: PointerEvent):
        if self._emergency:
            return
        self._queue.put(event)

    def flush(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _force_release_all(self):
        if self._left_down:
            self._send_mouse_event(MOUSEEVENTF_LEFTUP, *self._last_pos)
            self._left_down = False
        if self._target_down:
            self._send_mouse_event(MOUSEEVENTF_LEFTUP, *self._last_pos)
            self._target_down = False

    def _run(self):
        while self._running:
            try:
                evt = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self._handle_event(evt)
            except Exception as e:
                logger.error("Error handling input event: %s", e)

    def _handle_event(self, evt: PointerEvent):
        if evt.type == EventType.EMERGENCY_STOP:
            self._emergency = True
            self._force_release_all()
            return

        if evt.type == EventType.PAUSE:
            self._paused = True
            self._force_release_all()
            return

        if evt.type == EventType.RESUME:
            self._paused = False
            return

        if self._paused or self._emergency:
            return

        x, y = evt.x, evt.y

        if evt.type == EventType.MOVE:
            self._send_absolute_move(x, y)
            self._last_pos = (x, y)

        elif evt.type == EventType.LEFT_DOWN:
            self._send_absolute_move(x, y)
            self._send_mouse_event(MOUSEEVENTF_LEFTDOWN, x, y)
            self._left_down = True
            self._last_pos = (x, y)

        elif evt.type == EventType.LEFT_UP:
            self._send_absolute_move(x, y)
            self._send_mouse_event(MOUSEEVENTF_LEFTUP, x, y)
            self._left_down = False
            self._last_pos = (x, y)

        elif evt.type == EventType.RIGHT_CLICK:
            self._send_absolute_move(x, y)
            self._send_mouse_event(MOUSEEVENTF_RIGHTDOWN, x, y)
            time.sleep(0.01)
            self._send_mouse_event(MOUSEEVENTF_RIGHTUP, x, y)
            self._last_pos = (x, y)

        elif evt.type == EventType.WHEEL:
            self._send_mouse_event(MOUSEEVENTF_WHEEL, x, y, data=int(evt.wheel_delta))

        elif evt.type == EventType.HWHEEL:
            self._send_mouse_event(MOUSEEVENTF_HWHEEL, x, y, data=int(evt.wheel_delta))

        elif evt.type == EventType.PEN_DOWN:
            self._send_absolute_move(x, y)
            self._send_mouse_event(MOUSEEVENTF_LEFTDOWN, x, y)
            self._target_down = True
            self._last_pos = (x, y)

        elif evt.type == EventType.PEN_MOVE:
            self._send_absolute_move(x, y)
            self._last_pos = (x, y)

        elif evt.type == EventType.PEN_UP:
            self._send_absolute_move(x, y)
            self._send_mouse_event(MOUSEEVENTF_LEFTUP, x, y)
            self._target_down = False
            self._last_pos = (x, y)

    @staticmethod
    def _screen_to_absolute(x: float, y: float) -> tuple[int, int]:
        vr = get_virtual_screen_rect()
        left, top, w, h = vr
        if w <= 0 or h <= 0:
            w, h = 1920, 1080
        norm_x = max(0.0, min(1.0, (x - left) / w))
        norm_y = max(0.0, min(1.0, (y - top) / h))
        abs_x = int(norm_x * 65535)
        abs_y = int(norm_y * 65535)
        return abs_x, abs_y

    def _send_absolute_move(self, x: float, y: float):
        abs_x, abs_y = self._screen_to_absolute(x, y)
        self._send_mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, abs_x, abs_y)

    @staticmethod
    def _send_mouse_event(flags: int, x: int = 0, y: int = 0, data: int = 0):
        mi = MOUSEINPUT(
            dx=x, dy=y,
            mouseData=data,
            dwFlags=flags,
            time=0,
            dwExtraInfo=None,
        )
        inp = INPUT()
        inp.type = 0
        inp.mi = mi
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))