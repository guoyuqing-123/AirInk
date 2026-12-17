from __future__ import annotations
import threading
import time
import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraCapture:
    """Dedicated thread camera capture — keeps only the latest frame."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 fps: int = 30, mirror: bool = True):
        self._index = index
        self._width = width
        self._height = height
        self._fps = fps
        self._mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0

        self._frame_count = 0
        self._fps_last_ts = time.time()
        self._measured_fps = 0.0

    def start(self) -> bool:
        if self._running:
            return True
        self._cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            logger.error("Failed to open camera index %d", self._index)
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="Camera")
        self._thread.start()
        logger.info("Camera started (index=%d, %dx%d@%dfps)", self._index,
                     self._width, self._height, self._fps)
        return True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        with self._frame_lock:
            self._latest_frame = None
        logger.info("Camera stopped")

    def get_frame(self) -> Tuple[Optional[np.ndarray], float]:
        with self._frame_lock:
            return self._latest_frame, self._latest_ts

    @property
    def measured_fps(self) -> float:
        return self._measured_fps

    @property
    def resolution(self) -> Tuple[int, int]:
        if self._cap:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (0, 0)

    def _capture_loop(self):
        while self._running:
            if not self._cap:
                time.sleep(0.01)
                continue
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.005)
                continue

            if self._mirror:
                frame = cv2.flip(frame, 1)

            with self._frame_lock:
                self._latest_frame = frame
                self._latest_ts = time.time()

            self._frame_count += 1
            now = time.time()
            dt = now - self._fps_last_ts
            if dt >= 1.0:
                self._measured_fps = self._frame_count / dt
                self._frame_count = 0
                self._fps_last_ts = now