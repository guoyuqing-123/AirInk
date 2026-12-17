from __future__ import annotations
import time
import logging
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

LANDMARK_NAMES = {
    0: "wrist", 1: "thumb_cmc", 2: "thumb_mcp", 3: "thumb_ip", 4: "thumb_tip",
    5: "index_mcp", 6: "index_pip", 7: "index_dip", 8: "index_tip",
    9: "middle_mcp", 10: "middle_pip", 11: "middle_dip", 12: "middle_tip",
    13: "ring_mcp", 14: "ring_pip", 15: "ring_dip", 16: "ring_tip",
    17: "pinky_mcp", 18: "pinky_pip", 19: "pinky_dip", 20: "pinky_tip",
}


class HandTracker:
    """MediaPipe HandLandmarker wrapper (VIDEO mode)."""

    def __init__(self, model_path: str | Path, max_hands: int = 1,
                 min_detection_confidence: float = 0.6,
                 min_hand_presence_confidence: float = 0.6,
                 min_tracking_confidence: float = 0.6):
        self._model_path = Path(model_path)
        self._max_hands = max_hands
        self._min_det = min_detection_confidence
        self._min_presence = min_hand_presence_confidence
        self._min_tracking = min_tracking_confidence
        self._landmarker = None
        self._infer_fps = 0.0
        self._frame_count = 0
        self._fps_last_ts = time.time()

    def is_model_available(self) -> bool:
        return self._model_path.exists()

    def initialize(self) -> bool:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError:
            logger.error("MediaPipe not installed")
            return False

        if not self._model_path.exists():
            logger.error("HandLandmarker model not found at %s", self._model_path)
            return False

        try:
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self._model_path)
                ),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=self._max_hands,
                min_hand_detection_confidence=self._min_det,
                min_hand_presence_confidence=self._min_presence,
                min_tracking_confidence=self._min_tracking,
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
            logger.info("HandLandmarker initialized OK (model=%s)", self._model_path)
            return True
        except Exception as e:
            logger.error("Failed to init HandLandmarker: %s", e)
            return False

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Optional[List[np.ndarray]]:
        """Run HandLandmarker on a frame. Returns list of (21,3) normalized coords or None."""
        if self._landmarker is None:
            return None

        try:
            import mediapipe as mp

            rgb = cv2_bgr_to_rgb(frame_bgr)
            mp_image = mp.Image(mp.ImageFormat.SRGB, rgb)
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

            self._frame_count += 1
            now = time.time()
            dt = now - self._fps_last_ts
            if dt >= 1.0:
                self._infer_fps = self._frame_count / dt
                self._frame_count = 0
                self._fps_last_ts = now

            if result and result.hand_landmarks:
                hands = []
                for hand_lm in result.hand_landmarks:
                    arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm], dtype=np.float32)
                    hands.append(arr)
                return hands
            return None
        except Exception as e:
            logger.error("Hand detection error: %s", e)
            return None

    @property
    def infer_fps(self) -> float:
        return self._infer_fps

    def close(self):
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None


def cv2_bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)