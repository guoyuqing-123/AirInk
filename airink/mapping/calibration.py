from __future__ import annotations
import numpy as np
import cv2
from typing import List, Tuple, Optional


CALIBRATION_POINTS_5 = [
    (0.0, 0.0),
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0),
    (0.5, 0.5),
]


def compute_homography(camera_points: List[Tuple[float, float]],
                       screen_points: List[Tuple[float, float]]) -> Optional[np.ndarray]:
    """Compute perspective transform from normalized camera coords to screen pixels.

    camera_points & screen_points: each (x, y) list of at least 4 pts.
    Returns 3x3 homography matrix H where [sx, sy, 1]^T ~ H @ [cx, cy, 1]^T.
    """
    if len(camera_points) < 4 or len(camera_points) != len(screen_points):
        return None
    src = np.array(camera_points, dtype=np.float32)
    dst = np.array(screen_points, dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        H, _ = cv2.findHomography(src, dst)
    return H


def apply_homography(H: np.ndarray, cx: float, cy: float) -> Tuple[float, float]:
    pt = np.array([[[cx, cy]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    sx, sy = float(out[0, 0, 0]), float(out[0, 0, 1])
    return sx, sy


def validate_center_error(H: np.ndarray,
                          center_camera: Tuple[float, float],
                          center_screen_expected: Tuple[float, float]) -> float:
    sx, sy = apply_homography(H, center_camera[0], center_camera[1])
    return float(np.hypot(sx - center_screen_expected[0], sy - center_screen_expected[1]))


class CalibrationStore:
    """Container for a valid calibration."""

    def __init__(self, homography: np.ndarray, screen_size: Tuple[int, int],
                 camera_size: Tuple[int, int], center_error: float = 0.0):
        self.H = homography
        self.screen_size = screen_size
        self.camera_size = camera_size
        self.center_error = center_error

    def to_dict(self) -> dict:
        return {
            "homography": self.H.tolist(),
            "screen_size": list(self.screen_size),
            "camera_size": list(self.camera_size),
            "center_error": self.center_error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationStore":
        return cls(
            homography=np.array(data["homography"], dtype=np.float64),
            screen_size=tuple(data["screen_size"]),
            camera_size=tuple(data["camera_size"]),
            center_error=data.get("center_error", 0.0),
        )

    def map_norm(self, cx: float, cy: float) -> Tuple[float, float]:
        return apply_homography(self.H, cx, cy)