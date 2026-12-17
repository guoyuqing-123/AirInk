from __future__ import annotations
import numpy as np
from typing import Tuple, Optional

from .calibration import CalibrationStore
from ..system.dpi import get_virtual_screen_rect


class CursorMapper:
    """Map normalized camera coordinates to virtual-screen pixel coordinates."""

    def __init__(self, calibration: Optional[CalibrationStore] = None,
                 comfort_zone: float = 0.75):
        self._calib = calibration
        self._comfort_zone = max(0.3, min(1.0, comfort_zone))

    def set_calibration(self, calib: CalibrationStore):
        self._calib = calib

    @property
    def has_calibration(self) -> bool:
        return self._calib is not None

    def map(self, cam_x_norm: float, cam_y_norm: float) -> Tuple[float, float]:
        """Apply comfort zone crop + homography to get virtual-screen coords."""
        if self._calib is None:
            vr = get_virtual_screen_rect()
            _, _, sw, sh = vr
            return cam_x_norm * sw, cam_y_norm * sh

        cx, cy = self._apply_comfort_zone(cam_x_norm, cam_y_norm)
        sx, sy = self._calib.map_norm(cx, cy)

        vr = get_virtual_screen_rect()
        left, top, w, h = vr
        sx = max(float(left), min(float(left + w), sx))
        sy = max(float(top), min(float(top + h), sy))
        return sx, sy

    def _apply_comfort_zone(self, x: float, y: float) -> Tuple[float, float]:
        cz = self._comfort_zone
        lo = (1 - cz) / 2
        hi = lo + cz
        cx = max(lo, min(hi, x))
        cy = max(lo, min(hi, y))
        nx = (cx - lo) / cz
        ny = (cy - lo) / cz
        return nx, ny

    def reset(self):
        pass