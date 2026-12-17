from __future__ import annotations
import math
import time
from typing import Optional, Tuple


class OneEuroFilter:
    """Original One Euro Filter. Works on a single float value, time-driven."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02,
                 d_cutoff: float = 1.0, x0: float = 0.0, freq: float = 120.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._freq = freq
        self._x = x0
        self._dx = 0.0
        self._initialized = False
        self._last_t: Optional[float] = None

    def _alpha(self, cutoff: float, te: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, t: Optional[float] = None) -> float:
        if t is None:
            t = time.time()
        if not self._initialized:
            self._x = x
            self._dx = 0.0
            self._last_t = t
            self._initialized = True
            return x
        te = t - self._last_t
        if te <= 0:
            te = 1.0 / self._freq
        self._last_t = t
        freq = 1.0 / te
        self._freq = freq
        alpha_d = self._alpha(self.d_cutoff, te)
        dx_est = alpha_d * ((x - self._x) * freq) + (1 - alpha_d) * self._dx
        d_cutoff = self.min_cutoff + self.beta * abs(dx_est)
        alpha = self._alpha(d_cutoff, te)
        x_est = alpha * x + (1 - alpha) * self._x
        self._x = x_est
        self._dx = dx_est
        return x_est

    def reset(self, x0: float = 0.0):
        self._x = x0
        self._dx = 0.0
        self._initialized = False
        self._last_t = None


class OneEuroFilter2D:
    """Pair of OneEuroFilters for x, y coordinates."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0):
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def filter(self, x: float, y: float, t: Optional[float] = None) -> Tuple[float, float]:
        return self._fx.filter(x, t), self._fy.filter(y, t)

    def reset(self, x0: float = 0.0, y0: float = 0.0):
        self._fx.reset(x0)
        self._fy.reset(y0)


class EMASmoother:
    """Simple Exponential Moving Average for (x,y)."""

    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self._x: Optional[float] = None
        self._y: Optional[float] = None

    def filter(self, x: float, y: float) -> Tuple[float, float]:
        if self._x is None:
            self._x = x
            self._y = y
            return x, y
        self._x = self.alpha * x + (1 - self.alpha) * self._x
        self._y = self.alpha * y + (1 - self.alpha) * self._y
        return self._x, self._y

    def reset(self, x0: float = 0.0, y0: float = 0.0):
        self._x = x0
        self._y = y0


class DummySmoother:
    """Pass-through when smoothing is off."""

    def filter(self, x: float, y: float, t=None) -> Tuple[float, float]:
        return x, y

    def reset(self, x0: float = 0.0, y0: float = 0.0):
        pass


def build_smoother(cfg: dict):
    mode = cfg.get("smoothing", "one_euro")
    if mode == "one_euro":
        oe = cfg.get("one_euro", {})
        return OneEuroFilter2D(
            min_cutoff=oe.get("min_cutoff", 1.0),
            beta=oe.get("beta", 0.02),
            d_cutoff=oe.get("d_cutoff", 1.0),
        )
    elif mode == "ema":
        return EMASmoother(alpha=cfg.get("ema_alpha", 0.35))
    return DummySmoother()