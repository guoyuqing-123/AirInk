from __future__ import annotations
import sys
import math
import time
from typing import Optional, Tuple

from PySide6.QtCore import Qt, QTimer, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QRadialGradient, QFont
from PySide6.QtWidgets import QWidget

from ..vision.gesture_fsm import FSMResult


MODE_COLORS = {
    "mouse": QColor(80, 170, 255),
    "draw": QColor(255, 140, 60),
}


class OverlayHUD(QWidget):
    """Full-screen, click-through translucent HUD overlay."""

    def __init__(self, virtual_rect: Tuple[int, int, int, int], mode: str = "mouse",
                 opacity: float = 0.85):
        super().__init__(None,
                         Qt.FramelessWindowHint | Qt.Tool |
                         Qt.WindowStaysOnTopHint | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_AlwaysStackOnTop)
        self.setWindowFlags(self.windowFlags() | Qt.NoDropShadowWindowHint)

        left, top, w, h = virtual_rect
        self.setGeometry(left, top, w, h)

        self._mode = mode
        self._opacity = opacity
        self._result: Optional[FSMResult] = None
        self._cursor_pos: Tuple[float, float] = (0.0, 0.0)
        self._visible = True
        self._paused = False
        self._mode_hint = ""

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)
        self._timer.start()

    def set_mode(self, mode: str):
        self._mode = mode

    def set_paused(self, paused: bool):
        self._paused = paused

    def set_mode_hint(self, hint: str):
        self._mode_hint = hint

    def update_result(self, result: FSMResult, cursor_pos: Tuple[float, float]):
        self._result = result
        self._cursor_pos = cursor_pos

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        if self._paused:
            self._draw_paused(p)

        self._draw_cursor_ring(p)
        self._draw_mode_badge(p)
        self._draw_gesture_label(p)
        self._draw_right_progress(p)
        self._draw_pressure_arc(p)

        p.end()

    def _draw_paused(self, p: QPainter):
        rect = self.rect()
        pen = QPen(QColor(255, 60, 60, 200), 8)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect.adjusted(4, 4, -4, -4))
        p.setPen(QPen(QColor(255, 60, 60, 230)))
        font = QFont()
        font.setPointSize(24)
        font.setBold(True)
        p.setFont(font)
        p.drawText(rect, Qt.AlignCenter, "已暂停 · 张开手掌或热键恢复")

    def _draw_cursor_ring(self, p: QPainter):
        x, y = self._cursor_pos
        c = self.rect()
        if not QRectF(self.rect()).contains(QPointF(x, y)):
            return
        color = MODE_COLORS.get(self._mode, QColor(120, 120, 120))
        alpha = int(255 * self._opacity)
        pen = QPen(QColor(color.red(), color.green(), color.blue(), alpha), 3)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        # Outer ring (idle state)
        p.drawEllipse(QPointF(x, y), 16, 16)

        # Inner dot
        grad = QRadialGradient(QPointF(x, y), 6)
        grad.setColorAt(0, QColor(color.red(), color.green(), color.blue(), 230))
        grad.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 0))
        p.setBrush(QBrush(grad))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(x, y), 6, 6)

    def _draw_mode_badge(self, p: QPainter):
        rect = self.rect()
        badge_w, badge_h = 130, 52
        x = rect.right() - badge_w - 18
        y = rect.bottom() - badge_h - 18
        c = MODE_COLORS.get(self._mode, QColor(120, 120, 120))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(30, 30, 30, 200))
        p.drawRoundedRect(x, y, badge_w, badge_h, 10, 10)
        p.setBrush(c)
        p.drawEllipse(x + 10, y + 14, 24, 24)
        p.setPen(QPen(QColor(240, 240, 240, 230)))
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        p.setFont(font)
        label = "鼠标模式" if self._mode == "mouse" else "绘画模式"
        p.drawText(x + 42, y + 22, label)
        p.setPen(QPen(QColor(200, 200, 200, 180)))
        font.setPointSize(9)
        font.setBold(False)
        p.setFont(font)
        if self._mode_hint:
            p.drawText(x + 42, y + 40, self._mode_hint)

    def _draw_gesture_label(self, p: QPainter):
        if not self._result:
            return
        label = self._result.gesture_name
        if not label:
            return
        rect = self.rect()
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        p.setFont(font)
        metrics = p.fontMetrics()
        tw = metrics.horizontalAdvance(label)
        x = rect.right() - tw - 40
        y = rect.top() + 24
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(30, 30, 30, 180))
        p.drawRoundedRect(x - 8, y - 18, tw + 16, 28, 8, 8)
        p.setPen(QPen(QColor(240, 240, 240, 230)))
        p.drawText(x, y, label)

    def _draw_right_progress(self, p: QPainter):
        if not self._result or self._result.right_click_progress <= 0:
            return
        progress = self._result.right_click_progress
        x, y = self._cursor_pos
        pen = QPen(QColor(255, 180, 50), 5)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        rect = QRectF(x - 28, y - 28, 56, 56)
        angle = int(-progress * 360 * 16)
        p.drawArc(rect, 90 * 16, angle)

    def _draw_pressure_arc(self, p: QPainter):
        if self._mode != "draw" or not self._result:
            return
        pressure = self._result.pen_pressure
        if pressure <= 0:
            return
        x, y = self._cursor_pos
        pen = QPen(QColor(255, 140, 60), 4)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        rect = QRectF(x - 24, y - 24, 48, 48)
        arc_span = int(-pressure * 270 * 16)
        p.drawArc(rect, 135 * 16, arc_span)