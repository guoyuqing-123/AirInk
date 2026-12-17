from __future__ import annotations
import os
from typing import Optional, List, Tuple

from PySide6.QtCore import Qt, QPointF, QRect, QSize
from PySide6.QtGui import QPainter, QPen, QColor, QImage, QPixmap, QUndoStack, QUndoCommand
from PySide6.QtWidgets import QWidget, QFileDialog, QColorDialog, QSpinBox, QPushButton, QHBoxLayout, QVBoxLayout, QLabel, QSlider, QToolBar, QMainWindow, QMessageBox

from ..actions.events import PointerEvent, EventType


class DrawStroke:
    def __init__(self, color: QColor, base_width: float):
        self.color = color
        self.base_width = base_width
        self.points: List[Tuple[QPointF, float]] = []

    def add_point(self, pos: QPointF, pressure: float = 1.0):
        self.points.append((pos, pressure))


class CanvasWidget(QWidget):
    """Internal AirInk drawing canvas. Accepts both mouse and PointerEvent-based ink."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StaticContents)
        self._strokes: List[DrawStroke] = []
        self._current: Optional[DrawStroke] = None
        self._image: Optional[QImage] = None
        self._undo_stack = QUndoStack(self)

        self._color = QColor(30, 30, 30)
        self._base_width = 3.0
        self._use_pressure = True
        self._eraser_mode = False

        self._ink_active = False
        self._ink_last_pos: Optional[QPointF] = None
        self._ink_bbox = QRect()

        self.setMinimumSize(800, 500)
        self.resize(1000, 600)

    def resizeEvent(self, event):
        if self._image is None or self._image.size() != self.size():
            new_img = QImage(self.size(), QImage.Format_ARGB32)
            new_img.fill(Qt.white)
            if self._image:
                p = QPainter(new_img)
                p.drawImage(0, 0, self._image)
                p.end()
            self._image = new_img
        super().resizeEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self._image:
            p.drawImage(0, 0, self._image)
        self._draw_current_stroke(p)
        p.end()

    def _draw_current_stroke(self, p: QPainter):
        if not self._current or len(self._current.points) < 1:
            return
        stroke = self._current
        pts = stroke.points
        p.setPen(Qt.NoPen)
        for i, (pos, pres) in enumerate(pts):
            w = stroke.base_width * (pres if self._use_pressure else 1.0)
            grad = QPen(stroke.color, max(0.5, w))
            grad.setCapStyle(Qt.RoundCap)
            grad.setJoinStyle(Qt.RoundJoin)
            p.setPen(grad)
            if i == 0:
                p.drawPoint(pos)
            else:
                prev_pos, _prev_pres = pts[i - 1]
                p.drawLine(prev_pos, pos)

    # ── Mouse interactions ──────────────────────────────────────────────
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._begin_stroke(event.position().toPointF())
            self._update_bbox(event.position().toPointF())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton and self._current:
            self._current.add_point(event.position().toPointF(), 0.8)
            self._update_bbox(event.position().toPointF())
            self.update(self._ink_bbox.adjusted(-10, -10, 10, 10))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._current:
            self._finish_stroke()

    # ── PointerEvent-based ink (from AirInk state machine) ─────────────
    def handle_ink_event(self, evt: PointerEvent):
        local = self._global_to_local(evt.x, evt.y)
        if evt.type == EventType.PEN_DOWN:
            self._begin_stroke(local)
            self._current.add_point(local, evt.pressure)
            self._ink_active = True
            self._ink_last_pos = local
        elif evt.type == EventType.PEN_MOVE and self._ink_active:
            if self._current and self._ink_last_pos is not None:
                self._current.add_point(local, evt.pressure)
                self._update_bbox(local)
                self.update(self._ink_bbox.adjusted(-10, -10, 10, 10))
            self._ink_last_pos = local
        elif evt.type == EventType.PEN_UP:
            if self._ink_active and self._current:
                self._finish_stroke()
            self._ink_active = False
            self._ink_last_pos = None

    def _global_to_local(self, gx: float, gy: float) -> QPointF:
        gp = self.mapFromGlobal(QPointF(gx, gy))
        return gp

    # ── Stroke lifecycle ───────────────────────────────────────────────
    def _begin_stroke(self, pos: QPointF):
        self._current = DrawStroke(
            QColor(245, 245, 245) if self._eraser_mode else self._color,
            self._base_width * 4.0 if self._eraser_mode else self._base_width,
        )
        self._ink_bbox = QRect(int(pos.x()) - 5, int(pos.y()) - 5, 10, 10)

    def _update_bbox(self, pos: QPointF):
        r = 15
        rect = QRect(int(pos.x()) - r, int(pos.y()) - r, 2 * r, 2 * r)
        self._ink_bbox = self._ink_bbox.united(rect)

    def _finish_stroke(self):
        if self._current and self._image is not None and len(self._current.points) > 0:
            p = QPainter(self._image)
            p.setRenderHint(QPainter.Antialiasing)
            stroke = self._current
            pts = stroke.points
            for i, (pos, pres) in enumerate(pts):
                w = stroke.base_width * (pres if self._use_pressure else 1.0)
                pen = QPen(stroke.color, max(0.5, w))
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                if i == 0:
                    p.drawPoint(pos)
                else:
                    prev_pos, _ = pts[i - 1]
                    p.drawLine(prev_pos, pos)
            p.end()
            self._strokes.append(self._current)
        self._current = None
        self.update()

    # ── Public API ──────────────────────────────────────────────────────
    def set_color(self, color: QColor):
        self._color = color

    def set_base_width(self, w: float):
        self._base_width = max(0.5, min(30.0, w))

    def set_pressure_enabled(self, on: bool):
        self._use_pressure = on

    def set_eraser(self, on: bool):
        self._eraser_mode = on

    def clear(self):
        if self._image:
            self._image.fill(Qt.white)
        self._strokes.clear()
        self.update()

    def undo(self):
        if not self._strokes:
            return
        self._strokes.pop()
        self._recompose_image()
        self.update()

    def redo(self):
        pass

    def _recompose_image(self):
        if not self._image:
            return
        self._image.fill(Qt.white)
        p = QPainter(self._image)
        p.setRenderHint(QPainter.Antialiasing)
        for stroke in self._strokes:
            pts = stroke.points
            for i, (pos, pres) in enumerate(pts):
                w = stroke.base_width * (pres if self._use_pressure else 1.0)
                pen = QPen(stroke.color, max(0.5, w))
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                if i == 0:
                    p.drawPoint(pos)
                else:
                    prev_pos, _ = pts[i - 1]
                    p.drawLine(prev_pos, pos)
        p.end()

    def export_png(self, path: Optional[str] = None) -> Optional[str]:
        if not self._image:
            return None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "导出 PNG", "", "PNG (*.png)")
            if not path:
                return None
        self._image.save(path, "PNG")
        return path


class CanvasWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AirInk · 自有画板")
        self.resize(1024, 640)

        self.canvas = CanvasWidget()
        self.setCentralWidget(self.canvas)

        toolbar = QToolBar()
        self.addToolBar(toolbar)

        color_btn = QPushButton("🎨 颜色")
        color_btn.clicked.connect(self._pick_color)
        toolbar.addWidget(color_btn)

        width_label = QLabel("笔宽:")
        toolbar.addWidget(width_label)
        self.width_slider = QSlider(Qt.Horizontal)
        self.width_slider.setRange(1, 30)
        self.width_slider.setValue(3)
        self.width_slider.valueChanged.connect(lambda v: self.canvas.set_base_width(float(v)))
        toolbar.addWidget(self.width_slider)

        self.pressure_chk = QPushButton("笔压")
        self.pressure_chk.setCheckable(True)
        self.pressure_chk.setChecked(True)
        self.pressure_chk.toggled.connect(self.canvas.set_pressure_enabled)
        toolbar.addWidget(self.pressure_chk)

        self.eraser_btn = QPushButton("橡皮")
        self.eraser_btn.setCheckable(True)
        self.eraser_btn.toggled.connect(self.canvas.set_eraser)
        toolbar.addWidget(self.eraser_btn)

        clear_btn = QPushButton("🗑 清空")
        clear_btn.clicked.connect(self.canvas.clear)
        toolbar.addWidget(clear_btn)

        undo_btn = QPushButton("↶ 撤销")
        undo_btn.clicked.connect(self.canvas.undo)
        toolbar.addWidget(undo_btn)

        export_btn = QPushButton("💾 导出 PNG")
        export_btn.clicked.connect(self._export)
        toolbar.addWidget(export_btn)

        self._color_indicator = QLabel(" ● ")
        self._color_indicator.setStyleSheet(f"color: {self.canvas._color.name()}; font-size: 18px;")
        toolbar.addWidget(self._color_indicator)

    def _pick_color(self):
        c = QColorDialog.getColor(self.canvas._color, self, "选择颜色")
        if c.isValid():
            self.canvas.set_color(c)
            self._color_indicator.setStyleSheet(f"color: {c.name()}; font-size: 18px;")

    def _export(self):
        p = self.canvas.export_png()
        if p:
            QMessageBox.information(self, "导出成功", f"已保存到:\n{p}")