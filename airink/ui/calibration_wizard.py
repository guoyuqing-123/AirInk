from __future__ import annotations
import time
from typing import List, Tuple, Optional

from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, Signal
from PySide6.QtGui import QPainter, QPen, QColor, QBrush
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QApplication, QMessageBox,
)

from ..mapping.calibration import CalibrationStore, compute_homography


TARGET_POINTS_NORM: List[Tuple[float, float]] = [
    (0.05, 0.05),
    (0.95, 0.05),
    (0.95, 0.95),
    (0.05, 0.95),
    (0.5, 0.5),
]

POINT_NAMES = ["左上", "右上", "右下", "左下", "中心"]


class CalibrationWizard(QWidget):
    """Fullscreen 5-point calibration overlay."""

    finished = Signal()

    def __init__(self, screen_rect: Tuple[int, int, int, int],
                 get_current_frame):
        super().__init__(None,
                         Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)

        left, top, w, h = screen_rect
        self.setGeometry(left, top, w, h)

        self._get_current_frame = get_current_frame
        self._target_idx = 0
        self._cam_samples: List[List[float]] = []
        self._done = False
        self._result: Optional[CalibrationStore] = None
        self._stable_since: Optional[float] = None
        self._stable_threshold = 0.03
        self._stable_duration = 0.5
        self._waiting_for_user = True
        self._samples_buffer: List[Tuple[float, float]] = []
        self._current_finger_xy: Optional[Tuple[float, float]] = None
        self._last_hint_text: str = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(30, 30, 30, 30)

        title = QLabel("AirInk 5点校准")
        title.setStyleSheet("color: white; font-size: 28px; font-weight: bold;")
        title.setAlignment(Qt.AlignCenter)
        outer.addWidget(title)

        hint = QLabel()
        hint.setStyleSheet("color: #ccc; font-size: 18px; background: rgba(0,0,0,0.6); "
                           "padding: 10px; border-radius: 8px;")
        hint.setAlignment(Qt.AlignCenter)
        outer.addWidget(hint)
        self._hint_label = hint

        outer.addStretch()

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._cancel_btn = QPushButton("取消")
        self._cancel_btn.clicked.connect(self._on_cancel)
        self._cancel_btn.setStyleSheet("padding: 8px 24px; font-size: 16px;")
        btn_row.addWidget(self._cancel_btn)

        self._next_btn = QPushButton("开始采集")
        self._next_btn.clicked.connect(self._on_start_collect)
        self._next_btn.setStyleSheet("padding: 8px 24px; font-size: 16px;")
        btn_row.addWidget(self._next_btn)

        self._done_btn = QPushButton("完成校准")
        self._done_btn.clicked.connect(self._finish_calibration)
        self._done_btn.setStyleSheet("padding: 8px 24px; font-size: 16px; "
                                     "background: #4CAF50; color: white;")
        self._done_btn.setEnabled(False)
        btn_row.addWidget(self._done_btn)

        outer.addLayout(btn_row)

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

        self._refresh_ui()

    def _refresh_ui(self):
        all_done = self._target_idx >= len(TARGET_POINTS_NORM)

        if all_done:
            self._next_btn.setEnabled(False)
            self._next_btn.setText("开始采集")
            self._done_btn.setEnabled(True)
        else:
            if self._waiting_for_user:
                self._next_btn.setEnabled(True)
                self._next_btn.setText("开始采集")
                self._done_btn.setEnabled(False)
            else:
                self._next_btn.setEnabled(False)
                self._next_btn.setText("采集中...")
                self._done_btn.setEnabled(False)

        self._update_hint()
        self.update()

    def _tick(self):
        frame = self._get_current_frame()
        if frame is None or len(frame) < 2:
            return
        landmarks, _ts = frame

        if landmarks is None or len(landmarks) == 0:
            self._stable_since = None
            self._samples_buffer.clear()
            self._current_finger_xy = None
            if not self._waiting_for_user:
                self._update_hint(extra="⚠️ 未检测到手 — 请将手掌对准摄像头")
                self.update()
            return

        lm = landmarks[0]
        idx_tip = 8
        x, y = float(lm[idx_tip, 0]), float(lm[idx_tip, 1])
        self._current_finger_xy = (x, y)

        self._samples_buffer.append((x, y))
        if len(self._samples_buffer) > 30:
            self._samples_buffer.pop(0)

        if self._waiting_for_user:
            self.update()
            return

        if len(self._samples_buffer) >= 10:
            xs = [s[0] for s in self._samples_buffer]
            ys = [s[1] for s in self._samples_buffer]
            spread = max(max(xs) - min(xs), max(ys) - min(ys))
            now = time.time()
            if spread < self._stable_threshold:
                if self._stable_since is None:
                    self._stable_since = now
                    self._update_hint(extra="✓ 检测到稳定，保持不动...")
                elif now - self._stable_since >= self._stable_duration:
                    self._collect_point()
                    return
                else:
                    elapsed = now - self._stable_since
                    pct = int(elapsed / self._stable_duration * 100)
                    self._update_hint(extra=f"✓ 稳定中 {pct}% — 再坚持一下！")
            else:
                self._stable_since = None
                self._update_hint(extra=f"手指在移动（±{spread:.3f}）— 请保持食指静止")
        else:
            self._update_hint(extra="正在收集采样...")

        self.update()

    def _collect_point(self):
        xs = sorted(s[0] for s in self._samples_buffer)
        ys = sorted(s[1] for s in self._samples_buffer)
        mx = xs[len(xs) // 2]
        my = ys[len(ys) // 2]
        self._cam_samples.append([mx, my])
        self._target_idx += 1
        self._samples_buffer.clear()
        self._stable_since = None
        self._waiting_for_user = True
        self._refresh_ui()

    def _on_start_collect(self):
        if self._target_idx >= len(TARGET_POINTS_NORM):
            return
        self._waiting_for_user = False
        self._samples_buffer.clear()
        self._stable_since = None
        self._refresh_ui()

    def _update_hint(self, extra: str = ""):
        all_done = self._target_idx >= len(TARGET_POINTS_NORM)
        if all_done:
            text = "全部 5 点已采集！请点击「完成校准」。"
        else:
            name = POINT_NAMES[self._target_idx]
            if self._waiting_for_user:
                text = (
                    f"第 {self._target_idx + 1}/{len(TARGET_POINTS_NORM)} 点 — {name}\n"
                    "① 面对摄像头，只伸出一根食指（其他手指握拳）\n"
                    f"② 将食指指尖对准屏幕 {name} 处的蓝色圆圈\n"
                    "③ 点击「开始采集」后保持手指静止 0.5 秒"
                )
            else:
                text = f"请保持一根食指点指手势，对准屏幕 {name} 蓝色圆圈不要移动..."
                if extra:
                    text += f"\n{extra}"
        if text != self._last_hint_text:
            self._hint_label.setText(text)
            self._last_hint_text = text

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(10, 10, 15, 240))

        vr = self.geometry()
        sw, sh = vr.width(), vr.height()
        for i, (nx, ny) in enumerate(TARGET_POINTS_NORM):
            x = int(nx * sw)
            y = int(ny * sh)
            is_current = (i == self._target_idx and not self._done)
            is_collected = i < self._target_idx

            if is_collected:
                p.setPen(QPen(QColor(80, 220, 120), 4))
                p.setBrush(QBrush(QColor(80, 220, 120, 80)))
                p.drawEllipse(QPointF(x, y), 16, 16)
            elif is_current:
                p.setPen(QPen(QColor(80, 170, 255), 4))
                p.setBrush(QBrush(QColor(80, 170, 255, 100)))
                p.drawEllipse(QPointF(x, y), 24, 24)
                p.setBrush(Qt.NoBrush)
                progress = 0.0
                if self._stable_since is not None and not self._waiting_for_user:
                    progress = min(1.0, (time.time() - self._stable_since) / self._stable_duration)
                p.setPen(QPen(QColor(255, 220, 50), 5))
                rect = QRectF(x - 32, y - 32, 64, 64)
                angle = int(-progress * 360 * 16)
                p.drawArc(rect, 90 * 16, angle)
            else:
                p.setPen(QPen(QColor(120, 120, 120, 120), 3))
                p.setBrush(QBrush(QColor(120, 120, 120, 50)))
                p.drawEllipse(QPointF(x, y), 14, 14)

        if (self._current_finger_xy is not None
                and not self._done
                and self._target_idx < len(TARGET_POINTS_NORM)):
            fx, fy = self._current_finger_xy
            screen_fx = int(fx * sw)
            screen_fy = int(fy * sh)
            target = TARGET_POINTS_NORM[self._target_idx]
            tx, ty = int(target[0] * sw), int(target[1] * sh)

            p.setPen(QPen(QColor(80, 255, 140, 160), 2, Qt.DashLine))
            p.drawLine(screen_fx, screen_fy, tx, ty)

            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(80, 255, 140, 180)))
            p.drawEllipse(QPointF(screen_fx, screen_fy), 10, 10)
            p.setBrush(QBrush(QColor(80, 255, 140, 220)))
            p.drawEllipse(QPointF(screen_fx, screen_fy), 4, 4)

        p.end()

    def _finish_calibration(self):
        if len(self._cam_samples) < 4:
            QMessageBox.warning(self, "校准不足", "至少需要 4 个点。")
            return
        vr = self.geometry()
        sw, sh = vr.width(), vr.height()
        screen_points = [(nx * sw, ny * sh) for (nx, ny) in TARGET_POINTS_NORM[:len(self._cam_samples)]]
        cam_points = [(s[0], s[1]) for s in self._cam_samples]

        H = compute_homography(cam_points, screen_points)
        if H is None:
            QMessageBox.critical(self, "校准失败", "无法计算单应矩阵。请重试。")
            return

        center_err = 0.0
        if len(self._cam_samples) >= 5:
            from ..mapping.calibration import validate_center_error
            center_err = validate_center_error(H, (0.5, 0.5), (0.5 * sw, 0.5 * sh))

        self._result = CalibrationStore(
            homography=H,
            screen_size=(sw, sh),
            camera_size=(0, 0),
            center_error=center_err,
        )
        self._timer.stop()
        self._done = True
        self.finished.emit()
        self.close()

    def _on_cancel(self):
        self._timer.stop()
        self.finished.emit()
        self.close()

    def closeEvent(self, event):
        self._timer.stop()
        if not self._done:
            self._result = None
        super().closeEvent(event)

    def get_result(self) -> Optional[CalibrationStore]:
        return self._result