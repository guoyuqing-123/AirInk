from __future__ import annotations
import time
import logging
from typing import Optional, Tuple, List

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtGui import QAction, QIcon,QImage,QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QSpinBox, QCheckBox, QComboBox, QTabWidget, QStatusBar,
    QSystemTrayIcon, QMenu, QMessageBox, QGroupBox, QFormLayout, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QApplication, QStyle,
)

from ..config import load_config, save_config, resolve_model_path
from ..system.dpi import set_per_monitor_dpi_v2, get_virtual_screen_rect
from ..system.foreground import matches_profile, get_foreground_process_name
from ..capture.camera import CameraCapture
from ..vision.tracker import HandTracker
from ..vision.gesture_fsm import FSMResult
from ..mapping.cursor_mapper import CursorMapper
from ..mapping.calibration import CalibrationStore
from ..actions.win_input import WinInputExecutor
from ..actions.hotkeys import GlobalHotkeys
from ..modes.mouse_mode import MouseMode
from ..modes.draw_mode import DrawMode
from .overlay_hud import OverlayHUD
from .canvas import CanvasWindow
from .calibration_wizard import CalibrationWizard

logger = logging.getLogger(__name__)


class AppSignals(QObject):
    frame_received = Signal()
    mode_changed = Signal(str)
    paused_changed = Signal(bool)
    fps_updated = Signal(float, float)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AirInk · 隔空绘控")
        self.resize(900, 640)

        set_per_monitor_dpi_v2()

        self.cfg = load_config()
        self.signals = AppSignals()

        # Core components
        self.executor = WinInputExecutor()
        self.mapper = CursorMapper(comfort_zone=self.cfg.get("mapping", {}).get("comfort_zone", 0.75))
        self.camera = CameraCapture(
            index=self.cfg["camera"]["index"],
            width=self.cfg["camera"]["width"],
            height=self.cfg["camera"]["height"],
            fps=self.cfg["camera"]["fps"],
            mirror=self.cfg["camera"]["mirror"],
        )
        self.tracker = HandTracker(
            model_path=resolve_model_path(self.cfg),
            max_hands=self.cfg["tracking"]["max_hands"],
            min_detection_confidence=self.cfg["tracking"]["min_hand_detection_confidence"],
            min_hand_presence_confidence=self.cfg["tracking"]["min_hand_presence_confidence"],
            min_tracking_confidence=self.cfg["tracking"]["min_tracking_confidence"],
        )

        self.mouse_mode = MouseMode(self.cfg, self.mapper, self.executor)
        self.draw_mode = DrawMode(self.cfg, self.mapper, self.executor)
        self._active_mode = self.cfg.get("mode", "mouse")

        vr = get_virtual_screen_rect()
        self.hud: Optional[OverlayHUD] = None
        self.canvas_window: Optional[CanvasWindow] = None
        self._calibration: Optional[CalibrationStore] = None

        self.hotkeys = GlobalHotkeys()

        self._setup_ui()
        self._setup_hotkeys()
        self._setup_tray()

        # Main loop timer
        self._main_timer = QTimer(self)
        self._main_timer.setInterval(33)
        self._main_timer.timeout.connect(self._tick)

        self._last_frame_result: Optional[FSMResult] = None
        self._hand_fps = 0.0
        self._infer_fps = 0.0
        self._infer_count = 0
        self._infer_ts = time.time()

        self._apply_calibration_from_config()

        self._ui_enable_btn.setEnabled(False)
        self._mode_combo.setEnabled(False)

    # ── UI Setup ────────────────────────────────────────────────────────
    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # Top status bar (own)
        top = QHBoxLayout()
        self._status_label = QLabel("● 停止中")
        self._status_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #888;")
        top.addWidget(self._status_label)

        self._gesture_label = QLabel("手势: —")
        top.addWidget(self._gesture_label)

        self._fps_label = QLabel("FPS: —")
        top.addWidget(self._fps_label)

        top.addStretch()

        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["鼠标模式", "绘画模式"])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_combo_changed)
        top.addWidget(self._mode_combo)

        self._ui_enable_btn = QPushButton("启动")
        self._ui_enable_btn.setStyleSheet("padding: 6px 18px; font-size: 14px; font-weight: bold;")
        self._ui_enable_btn.clicked.connect(self._toggle_enable)
        top.addWidget(self._ui_enable_btn)

        self._emergency_btn = QPushButton("急停 ⛔")
        self._emergency_btn.setStyleSheet(
            "padding: 6px 18px; font-size: 14px; color: white; background: #d9534f; font-weight: bold;"
        )
        self._emergency_btn.clicked.connect(self._emergency_stop)
        top.addWidget(self._emergency_btn)

        root.addLayout(top)

        tabs = QTabWidget()
        root.addWidget(tabs)

        tabs.addTab(self._build_overview_tab(), "概览")
        tabs.addTab(self._build_calibration_tab(), "校准")
        tabs.addTab(self._build_gesture_tab(), "手势参数")
        tabs.addTab(self._build_profile_tab(), "模式与Profile")
        tabs.addTab(self._build_camera_tab(), "摄像头与输入")
        tabs.addTab(self._build_diagnostics_tab(), "诊断")

        self.setStatusBar(QStatusBar())

        # Bottom hint
        hint = QLabel("💡 张开手掌 = 立即暂停；Ctrl+Alt+P 暂停；Ctrl+Alt+1/2 切换模式；Ctrl+Alt+Q 急停")
        hint.setStyleSheet("color: #888; padding: 4px;")
        root.addWidget(hint)

    def _build_overview_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        # Mode cards
        cards = QHBoxLayout()
        mouse_card = QGroupBox("🖱 鼠标模式")
        mouse_lay = QVBoxLayout(mouse_card)
        mouse_lay.addWidget(QLabel("· 食指点指移动光标\n· 捏合=单击/拖拽\n· V字保持=右键\n· 双指并拢上下=滚动"))
        cards.addWidget(mouse_card)

        draw_card = QGroupBox("✏ 绘画模式")
        draw_lay = QVBoxLayout(draw_card)
        draw_lay.addWidget(QLabel("· 食指点指=笔尖悬停\n· 捏合=落笔/松开=抬笔\n· 捏合开度=笔压\n· V字保持=右键"))
        cards.addWidget(draw_card)
        lay.addLayout(cards)

        btn_row = QHBoxLayout()
        self._calibrate_btn = QPushButton("🔧 5点校准")
        self._calibrate_btn.clicked.connect(self._run_calibration)
        btn_row.addWidget(self._calibrate_btn)

        open_canvas_btn = QPushButton("🎨 打开自有画板")
        open_canvas_btn.clicked.connect(self._open_canvas)
        btn_row.addWidget(open_canvas_btn)

        test_camera_btn = QPushButton("📷 测试摄像头")
        test_camera_btn.clicked.connect(self._test_camera)
        btn_row.addWidget(test_camera_btn)

        btn_row.addStretch()
        lay.addLayout(btn_row)
        lay.addStretch()
        return w

    def _build_calibration_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        desc = QLabel(
            "5 点校准：在屏幕四角 + 中心用食指点指对齐蓝点，\n"
            "系统记录摄像头归一化坐标与屏幕像素坐标的对应关系。"
        )
        desc.setStyleSheet("color: #aaa;")
        lay.addWidget(desc)

        self._cal_status = QLabel("当前校准：未校准")
        self._cal_status.setStyleSheet("font-weight: bold; color: #d9534f;")
        lay.addWidget(self._cal_status)

        run = QPushButton("开始 5 点校准")
        run.clicked.connect(self._run_calibration)
        lay.addWidget(run)

        reset = QPushButton("清除校准")
        reset.clicked.connect(self._reset_calibration)
        lay.addWidget(reset)

        comfort_row = QHBoxLayout()
        comfort_row.addWidget(QLabel("舒适区(缩小有效摄像头区域以减少手伸出画面):"))
        self._comfort_slider = QSlider(Qt.Horizontal)
        self._comfort_slider.setRange(50, 100)
        self._comfort_slider.setValue(int(self.cfg.get("mapping", {}).get("comfort_zone", 0.75) * 100))
        self._comfort_slider.valueChanged.connect(self._on_comfort_changed)
        comfort_row.addWidget(self._comfort_slider)
        lay.addLayout(comfort_row)
        lay.addStretch()
        return w

    def _build_gesture_tab(self) -> QWidget:
        w = QWidget()
        lay = QFormLayout(w)
        g = self.cfg.get("gestures", {})

        def make_double(v, lo, hi, step=0.01):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setValue(v)
            return sb

        self._pinch_enter_sb = make_double(g.get("pinch_enter", 0.30), 0.1, 0.6, 0.01)
        self._pinch_exit_sb = make_double(g.get("pinch_exit", 0.45), 0.2, 0.7, 0.01)
        self._click_ms_sb = QSpinBox(); self._click_ms_sb.setRange(80, 500); self._click_ms_sb.setValue(g.get("click_max_ms", 220))
        self._click_px_sb = QSpinBox(); self._click_px_sb.setRange(2, 20); self._click_px_sb.setValue(g.get("click_max_px", 6))
        self._drag_hold_sb = QSpinBox(); self._drag_hold_sb.setRange(100, 600); self._drag_hold_sb.setValue(g.get("drag_hold_ms", 220))
        self._double_click_sb = QSpinBox(); self._double_click_sb.setRange(200, 800); self._double_click_sb.setValue(g.get("double_click_ms", 350))
        self._right_hold_sb = QSpinBox(); self._right_hold_sb.setRange(150, 800); self._right_hold_sb.setValue(g.get("right_click_hold_ms", 350))
        self._scroll_gain_sb = QSpinBox(); self._scroll_gain_sb.setRange(100, 1200); self._scroll_gain_sb.setValue(g.get("scroll_gain", 400))
        self._cooldown_sb = QSpinBox(); self._cooldown_sb.setRange(50, 400); self._cooldown_sb.setValue(g.get("cooldown_ms", 150))
        self._palm_pause_sb = QSpinBox(); self._palm_pause_sb.setRange(50, 400); self._palm_pause_sb.setValue(g.get("palm_pause_ms", 150))

        lay.addRow("捏合进入阈值 (小=难触发):", self._pinch_enter_sb)
        lay.addRow("捏合退出阈值 (滞回):", self._pinch_exit_sb)
        lay.addRow("单击最长时长 ms:", self._click_ms_sb)
        lay.addRow("单击最大位移 px:", self._click_px_sb)
        lay.addRow("拖拽保持 ms:", self._drag_hold_sb)
        lay.addRow("双击间隔 ms:", self._double_click_sb)
        lay.addRow("V字右键保持 ms:", self._right_hold_sb)
        lay.addRow("滚轮增益:", self._scroll_gain_sb)
        lay.addRow("冷却时间 ms:", self._cooldown_sb)
        lay.addRow("手掌暂停 ms:", self._palm_pause_sb)

        return w

    def _build_profile_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        self._auto_profile_chk = QCheckBox("按前景应用自动切换模式")
        self._auto_profile_chk.setChecked(self.cfg.get("auto_profile", True))
        lay.addWidget(self._auto_profile_chk)

        list_box = QGroupBox("当前配置的 Profile")
        list_lay = QVBoxLayout(list_box)
        self._profile_list = QListWidget()
        for name, profile in self.cfg.get("profiles", {}).items():
            item = QListWidgetItem(
                f"{name}: {profile.get('mode', 'mouse')} @ {', '.join(profile.get('match_process', []))}"
            )
            self._profile_list.addItem(item)
        list_lay.addWidget(self._profile_list)
        lay.addWidget(list_box)

        lay.addStretch()
        return w

    def _build_camera_tab(self) -> QWidget:
        w = QWidget()
        lay = QFormLayout(w)
        c = self.cfg.get("camera", {})
        t = self.cfg.get("tracking", {})

        self._cam_index_sb = QSpinBox(); self._cam_index_sb.setRange(0, 5); self._cam_index_sb.setValue(c.get("index", 0))
        self._cam_width_sb = QSpinBox(); self._cam_width_sb.setRange(320, 1920); self._cam_width_sb.setValue(c.get("width", 1280))
        self._cam_height_sb = QSpinBox(); self._cam_height_sb.setRange(240, 1080); self._cam_height_sb.setValue(c.get("height", 720))
        self._cam_fps_sb = QSpinBox(); self._cam_fps_sb.setRange(15, 60); self._cam_fps_sb.setValue(c.get("fps", 30))
        self._mirror_chk = QCheckBox(); self._mirror_chk.setChecked(c.get("mirror", True))
        self._smooth_combo = QComboBox(); self._smooth_combo.addItems(["off", "ema", "one_euro"])
        self._smooth_combo.setCurrentText(self.cfg.get("mapping", {}).get("smoothing", "one_euro"))

        lay.addRow("摄像头索引:", self._cam_index_sb)
        lay.addRow("宽度:", self._cam_width_sb)
        lay.addRow("高度:", self._cam_height_sb)
        lay.addRow("FPS:", self._cam_fps_sb)
        lay.addRow("镜像显示:", self._mirror_chk)
        lay.addRow("平滑算法:", self._smooth_combo)

        return w

    def _build_diagnostics_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self._diag_label = QLabel("等待运行...")
        self._diag_label.setStyleSheet("font-family: Consolas; padding: 10px; background: #1a1a1a; color: #ddd;")
        self._diag_label.setWordWrap(True)
        lay.addWidget(self._diag_label)
        lay.addStretch()
        return w

    # ── Hotkeys ────────────────────────────────────────────────────────
    def _setup_hotkeys(self):
        hot = self.cfg.get("hotkeys", {})

        def on_pause(): self._toggle_enable()
        def on_mouse(): self._switch_mode("mouse")
        def on_draw(): self._switch_mode("draw")
        def on_emergency(): self._emergency_stop()

        self.hotkeys.register("pause", hot.get("pause", "Ctrl+Alt+P"), on_pause)
        self.hotkeys.register("mouse", hot.get("mouse", "Ctrl+Alt+1"), on_mouse)
        self.hotkeys.register("draw", hot.get("draw", "Ctrl+Alt+2"), on_draw)
        self.hotkeys.register("emergency", hot.get("emergency", "Ctrl+Alt+Q"), on_emergency)

    # ── Tray ────────────────────────────────────────────────────────────
    def _setup_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self._tray = QSystemTrayIcon(self)
        menu = QMenu()
        a_show = QAction("显示主窗口", self); a_show.triggered.connect(self.show); menu.addAction(a_show)
        a_pause = QAction("暂停/启用", self); a_pause.triggered.connect(self._toggle_enable); menu.addAction(a_pause)
        menu.addSeparator()
        a_mouse = QAction("鼠标模式", self); a_mouse.triggered.connect(lambda: self._switch_mode("mouse")); menu.addAction(a_mouse)
        a_draw = QAction("绘画模式", self); a_draw.triggered.connect(lambda: self._switch_mode("draw")); menu.addAction(a_draw)
        menu.addSeparator()
        a_exit = QAction("退出", self); a_exit.triggered.connect(self._shutdown); menu.addAction(a_exit)
        self._tray.setContextMenu(menu)
        self._tray.setIcon(self.style().standardIcon(QStyle.SP_ComputerIcon))
        self._tray.setToolTip("AirInk 隔空绘控")
        self._tray.show()

    # ── Lifecycle ──────────────────────────────────────────────────────
    def _toggle_enable(self):
        if self._main_timer.isActive():
            self._stop()
        else:
            self._start()

    def _start(self):
        if not self.camera.start():
            QMessageBox.critical(self, "摄像头", "无法打开摄像头。检查索引或权限。")
            return
        if not self.tracker.initialize():
            QMessageBox.critical(self, "MediaPipe", "HandLandmarker 初始化失败。请确认 models/hand_landmarker.task 存在。")
            self.camera.stop()
            return
        self.executor.start()
        vr = get_virtual_screen_rect()
        opacity = self.cfg.get("ui", {}).get("hud_opacity", 0.85)
        self.hud = OverlayHUD(vr, self._active_mode, opacity)
        self.hud.show()

        self._main_timer.start()
        self.mouse_mode.set_paused(False)
        self.draw_mode.set_paused(False)
        self._status_label.setText("● 运行中")
        self._status_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
        self._ui_enable_btn.setText("暂停")
        self._ui_enable_btn.setEnabled(True)
        self._calibrate_btn.setEnabled(False)
        self._mode_combo.setEnabled(True)

    def _stop(self):
        self._main_timer.stop()
        if self.hud:
            self.hud.close()
            self.hud = None
        self.mouse_mode.set_paused(True)
        self.draw_mode.set_paused(True)
        self.executor.stop()
        self.tracker.close()
        self.camera.stop()
        self._status_label.setText("● 已暂停")
        self._status_label.setStyleSheet("color: #ff9800; font-weight: bold;")
        self._ui_enable_btn.setText("启动")
        self._calibrate_btn.setEnabled(True)

    def _emergency_stop(self):
        self.executor.set_emergency(True)
        self._status_label.setText("⛔ 急停中 — 需手动恢复")
        self._status_label.setStyleSheet("color: #d9534f; font-weight: bold; background: rgba(217,83,79,0.2);")
        if self.hud:
            self.hud.set_paused(True)
        QMessageBox.warning(self, "急停", "输入注入已急停。请关闭此提示后点击「启动」恢复。")

    def _shutdown(self):
        self._stop()
        self.hotkeys.stop()
        self.close()

    def closeEvent(self, event):
        self._stop()
        self.hotkeys.stop()
        super().closeEvent(event)

    # ── Mode switching ──────────────────────────────────────────────────
    def _switch_mode(self, mode: str):
        self._active_mode = mode
        self.mouse_mode.set_mode(mode)
        self.draw_mode.set_mode(mode)
        self.cfg["mode"] = mode
        if self.hud:
            self.hud.set_mode(mode)
        idx = 0 if mode == "mouse" else 1
        self._mode_combo.blockSignals(True)
        self._mode_combo.setCurrentIndex(idx)
        self._mode_combo.blockSignals(False)
        save_config(self.cfg)
        self._status_label.setText(f"● 运行中 · {'鼠标' if mode == 'mouse' else '绘画'}模式")

    def _on_mode_combo_changed(self, idx: int):
        self._switch_mode("mouse" if idx == 0 else "draw")

    # ── Calibration ──────────────────────────────────────────────────────
    def _run_calibration(self):
        from PySide6.QtCore import QEventLoop

        was_running = self._main_timer.isActive()
        if was_running:
            self._main_timer.stop()
            self.executor.stop()
            self.mouse_mode.set_paused(True)
            self.draw_mode.set_paused(True)
            if self.hud:
                self.hud.close()
                self.hud = None
        else:
            if not self.camera.start():
                QMessageBox.critical(self, "摄像头", "无法打开摄像头。")
                return
            if not self.tracker.initialize():
                QMessageBox.critical(self, "MediaPipe",
                                     "HandLandmarker 初始化失败。请确认 models/hand_landmarker.task 存在。")
                self.camera.stop()
                return

        vr = get_virtual_screen_rect()
        wizard = CalibrationWizard(vr, self._calib_get_frame)
        loop = QEventLoop()
        wizard.finished.connect(loop.quit)
        wizard.showFullScreen()
        loop.exec()

        if was_running:
            self._start()
        else:
            self.tracker.close()
            self.camera.stop()
            self._status_label.setText("● 已暂停")
            self._status_label.setStyleSheet("color: #ff9800; font-weight: bold;")
            self._ui_enable_btn.setText("启动")
            self._ui_enable_btn.setEnabled(True)
            self._calibrate_btn.setEnabled(True)
            self._mode_combo.setEnabled(True)

        result = wizard.get_result()
        if result:
            self._calibration = result
            self.mapper.set_calibration(result)
            self.cfg["calibration"] = result.to_dict()
            save_config(self.cfg)
            self._apply_calibration_status()
            if was_running:
                QMessageBox.information(self, "校准完成",
                                        f"校准成功！中心误差: {result.center_error:.1f}px")
            else:
                QMessageBox.information(self, "校准完成",
                                        f"校准成功！中心误差: {result.center_error:.1f}px\n"
                                        "点击主界面的「启动」开始使用 AirInk。")

    def _calib_get_frame(self):
        frame, ts = self.camera.get_frame()
        if frame is None:
            return None, 0
        ts_ms = int(ts * 1000)
        hands = self.tracker.detect(frame, ts_ms)
        return hands, ts

    def _apply_calibration_from_config(self):
        cal_data = self.cfg.get("calibration")
        if cal_data:
            try:
                self._calibration = CalibrationStore.from_dict(cal_data)
                self.mapper.set_calibration(self._calibration)
                self._apply_calibration_status()
            except Exception as e:
                logger.warning("Failed to load stored calibration: %s", e)
        else:
            self._apply_calibration_status()

    def _apply_calibration_status(self):
        if self._calibration:
            self._cal_status.setText(
                f"当前校准：已校准 · 中心误差 {self._calibration.center_error:.1f}px"
            )
            self._cal_status.setStyleSheet("font-weight: bold; color: #4CAF50;")
        else:
            self._cal_status.setText("当前校准：未校准（使用默认映射）")
            self._cal_status.setStyleSheet("font-weight: bold; color: #ff9800;")

    def _reset_calibration(self):
        self._calibration = None
        self.cfg.pop("calibration", None)
        save_config(self.cfg)
        self._apply_calibration_status()

    def _on_comfort_changed(self, v: int):
        self.cfg.setdefault("mapping", {})["comfort_zone"] = v / 100.0
        self.mapper._comfort_zone = v / 100.0

    # ── Canvas ───────────────────────────────────────────────────────────
    def _open_canvas(self):
        if self.canvas_window is None:
            self.canvas_window = CanvasWindow(self)
            self.draw_mode.set_local_canvas(self.canvas_window.canvas)
        self.canvas_window.show()
        self.canvas_window.raise_()

    # ── Camera test ─────────────────────────────────────────────────────
    def _test_camera(self):
        from PySide6.QtGui import QImage, QPixmap
        import cv2

        win = QWidget(self)
        win.setWindowTitle("摄像头预览 (点击关闭)")
        win.resize(720, 480)
        label = QLabel(win)
        label.setAlignment(Qt.AlignCenter)
        lay = QVBoxLayout(win)
        lay.addWidget(label)
        win.show()

        cam = CameraCapture(mirror=self.cfg["camera"]["mirror"])
        if not cam.start():
            cam.stop()
            win.close()
            QMessageBox.warning(self, "摄像头", "无法打开摄像头")
            return

        tmr = QTimer()
        tmr.timeout.connect(lambda: self._update_cam_preview(label, cam))
        tmr.start(33)

        win.destroyed.connect(lambda: (tmr.stop(), cam.stop()))
        win.mousePressEvent = lambda e: win.close()

    def _update_cam_preview(self, label: QLabel, cam: CameraCapture):
        import cv2
        frame, _ts = cam.get_frame()
        if frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(img).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # ── Main tick ──────────────────────────────────────────────────────
    def _tick(self):
        frame, ts = self.camera.get_frame()
        if frame is None:
            return
        ts_ms = int(ts * 1000)
        hands = self.tracker.detect(frame, ts_ms)
        self._hand_fps = self.camera.measured_fps
        self._infer_fps = self.tracker.infer_fps

        mode_handler = self.mouse_mode if self._active_mode == "mouse" else self.draw_mode
        cam_size = (self.cfg["camera"]["width"], self.cfg["camera"]["height"])
        result = mode_handler.tick(hands, time.time(), cam_size)
        self._last_frame_result = result

        cursor_pos = result.last_cursor_pos
        if self.hud:
            self.hud.update_result(result, cursor_pos)

        # Foreground profile auto-switch
        if self._auto_profile_chk.isChecked():
            pname = get_foreground_process_name()
            matched = matches_profile(pname, self.cfg.get("profiles", {}))
            if matched:
                prof = self.cfg["profiles"][matched]
                target_mode = prof.get("mode", self._active_mode)
                if target_mode != self._active_mode:
                    self._switch_mode(target_mode)
                    if self.hud:
                        self.hud.set_mode_hint(f"Profile: {matched}")

        self._update_ui_labels()

    def _update_ui_labels(self):
        if not self._last_frame_result:
            return
        r = self._last_frame_result
        self._gesture_label.setText(f"手势: {r.gesture_name}  状态: {r.current_state}")
        self._fps_label.setText(
            f"摄像头 {self._hand_fps:.1f} FPS | 推理 {self._infer_fps:.1f} FPS"
        )
        self._diag_label.setText(
            f"当前模式: {self._active_mode}\n"
            f"摄像头 FPS: {self._hand_fps:.1f}\n"
            f"推理 FPS: {self._infer_fps:.1f}\n"
            f"手势状态: {r.current_state} ({r.gesture_name})\n"
            f"右键进度: {r.right_click_progress:.0%}\n"
            f"笔压: {r.pen_pressure:.2f}\n"
            f"追踪器初始化: {self.tracker.infer_fps > 0}"
        )

    def save_current_gesture_settings(self):
        self.cfg["gestures"].update({
            "pinch_enter": self._pinch_enter_sb.value(),
            "pinch_exit": self._pinch_exit_sb.value(),
            "click_max_ms": self._click_ms_sb.value(),
            "click_max_px": self._click_px_sb.value(),
            "drag_hold_ms": self._drag_hold_sb.value(),
            "double_click_ms": self._double_click_sb.value(),
            "right_click_hold_ms": self._right_hold_sb.value(),
            "scroll_gain": self._scroll_gain_sb.value(),
            "cooldown_ms": self._cooldown_sb.value(),
            "palm_pause_ms": self._palm_pause_sb.value(),
        })
        save_config(self.cfg)