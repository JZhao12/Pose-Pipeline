"""Pose-Pipeline 单物体在线 6-DoF 追踪 PySide6 桌面端。

特性：
- 自适应双视图（主视图：实时 RGB + 3D OBB/坐标轴 + HUD；辅视图：CNOS Mask / 实时 Cutie Mask / 深度伪彩切换）
- 独立物体资产下拉框（assets/objects/）与一键刷新
- 状态机驱动按钮联动，支持分步操作与「Segment & Track」一键启动
- 实时参数调整面板（精修迭代数、KF 尺度、CNOS 阈值、SAM2 稳定性、模板半径）
- 实时遥测与 6D 位姿监控（状态徽章、相机/追踪 FPS、延迟、CNOS 分数、平移 mm、欧拉角 deg、2D BBox）
- 回放调试控制栏（Pause/Resume、Step、Restart、Use Offline Mask）
- 完整生命周期清理（重写 closeEvent 释放 RealSense 与后台线程）
"""
import datetime
import queue
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .backend import OnlinePoseBackend, OnlineState, TrackingTelemetry
from .camera import OfflineReplaySource

MAX_LOG_LINES = 400


class _UISignals(QObject):
    status = Signal(str)
    error = Signal(str)
    telemetry = Signal(object)


def rgb_to_qimage(rgb: np.ndarray) -> QImage:
    """将 H×W×3 uint8 RGB 数组转为独立拥有内存的 QImage。"""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()


_STATE_STYLE = {
    OnlineState.STOPPED: ("STOPPED", "#9aa0a6"),
    OnlineState.IDLE: ("IDLE", "#8ab4f8"),
    OnlineState.LOADING_OBJECT: ("LOADING...", "#fbbc04"),
    OnlineState.READY: ("READY", "#64d8cb"),
    OnlineState.SEGMENTING: ("SEGMENTING...", "#fbbc04"),
    OnlineState.SEGMENTED: ("SEGMENTED", "#00e5ff"),
    OnlineState.REGISTERING: ("REGISTERING...", "#fbbc04"),
    OnlineState.TRACKING: ("TRACKING", "#34a853"),
    OnlineState.ERROR: ("ERROR", "#ea4335"),
}


class OnlineMainWindow(QWidget):
    """单物体在线 6-DoF 位姿追踪主窗口。"""

    def __init__(
        self,
        backend: OnlinePoseBackend,
        *,
        initial_object: str = "",
        auto_init: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.backend = backend
        self._closed = False

        self.setWindowTitle("Pose-Pipeline Online — 6-DoF Pose Estimation & Tracking")
        self.resize(1380, 840)

        self._main_frame_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
        self._aux_frame_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)

        self._signals = _UISignals()
        self._signals.status.connect(self._append_status)
        self._signals.error.connect(self._append_error)
        self._signals.telemetry.connect(self._on_telemetry_ui)

        # 将回调挂载到 backend
        self.backend._on_main_rgb = self._enqueue_main_rgb
        self.backend._on_aux_rgb = self._enqueue_aux_rgb
        self.backend._on_telemetry = self._signals.telemetry.emit
        self.backend._on_status = self._signals.status.emit
        self.backend._on_error = self._signals.error.emit

        self._build_ui()
        self._refresh_objects(select_name=initial_object)
        self._sync_button_states(OnlineState.IDLE)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._drain_frames)
        self._timer.start(16)  # ~60Hz UI 刷新

        # 启动帧源与工作线程
        try:
            self.backend.start()
        except Exception as e:
            self._append_error(f"启动帧源失败：{e}")
            self._sync_button_states(OnlineState.ERROR)
        else:
            self.lbl_source.setText(self.backend.source.source_info)
            if auto_init and self.obj_combo.currentText().strip():
                QTimer.singleShot(150, self.on_initialise)

    # =========================
    # UI 构建
    # =========================
    def _build_ui(self) -> None:
        # ---------- 左侧：主/辅双视图 ----------
        self.video_label = QLabel("Waiting for camera / replay stream...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(480, 320)
        self.video_label.setStyleSheet("background-color: #12161c; color: #c8d0d8; border: 1px solid #2c3440;")

        aux_header = QHBoxLayout()
        aux_header.addWidget(QLabel("Auxiliary View:"))
        self.aux_mode_combo = QComboBox()
        self.aux_mode_combo.addItem("CNOS Segmentation", OnlinePoseBackend.AUX_MODE_CNOS)
        self.aux_mode_combo.addItem("Live Cutie 2D Mask", OnlinePoseBackend.AUX_MODE_CUTIE)
        self.aux_mode_combo.addItem("Depth Colormap (m)", OnlinePoseBackend.AUX_MODE_DEPTH)
        self.aux_mode_combo.currentIndexChanged.connect(self._on_aux_mode_changed)
        aux_header.addWidget(self.aux_mode_combo)
        aux_header.addStretch(1)

        self.aux_label = QLabel("No segmentation yet")
        self.aux_label.setAlignment(Qt.AlignCenter)
        self.aux_label.setMinimumSize(480, 240)
        self.aux_label.setStyleSheet("background-color: #12161c; color: #9aa4b0; border: 1px solid #2c3440;")

        aux_container = QWidget()
        aux_layout = QVBoxLayout(aux_container)
        aux_layout.setContentsMargins(0, 4, 0, 0)
        aux_layout.addLayout(aux_header)
        aux_layout.addWidget(self.aux_label, stretch=1)

        view_splitter = QSplitter(Qt.Vertical)
        view_splitter.addWidget(self.video_label)
        view_splitter.addWidget(aux_container)
        view_splitter.setStretchFactor(0, 3)
        view_splitter.setStretchFactor(1, 2)

        # ---------- 右侧：控制与监控面板（可滚动） ----------
        right_inner = QWidget()
        right_layout = QVBoxLayout(right_inner)
        right_layout.setContentsMargins(4, 0, 4, 0)
        right_layout.setSpacing(8)

        # 1. Source & Playback
        src_box = QGroupBox("Frame Source")
        src_layout = QVBoxLayout(src_box)
        self.lbl_source = QLabel(self.backend.source.source_info)
        self.lbl_source.setWordWrap(True)
        src_layout.addWidget(self.lbl_source)

        self.replay_widget = QWidget()
        replay_row = QHBoxLayout(self.replay_widget)
        replay_row.setContentsMargins(0, 0, 0, 0)
        self.btn_replay_pause = QPushButton("Pause")
        self.btn_replay_step = QPushButton("Step")
        self.btn_replay_restart = QPushButton("Restart")
        self.btn_use_offline_mask = QPushButton("Use Frame-0 Mask")
        self.btn_replay_pause.clicked.connect(self._on_replay_pause_toggle)
        self.btn_replay_step.clicked.connect(self.backend.step_replay)
        self.btn_replay_restart.clicked.connect(self.backend.restart_replay)
        self.btn_use_offline_mask.clicked.connect(lambda: self.backend.use_offline_mask(auto_track=False))
        for b in (
            self.btn_replay_pause,
            self.btn_replay_step,
            self.btn_replay_restart,
            self.btn_use_offline_mask,
        ):
            replay_row.addWidget(b)
        src_layout.addWidget(self.replay_widget)
        self.replay_widget.setVisible(isinstance(self.backend.source, OfflineReplaySource))
        right_layout.addWidget(src_box)

        # 2. Object & Actions
        obj_box = QGroupBox("Object & Workflow")
        obj_vbox = QVBoxLayout(obj_box)

        obj_row = QHBoxLayout()
        obj_row.addWidget(QLabel("Object:"))
        self.obj_combo = QComboBox()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setFixedWidth(72)
        self.btn_refresh.clicked.connect(lambda: self._refresh_objects(self.obj_combo.currentText()))
        obj_row.addWidget(self.obj_combo, stretch=1)
        obj_row.addWidget(self.btn_refresh)
        obj_vbox.addLayout(obj_row)

        self.chk_force_rerender = QCheckBox("Force re-render templates on Initialise")
        obj_vbox.addWidget(self.chk_force_rerender)

        btn_grid = QGridLayout()
        self.btn_init = QPushButton("1. Initialise")
        self.btn_segment = QPushButton("2. Segment")
        self.btn_seg_and_track = QPushButton("Segment && Track")
        self.btn_start_pose = QPushButton("3. Start Pose")
        self.btn_stop_pose = QPushButton("Stop Pose")
        self.btn_quit = QPushButton("Quit")

        self.btn_init.clicked.connect(self.on_initialise)
        self.btn_segment.clicked.connect(self.on_segment)
        self.btn_seg_and_track.clicked.connect(self.on_segment_and_track)
        self.btn_start_pose.clicked.connect(self.on_start_pose)
        self.btn_stop_pose.clicked.connect(self.on_stop_pose)
        self.btn_quit.clicked.connect(self.on_quit)

        btn_grid.addWidget(self.btn_init, 0, 0)
        btn_grid.addWidget(self.btn_segment, 0, 1)
        btn_grid.addWidget(self.btn_seg_and_track, 1, 0, 1, 2)
        btn_grid.addWidget(self.btn_start_pose, 2, 0)
        btn_grid.addWidget(self.btn_stop_pose, 2, 1)
        btn_grid.addWidget(self.btn_quit, 3, 0, 1, 2)
        obj_vbox.addLayout(btn_grid)
        right_layout.addWidget(obj_box)

        # 3. Live Parameters
        param_box = QGroupBox("Live Parameters")
        param_form = QFormLayout(param_box)

        cfg = self.backend.config
        self.spn_est_iter = QSpinBox()
        self.spn_est_iter.setRange(1, 30)
        self.spn_est_iter.setValue(cfg.est_refine_iter)

        self.spn_track_iter = QSpinBox()
        self.spn_track_iter.setRange(1, 15)
        self.spn_track_iter.setValue(cfg.track_refine_iter)

        self.spn_kf_scale = QDoubleSpinBox()
        self.spn_kf_scale.setDecimals(3)
        self.spn_kf_scale.setRange(0.001, 1.000)
        self.spn_kf_scale.setSingleStep(0.01)
        self.spn_kf_scale.setValue(cfg.kf_scale)

        self.spn_conf_thresh = QDoubleSpinBox()
        self.spn_conf_thresh.setDecimals(2)
        self.spn_conf_thresh.setRange(0.05, 0.99)
        self.spn_conf_thresh.setSingleStep(0.05)
        self.spn_conf_thresh.setValue(cfg.conf_threshold)

        self.spn_stab_thresh = QDoubleSpinBox()
        self.spn_stab_thresh.setDecimals(2)
        self.spn_stab_thresh.setRange(0.10, 0.99)
        self.spn_stab_thresh.setSingleStep(0.05)
        self.spn_stab_thresh.setValue(cfg.stability_score_thresh)

        self.spn_tpl_radius = QDoubleSpinBox()
        self.spn_tpl_radius.setDecimals(2)
        self.spn_tpl_radius.setRange(0.15, 2.00)
        self.spn_tpl_radius.setSingleStep(0.05)
        self.spn_tpl_radius.setValue(cfg.template_radius)

        for widget in (
            self.spn_est_iter,
            self.spn_track_iter,
            self.spn_kf_scale,
            self.spn_conf_thresh,
            self.spn_stab_thresh,
            self.spn_tpl_radius,
        ):
            widget.valueChanged.connect(self._on_params_changed)

        param_form.addRow("Est Refine Iter:", self.spn_est_iter)
        param_form.addRow("Track Refine Iter:", self.spn_track_iter)
        param_form.addRow("KF Noise Scale:", self.spn_kf_scale)
        param_form.addRow("CNOS Conf Thresh:", self.spn_conf_thresh)
        param_form.addRow("SAM2 Stability:", self.spn_stab_thresh)
        param_form.addRow("Template Radius (m):", self.spn_tpl_radius)
        right_layout.addWidget(param_box)

        # 4. Live Telemetry & 6D Pose
        tel_box = QGroupBox("Live Status & 6-DoF Pose")
        tel_form = QFormLayout(tel_box)

        self.lbl_state = QLabel("IDLE")
        self.lbl_state.setStyleSheet("font-weight: bold; padding: 2px 6px; border-radius: 3px;")
        self.lbl_fps = QLabel("Cam: 0.0 fps | Track: 0.0 fps (0 ms)")
        self.lbl_frame = QLabel("-")
        self.lbl_cnos = QLabel("-")
        self.lbl_trans = QLabel("X: -   Y: -   Z: -")
        self.lbl_rot = QLabel("R: -   P: -   Y: -")
        self.lbl_bbox = QLabel("[-1, -1, 0, 0]")
        self.lbl_lost = QLabel("0")

        tel_form.addRow("State:", self.lbl_state)
        tel_form.addRow("Throughput:", self.lbl_fps)
        tel_form.addRow("Frame:", self.lbl_frame)
        tel_form.addRow("CNOS Score:", self.lbl_cnos)
        tel_form.addRow("Trans (mm):", self.lbl_trans)
        tel_form.addRow("Rot XYZ (deg):", self.lbl_rot)
        tel_form.addRow("2D BBox:", self.lbl_bbox)
        tel_form.addRow("Lost Streak:", self.lbl_lost)
        right_layout.addWidget(tel_box)

        # 5. Event Log
        log_box = QGroupBox("Log")
        log_layout = QVBoxLayout(log_box)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(140)
        log_layout.addWidget(self.log_text)
        right_layout.addWidget(log_box, stretch=1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setWidget(right_inner)
        right_scroll.setMinimumWidth(360)

        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.addWidget(view_splitter)
        main_splitter.addWidget(right_scroll)
        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 1)

        root_layout = QHBoxLayout(self)
        root_layout.addWidget(main_splitter)

    # =========================
    # 帧推送与刷新
    # =========================
    def _enqueue_main_rgb(self, rgb: np.ndarray) -> None:
        if self._main_frame_q.full():
            try:
                self._main_frame_q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._main_frame_q.put_nowait(rgb)
        except queue.Full:
            pass

    def _enqueue_aux_rgb(self, rgb: np.ndarray) -> None:
        if self._aux_frame_q.full():
            try:
                self._aux_frame_q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._aux_frame_q.put_nowait(rgb)
        except queue.Full:
            pass

    def _drain_frames(self) -> None:
        try:
            rgb = self._main_frame_q.get_nowait()
        except queue.Empty:
            rgb = None
        if rgb is not None:
            pix = QPixmap.fromImage(rgb_to_qimage(rgb)).scaled(
                max(1, self.video_label.width()),
                max(1, self.video_label.height()),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.video_label.setPixmap(pix)

        try:
            aux = self._aux_frame_q.get_nowait()
        except queue.Empty:
            aux = None
        if aux is not None:
            pix = QPixmap.fromImage(rgb_to_qimage(aux)).scaled(
                max(1, self.aux_label.width()),
                max(1, self.aux_label.height()),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.aux_label.setPixmap(pix)

    # =========================
    # UI 交互槽函数
    # =========================
    def _refresh_objects(self, select_name: str = "") -> None:
        objs = self.backend.list_objects()
        self.obj_combo.clear()
        self.obj_combo.addItem("")
        self.obj_combo.addItems(objs)
        if select_name and select_name in objs:
            self.obj_combo.setCurrentText(select_name)
        elif objs and not select_name:
            self.obj_combo.setCurrentIndex(1)
        else:
            self.obj_combo.setCurrentIndex(0)

    def _on_aux_mode_changed(self) -> None:
        mode = self.aux_mode_combo.currentData()
        if mode:
            self.backend.set_aux_mode(mode)

    def _on_params_changed(self) -> None:
        try:
            self.backend.update_config(
                est_refine_iter=int(self.spn_est_iter.value()),
                track_refine_iter=int(self.spn_track_iter.value()),
                kf_scale=float(self.spn_kf_scale.value()),
                conf_threshold=float(self.spn_conf_thresh.value()),
                stability_score_thresh=float(self.spn_stab_thresh.value()),
                template_radius=float(self.spn_tpl_radius.value()),
            )
        except Exception as e:
            self._append_error(f"更新参数失败：{e}")

    def _on_replay_pause_toggle(self) -> None:
        if isinstance(self.backend.source, OfflineReplaySource):
            new_paused = not self.backend.source.is_paused
            self.backend.set_replay_paused(new_paused)
            self.btn_replay_pause.setText("Resume" if new_paused else "Pause")

    def on_initialise(self) -> None:
        obj = self.obj_combo.currentText().strip()
        if not obj:
            self._append_status("请先在下拉框中选择一个物体。")
            return
        self.backend.load_object(obj, force_rerender=self.chk_force_rerender.isChecked())

    def on_segment(self) -> None:
        self.backend.request_segment(auto_track=False)

    def on_segment_and_track(self) -> None:
        self.backend.request_segment(auto_track=True)

    def on_start_pose(self) -> None:
        self.backend.start_pose()

    def on_stop_pose(self) -> None:
        self.backend.stop_pose()

    def on_quit(self) -> None:
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event) -> None:
        if not self._closed:
            self._closed = True
            self._timer.stop()
            self.backend.stop(wait=True)
        super().closeEvent(event)

    # =========================
    # 遥测与日志渲染
    # =========================
    def _sync_button_states(self, state: OnlineState, has_mask: bool = False) -> None:
        busy = state in (
            OnlineState.LOADING_OBJECT,
            OnlineState.SEGMENTING,
            OnlineState.REGISTERING,
        )
        tracking = state == OnlineState.TRACKING
        can_init = (not busy) and (not tracking) and state not in (OnlineState.STOPPED, OnlineState.ERROR)
        can_seg = state in (OnlineState.READY, OnlineState.SEGMENTED)
        can_start = (state == OnlineState.SEGMENTED) and has_mask

        self.obj_combo.setEnabled(can_init)
        self.btn_refresh.setEnabled(can_init)
        self.btn_init.setEnabled(can_init)
        self.btn_segment.setEnabled(can_seg)
        self.btn_seg_and_track.setEnabled(can_seg)
        self.btn_start_pose.setEnabled(can_start)
        self.btn_stop_pose.setEnabled(tracking or state == OnlineState.REGISTERING)
        self.btn_use_offline_mask.setEnabled(
            can_seg and self.backend.source.get_first_frame_mask() is not None
        )

    def _on_telemetry_ui(self, tel: TrackingTelemetry) -> None:
        text, color = _STATE_STYLE.get(tel.state, (tel.state.value.upper(), "#cccccc"))
        if tel.is_tracking_lost:
            text, color = f"LOST ({tel.fail_count})", "#ea4335"
        self.lbl_state.setText(text)
        self.lbl_state.setStyleSheet(
            f"font-weight: bold; color: #111; background-color: {color}; padding: 2px 6px; border-radius: 3px;"
        )

        self.lbl_fps.setText(
            f"Cam: {tel.camera_fps:.1f} fps | Track: {tel.tracking_fps:.1f} fps ({tel.track_latency_ms:.0f} ms)"
        )
        if tel.total_frames > 0:
            self.lbl_frame.setText(f"{tel.frame_index} / {tel.total_frames - 1} ({tel.frame_id})")
        else:
            self.lbl_frame.setText(tel.frame_id or "-")

        if tel.cnos_score is not None:
            ms_txt = f" ({tel.cnos_latency_ms:.0f} ms)" if tel.cnos_latency_ms is not None else ""
            self.lbl_cnos.setText(f"{tel.cnos_score:.3f}{ms_txt}")
        else:
            self.lbl_cnos.setText("-")

        if tel.translation_m is not None and tel.euler_xyz_deg is not None:
            tx, ty, tz = tel.translation_m
            rx, ry, rz = tel.euler_xyz_deg
            self.lbl_trans.setText(f"X: {tx*1000:+.1f}  Y: {ty*1000:+.1f}  Z: {tz*1000:+.1f}")
            self.lbl_rot.setText(f"R: {rx:+.1f}  P: {ry:+.1f}  Y: {rz:+.1f}")
        else:
            self.lbl_trans.setText("X: -   Y: -   Z: -")
            self.lbl_rot.setText("R: -   P: -   Y: -")

        self.lbl_bbox.setText(str(tel.bbox_2d))
        self.lbl_lost.setText(str(tel.fail_count))

        if isinstance(self.backend.source, OfflineReplaySource):
            self.btn_replay_pause.setText("Resume" if tel.paused else "Pause")

        self._sync_button_states(tel.state, has_mask=tel.has_mask)

    def _append_log_line(self, tag: str, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}][{tag}] {msg}")
        doc = self.log_text.document()
        if doc.blockCount() > MAX_LOG_LINES:
            cursor = self.log_text.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(
                cursor.MoveOperation.Down,
                cursor.MoveMode.KeepAnchor,
                doc.blockCount() - MAX_LOG_LINES,
            )
            cursor.removeSelectedText()

    def _append_status(self, msg: str) -> None:
        self._append_log_line("STATUS", msg)

    def _append_error(self, msg: str) -> None:
        self._append_log_line("ERROR", msg)
