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
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
try:
    import cv2  # noqa: F401 - 确保原生图像库在 PySide6/Qt 之前加载
except Exception:
    pass

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .backend import OnlinePoseBackend, OnlineState, TrackingTelemetry
from .camera import OfflineReplaySource
from .preview3d import OnboardingPreview3DWidget
from .theme import (
    DARK_ENGINEERING_QSS,
    GuardedComboBox,
    GuardedDoubleSpinBox,
    GuardedSpinBox,
    _ensure_py_none_refcount_floor,
    _py_incref,
    set_button_variant,
)

MAX_LOG_LINES = 400


class _SignalSlot:
    """纯 Python 信号槽，规避 PySide6 6.12 Signal.emit 在高频/销毁时的堆损坏。"""

    def __init__(self) -> None:
        self._slots: List[Callable[..., Any]] = []

    def connect(self, fn: Callable[..., Any]) -> None:
        if fn not in self._slots:
            self._slots.append(fn)

    def disconnect(self, fn: Optional[Callable[..., Any]] = None) -> None:
        if fn is None:
            self._slots.clear()
        else:
            self._slots = [cb for cb in self._slots if cb != fn]

    def emit(self, *args: Any) -> None:
        for cb in list(self._slots):
            cb(*args)


class _UISignals:
    def __init__(self) -> None:
        self.status = _SignalSlot()
        self.error = _SignalSlot()
        self.telemetry = _SignalSlot()


def rgb_to_qimage(rgb: np.ndarray) -> QImage:
    """将 H×W×3 uint8 RGB 数组转为独立拥有内存的 QImage。"""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def _qimage_to_scaled_pixmap(
    qimg: QImage,
    target_w: int,
    target_h: int,
    *,
    smooth: bool = False,
) -> QPixmap:
    """先缩放 QImage 再转 QPixmap，避免 X11 下 QPixmap↔QImage 二次往返软件缩放。"""
    tw = max(1, int(target_w))
    th = max(1, int(target_h))
    if qimg.width() == tw and qimg.height() == th:
        return QPixmap.fromImage(qimg)
    mode = Qt.SmoothTransformation if smooth else Qt.FastTransformation
    return QPixmap.fromImage(qimg.scaled(tw, th, Qt.KeepAspectRatio, mode))


class _AspectRatioContainer(QFrame):
    """无布局管理器的固定纵横比容器，使视频标签按有效画面比例紧凑居中显示。"""

    def __init__(
        self,
        aspect_ratio: float = 4.0 / 3.0,
        parent: Optional[QWidget] = None,
        on_resized: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self._aspect_ratio = max(0.25, float(aspect_ratio))
        self._child: Optional[QWidget] = None
        self._on_resized = on_resized
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_child(self, child: QWidget) -> None:
        self._child = child
        if child.parentWidget() is not self:
            child.setParent(self)
        self._fit_child()

    def set_aspect_ratio(self, w: int, h: int) -> None:
        if w <= 0 or h <= 0:
            return
        ratio = max(0.25, float(w) / float(h))
        if abs(ratio - self._aspect_ratio) > 0.02:
            self._aspect_ratio = ratio
            self._fit_child()

    def _fit_child(self) -> None:
        if self._child is None:
            return
        cr = self.contentsRect()
        avail_w = max(1, cr.width())
        avail_h = max(1, cr.height())
        if avail_w / float(avail_h) > self._aspect_ratio:
            ch = avail_h
            cw = max(1, int(round(ch * self._aspect_ratio)))
        else:
            cw = avail_w
            ch = max(1, int(round(cw / self._aspect_ratio)))
        x = cr.x() + (avail_w - cw) // 2
        y = cr.y() + (avail_h - ch) // 2
        self._child.setGeometry(x, y, cw, ch)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_child()
        if self._on_resized is not None:
            self._on_resized()


class _InteractiveVideoLabel(QLabel):
    """支持 KeepAspectRatio 坐标反映射与 model-free 2D BBox/Points 交互提示的视频视图。"""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.bbox_selected = _SignalSlot()
        self.points_changed = _SignalSlot()
        self._raw_img_size: Optional[Tuple[int, int]] = None  # (H, W)
        self._prompt_enabled: bool = False
        self._can_prompt_fn: Optional[Callable[[], bool]] = None
        self._prompt_mode: str = "points"  # "points" | "bbox"
        self._dragging: bool = False
        self._drag_start_img: Optional[Tuple[float, float]] = None
        self._drag_curr_img: Optional[Tuple[float, float]] = None
        self._bbox_xyxy: Optional[Tuple[float, float, float, float]] = None
        self._points: List[Tuple[float, float, int]] = []  # (x, y, label: 1=fg, 0=bg)

    def set_raw_image_size(self, h: int, w: int) -> None:
        self._raw_img_size = (int(h), int(w))

    def set_prompt_enabled(self, enabled: bool) -> None:
        b = bool(enabled)
        if self._prompt_enabled == b:
            return
        self._prompt_enabled = b
        if not b:
            self._dragging = False
        self.update()

    def set_prompt_mode(self, mode: str) -> None:
        if mode not in ("bbox", "points"):
            raise ValueError(f"不支持的交互提示模式：{mode}")
        self._prompt_mode = mode
        self._dragging = False
        self.update()

    def clear_prompt(self) -> None:
        self._dragging = False
        self._drag_start_img = None
        self._drag_curr_img = None
        self._bbox_xyxy = None
        self._points.clear()
        self.update()

    @property
    def current_bbox_xyxy(self) -> Optional[Tuple[float, float, float, float]]:
        return self._bbox_xyxy

    @property
    def current_points(self) -> List[Tuple[float, float, int]]:
        return list(self._points)

    def widget_to_image_xy(
        self, wx: float, wy: float, *, clamp: bool = False
    ) -> Optional[Tuple[float, float]]:
        """将 QLabel 控件坐标映射回原始 RGB 帧像素坐标（精确扣除 KeepAspectRatio 黑边）。"""
        pix = self.pixmap()
        if pix is None or pix.isNull() or self._raw_img_size is None:
            return None
        img_h, img_w = self._raw_img_size
        pix_w, pix_h = pix.width(), pix.height()
        if img_h <= 0 or img_w <= 0 or pix_w <= 0 or pix_h <= 0:
            return None

        off_x = (self.width() - pix_w) * 0.5
        off_y = (self.height() - pix_h) * 0.5
        rel_x = float(wx) - off_x
        rel_y = float(wy) - off_y
        if not clamp and (rel_x < 0.0 or rel_x > pix_w or rel_y < 0.0 or rel_y > pix_h):
            return None

        rel_x = max(0.0, min(float(pix_w), rel_x))
        rel_y = max(0.0, min(float(pix_h), rel_y))
        ix = rel_x * (img_w / float(pix_w))
        iy = rel_y * (img_h / float(pix_h))
        ix = max(0.0, min(float(img_w - 1), ix))
        iy = max(0.0, min(float(img_h - 1), iy))
        return (ix, iy)

    def image_to_widget_xy(self, ix: float, iy: float) -> Optional[Tuple[float, float]]:
        pix = self.pixmap()
        if pix is None or pix.isNull() or self._raw_img_size is None:
            return None
        img_h, img_w = self._raw_img_size
        pix_w, pix_h = pix.width(), pix.height()
        if img_h <= 0 or img_w <= 0 or pix_w <= 0 or pix_h <= 0:
            return None
        off_x = (self.width() - pix_w) * 0.5
        off_y = (self.height() - pix_h) * 0.5
        wx = off_x + float(ix) * (pix_w / float(img_w))
        wy = off_y + float(iy) * (pix_h / float(img_h))
        return (wx, wy)

    def mousePressEvent(self, event) -> None:
        if not self._prompt_enabled and self._can_prompt_fn is not None and self._can_prompt_fn():
            self.set_prompt_enabled(True)
        if not self._prompt_enabled:
            super().mousePressEvent(event)
            return
        pos = event.position() if hasattr(event, "position") else event.pos()
        pt = self.widget_to_image_xy(pos.x(), pos.y(), clamp=False)
        if pt is None:
            super().mousePressEvent(event)
            return

        if self._prompt_mode == "bbox" and event.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_start_img = pt
            self._drag_curr_img = pt
            self.update()
            event.accept()
            return

        if self._prompt_mode == "points" and event.button() in (Qt.LeftButton, Qt.RightButton):
            label = 1 if event.button() == Qt.LeftButton else 0
            self._points.append((pt[0], pt[1], label))
            self.update()
            self.points_changed.emit(list(self._points))
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._prompt_enabled and self._dragging and self._prompt_mode == "bbox":
            pos = event.position() if hasattr(event, "position") else event.pos()
            pt = self.widget_to_image_xy(pos.x(), pos.y(), clamp=True)
            if pt is not None:
                self._drag_curr_img = pt
                self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (
            self._prompt_enabled
            and self._dragging
            and self._prompt_mode == "bbox"
            and event.button() == Qt.LeftButton
        ):
            pos = event.position() if hasattr(event, "position") else event.pos()
            pt = self.widget_to_image_xy(pos.x(), pos.y(), clamp=True) or self._drag_curr_img
            self._dragging = False
            if self._drag_start_img is not None and pt is not None:
                x1, y1 = min(self._drag_start_img[0], pt[0]), min(self._drag_start_img[1], pt[1])
                x2, y2 = max(self._drag_start_img[0], pt[0]), max(self._drag_start_img[1], pt[1])
                if (x2 - x1) >= 4.0 and (y2 - y1) >= 4.0:
                    self._bbox_xyxy = (x1, y1, x2, y2)
                    self.update()
                    self.bbox_selected.emit(x1, y1, x2, y2)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        try:
            super().paintEvent(event)
            if not self._prompt_enabled:
                return
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing, True)

            box = None
            if self._dragging and self._drag_start_img is not None and self._drag_curr_img is not None:
                box = (
                    min(self._drag_start_img[0], self._drag_curr_img[0]),
                    min(self._drag_start_img[1], self._drag_curr_img[1]),
                    max(self._drag_start_img[0], self._drag_curr_img[0]),
                    max(self._drag_start_img[1], self._drag_curr_img[1]),
                )
            elif self._bbox_xyxy is not None:
                box = self._bbox_xyxy

            if box is not None and self._prompt_mode == "bbox":
                tl = self.image_to_widget_xy(box[0], box[1])
                br = self.image_to_widget_xy(box[2], box[3])
                if tl is not None and br is not None:
                    pen = QPen(QColor(0, 230, 255), 2, Qt.DashLine if self._dragging else Qt.SolidLine)
                    painter.setPen(pen)
                    painter.drawRect(QRectF(QPointF(tl[0], tl[1]), QPointF(br[0], br[1])))

            if self._prompt_mode == "points":
                for ix, iy, lbl in self._points:
                    wpt = self.image_to_widget_xy(ix, iy)
                    if wpt is None:
                        continue
                    color = QColor(50, 230, 90) if lbl == 1 else QColor(240, 70, 70)
                    painter.setPen(QPen(QColor(255, 255, 255), 2))
                    painter.setBrush(color)
                    painter.drawEllipse(QPointF(wpt[0], wpt[1]), 5.0, 5.0)

            painter.end()
        finally:
            _ensure_py_none_refcount_floor()


_STATE_STYLE = {
    OnlineState.STOPPED: ("STOPPED", "#9aa0a6"),
    OnlineState.IDLE: ("IDLE", "#8ab4f8"),
    OnlineState.LOADING_OBJECT: ("LOADING...", "#fbbc04"),
    OnlineState.READY: ("READY", "#64d8cb"),
    OnlineState.SEGMENTING: ("SEGMENTING...", "#fbbc04"),
    OnlineState.SEGMENTED: ("SEGMENTED", "#00e5ff"),
    OnlineState.ONBOARDING: ("ONBOARDING", "#26c6da"),
    OnlineState.RECONSTRUCTING: ("RECONSTRUCTING...", "#fbbc04"),
    OnlineState.RECONSTRUCTED: ("RECONSTRUCTED", "#a78bfa"),
    OnlineState.REGISTERING: ("REGISTERING...", "#fbbc04"),
    OnlineState.TRACKING: ("TRACKING", "#34a853"),
    OnlineState.ERROR: ("ERROR", "#ea4335"),
}


class OnlineMainWindow(QWidget):
    """单物体在线 6-DoF 位姿追踪主窗口（支持 model-based 与 model-free 双模式）。"""

    def __init__(
        self,
        backend: OnlinePoseBackend,
        *,
        initial_object: str = "",
        initial_objects: Optional[List[str]] = None,
        auto_init: bool = False,
        initial_mode: Optional[str] = None,
        initial_prompt: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.backend = backend
        self._closed = False
        self._initial_objects: List[str] = [
            str(x).strip() for x in (initial_objects or []) if str(x).strip()
        ]
        self._initial_prompt = initial_prompt
        self._has_first_mask: bool = False
        self._last_main_qimage: Optional[QImage] = None
        self._last_aux_qimage: Optional[QImage] = None
        self._last_mode_synced: Optional[str] = None
        self._last_state_badge: Optional[Tuple[str, str]] = None
        self._last_text_cache: Dict[str, str] = {}
        self._last_btn_states: Dict[str, bool] = {}
        self._last_onboarding_auto_collect: bool = False
        self._last_onboarding_style: Optional[str] = None
        self._last_synced_onboard_target: int = 0
        self._saved_multiview_onboard_frames: Optional[int] = None
        self._last_ui_state: OnlineState = OnlineState.IDLE
        self._drain_ticks: int = 0
        self._py_none_floor: Optional[int] = None
        self._pending_wait_timeout_s: float = 15.0
        self._pending_prompt_deadline: Optional[float] = None
        self._pending_prompt_timer_active: bool = False
        self._pending_onboard_deadline: Optional[float] = None
        self._pending_onboard_timer_active: bool = False

        self.setObjectName("OnlineMainWindow")
        self.setWindowTitle("Pose-Pipeline Online — 6-DoF Pose Estimation & Tracking")
        self.resize(1380, 860)

        self._q_lock = threading.Lock()
        self._main_frame_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
        self._aux_frame_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=1)
        self._telemetry_q: "queue.Queue[TrackingTelemetry]" = queue.Queue(maxsize=1)
        self._status_q: "queue.Queue[str]" = queue.Queue(maxsize=2048)
        self._error_q: "queue.Queue[str]" = queue.Queue(maxsize=2048)

        self._signals = _UISignals()
        self._signals.status.connect(self._append_status)
        self._signals.error.connect(self._append_error)
        self._signals.telemetry.connect(self._on_telemetry_ui)

        if initial_mode is not None and initial_mode != self.backend.mode:
            self.backend.set_mode(initial_mode)

        self._build_ui()
        self.setStyleSheet(DARK_ENGINEERING_QSS)

        # Space 快捷键：ONBOARDING 期间非文本输入焦点时手动采集一帧
        self._space_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._space_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._space_shortcut.setEnabled(False)
        self._space_shortcut.activated.connect(self._on_space_capture_shortcut)
        self._focus_signal_connected = False
        app = QApplication.instance()
        if app is not None:
            app.focusChanged.connect(self._on_app_focus_changed)
            self._focus_signal_connected = True

        self._refresh_objects(select_name=initial_object)
        self._sync_mode_ui(self.backend.mode)
        self._clear_aux_display()
        self._sync_button_states(
            OnlineState.IDLE,
            has_mask=False,
            mode=self.backend.mode,
            has_reconstructed_mesh=False,
            has_onboarding_frames=False,
        )

        # 所有 UI 控件构建就绪后再挂载纯 Python 队列回调适配器，避免后台线程直接 emit Qt 信号
        self.backend._on_main_rgb = self._enqueue_main_rgb
        self.backend._on_aux_rgb = self._enqueue_aux_rgb
        self.backend._on_telemetry = self._enqueue_telemetry
        self.backend._on_status = self._enqueue_status
        self.backend._on_error = self._enqueue_error

        _ensure_py_none_refcount_floor()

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
            self._has_first_mask = self.backend.source.get_first_frame_mask() is not None
            self.lbl_source.setText(self.backend.source.source_info)
            self._sync_button_states(
                self.backend.state,
                has_mask=False,
                mode=self.backend.mode,
                has_reconstructed_mesh=False,
            )
            if self.backend.mode == "model-based" and auto_init and self.obj_combo.currentText().strip():
                QTimer.singleShot(150, lambda: (not self._closed) and self.on_initialise())
            elif self.backend.mode == "model-free" and self._initial_prompt is not None:
                QTimer.singleShot(150, lambda: (not self._closed) and self._apply_initial_prompt())

    # =========================
    # UI 构建
    # =========================
    def _build_ui(self) -> None:
        # ---------- 左侧：上方 4:3 RGB 主视图 + 下方 [Auxiliary View | 3D Preview] ----------
        self.video_frame = _AspectRatioContainer(4.0 / 3.0, on_resized=self._rescale_cached_main)
        self.video_frame.setMinimumSize(260, 195)
        self.video_label = _InteractiveVideoLabel(
            "Waiting for camera / replay stream...", parent=self.video_frame
        )
        self.video_label.setObjectName("video_label")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet(
            "background-color: #0f141b; color: #c8d0d8; border: 1px solid #263040;"
        )
        self.video_label.bbox_selected.connect(self._on_video_bbox_selected)
        self.video_label.points_changed.connect(self._on_video_points_changed)
        self.video_label._can_prompt_fn = self._can_mf_prompt_now
        self.video_frame.set_child(self.video_label)

        aux_header = QHBoxLayout()
        aux_header.setContentsMargins(0, 0, 0, 0)
        aux_header.setSpacing(6)
        aux_header.addWidget(QLabel("Auxiliary View:"))
        self.aux_mode_combo = GuardedComboBox()
        self.aux_mode_combo.addItem("CNOS Segmentation", OnlinePoseBackend.AUX_MODE_CNOS)
        self.aux_mode_combo.addItem("Live Cutie 2D Mask", OnlinePoseBackend.AUX_MODE_CUTIE)
        self.aux_mode_combo.addItem("Depth Colormap (m)", OnlinePoseBackend.AUX_MODE_DEPTH)
        self.aux_mode_combo.currentIndexChanged.connect(self._on_aux_mode_changed)
        aux_header.addWidget(self.aux_mode_combo)
        aux_header.addStretch(1)

        self.aux_frame = _AspectRatioContainer(4.0 / 3.0, on_resized=self._rescale_cached_aux)
        self.aux_frame.setMinimumSize(180, 135)
        self.aux_label = QLabel("No segmentation yet", parent=self.aux_frame)
        self.aux_label.setObjectName("aux_label")
        self.aux_label.setAlignment(Qt.AlignCenter)
        self.aux_label.setStyleSheet(
            "background-color: #0f141b; color: #94a3b8; border: 1px solid #263040;"
        )
        self.aux_frame.set_child(self.aux_label)

        aux_container = QWidget()
        aux_layout = QVBoxLayout(aux_container)
        aux_layout.setContentsMargins(0, 0, 0, 0)
        aux_layout.setSpacing(4)
        aux_layout.addLayout(aux_header)
        aux_layout.addWidget(self.aux_frame, stretch=1)

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(4)
        preview_header = QHBoxLayout()
        preview_header.setContentsMargins(0, 0, 0, 0)
        preview_header.setSpacing(6)
        preview_header.addWidget(QLabel("3D Reconstruction Preview"))
        preview_header.addStretch(1)
        self.btn_reset_3d = QPushButton("Reset View")
        self.btn_reset_3d.setObjectName("btn_reset_3d")
        preview_header.addWidget(self.btn_reset_3d)
        self.preview_3d = OnboardingPreview3DWidget()
        self.btn_reset_3d.clicked.connect(self.preview_3d.reset_view)
        preview_layout.addLayout(preview_header)
        preview_layout.addWidget(self.preview_3d, stretch=1)

        bottom_views = QSplitter(Qt.Horizontal)
        bottom_views.addWidget(aux_container)
        bottom_views.addWidget(preview_panel)
        bottom_views.setStretchFactor(0, 1)
        bottom_views.setStretchFactor(1, 1)
        bottom_views.setSizes([410, 410])

        view_splitter = QSplitter(Qt.Vertical)
        view_splitter.addWidget(self.video_frame)
        view_splitter.addWidget(bottom_views)
        view_splitter.setStretchFactor(0, 2)
        view_splitter.setStretchFactor(1, 1)
        view_splitter.setSizes([540, 280])

        # ---------- 右侧：紧凑控制与遥测（可滚动） + 底部常驻 Log ----------
        right_inner = QWidget()
        right_layout = QVBoxLayout(right_inner)
        right_layout.setContentsMargins(2, 0, 4, 0)
        right_layout.setSpacing(3)

        # 1. Source & Playback
        src_box = QGroupBox("Frame Source")
        src_layout = QVBoxLayout(src_box)
        src_layout.setContentsMargins(5, 4, 5, 3)
        src_layout.setSpacing(2)
        self.lbl_source = QLabel(self.backend.source.source_info)
        self.lbl_source.setWordWrap(True)
        src_layout.addWidget(self.lbl_source)

        self.replay_widget = QWidget()
        replay_row = QHBoxLayout(self.replay_widget)
        replay_row.setContentsMargins(0, 0, 0, 0)
        replay_row.setSpacing(4)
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

        # 2. Mode & Object / Workflow
        obj_box = QGroupBox("Mode, Object && Workflow")
        obj_vbox = QVBoxLayout(obj_box)
        obj_vbox.setContentsMargins(5, 4, 5, 3)
        obj_vbox.setSpacing(2)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(QLabel("Pipeline Mode:"))
        self.mode_combo = GuardedComboBox()
        self.mode_combo.addItem("Model-Based (CAD)", "model-based")
        self.mode_combo.addItem("Model-Free (SAM2 + NOM)", "model-free")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_combo_changed)
        mode_row.addWidget(self.mode_combo, stretch=1)
        obj_vbox.addLayout(mode_row)

        self.mb_controls_widget = QWidget()
        mb_vbox = QVBoxLayout(self.mb_controls_widget)
        mb_vbox.setContentsMargins(0, 0, 0, 0)
        mb_vbox.setSpacing(3)

        obj_row = QHBoxLayout()
        obj_row.setSpacing(4)
        obj_row.addWidget(QLabel("Object:"))
        self.obj_combo = GuardedComboBox()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setFixedWidth(72)
        self.btn_refresh.clicked.connect(lambda: self._refresh_objects(self.obj_combo.currentText()))
        obj_row.addWidget(self.obj_combo, stretch=1)
        obj_row.addWidget(self.btn_refresh)
        mb_vbox.addLayout(obj_row)

        self.chk_force_rerender = QCheckBox("Force re-render templates on Initialise")
        mb_vbox.addWidget(self.chk_force_rerender)

        # Phase 2 在线多物体勾选面板（默认折叠，保持单物体 UI 紧凑且 100% 兼容现有单测）
        self.chk_multi_object = QCheckBox("Multi-Object Tracking (check 2+ CAD models)")
        self.chk_multi_object.setObjectName("chk_multi_object")
        self.chk_multi_object.setChecked(len(self._initial_objects) > 1)
        self.chk_multi_object.toggled.connect(self._on_multi_object_toggled)
        mb_vbox.addWidget(self.chk_multi_object)

        self.multi_obj_list = QListWidget()
        self.multi_obj_list.setObjectName("multi_obj_list")
        self.multi_obj_list.setMaximumHeight(78)
        self.multi_obj_list.setVisible(self.chk_multi_object.isChecked())
        mb_vbox.addWidget(self.multi_obj_list)

        btn_grid = QGridLayout()
        btn_grid.setSpacing(3)
        self.btn_init = QPushButton("1. Initialise")
        self.btn_segment = QPushButton("2. Segment")
        self.btn_seg_and_track = QPushButton("Segment && Track")
        self.btn_start_pose = QPushButton("3. Start Pose")
        set_button_variant(self.btn_init, "primary")
        set_button_variant(self.btn_seg_and_track, "success")
        set_button_variant(self.btn_start_pose, "primary")

        self.btn_init.clicked.connect(self.on_initialise)
        self.btn_segment.clicked.connect(self.on_segment)
        self.btn_seg_and_track.clicked.connect(self.on_segment_and_track)
        self.btn_start_pose.clicked.connect(self.on_start_pose)

        btn_grid.addWidget(self.btn_init, 0, 0)
        btn_grid.addWidget(self.btn_segment, 0, 1)
        btn_grid.addWidget(self.btn_seg_and_track, 1, 0)
        btn_grid.addWidget(self.btn_start_pose, 1, 1)
        mb_vbox.addLayout(btn_grid)
        obj_vbox.addWidget(self.mb_controls_widget)

        # Model-Free Interactive Prompt & Onboarding Group
        self.mf_group = QGroupBox("Model-Free Prompt && Onboarding")
        mf_vbox = QVBoxLayout(self.mf_group)
        mf_vbox.setContentsMargins(6, 5, 6, 4)
        mf_vbox.setSpacing(3)

        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(4)
        prompt_row.addWidget(QLabel("Prompt:"))
        self.prompt_mode_combo = GuardedComboBox()
        self.prompt_mode_combo.addItem("FG/BG Points (L/R Click)", "points")
        self.prompt_mode_combo.addItem("2D BBox (Drag)", "bbox")
        self.prompt_mode_combo.currentIndexChanged.connect(self._on_prompt_mode_changed)
        self.btn_mf_segment = QPushButton("1. Segment")
        self.btn_mf_segment.setObjectName("btn_mf_segment")
        self.btn_mf_segment.setToolTip("Run SAM2 segmentation with current prompt")
        self.btn_mf_clear_prompt = QPushButton("Clear")
        self.btn_mf_clear_prompt.setObjectName("btn_mf_clear_prompt")
        set_button_variant(self.btn_mf_segment, "primary")
        self.btn_mf_segment.clicked.connect(self.on_mf_segment_prompt)
        self.btn_mf_clear_prompt.clicked.connect(self.on_mf_clear_prompt)
        prompt_row.addWidget(self.prompt_mode_combo, stretch=1)
        prompt_row.addWidget(self.btn_mf_segment)
        prompt_row.addWidget(self.btn_mf_clear_prompt)
        mf_vbox.addLayout(prompt_row)

        recon_row = QHBoxLayout()
        recon_row.setSpacing(4)
        recon_row.addWidget(QLabel("Recon:"))
        self.recon_method_combo = GuardedComboBox()
        self.recon_method_combo.setObjectName("recon_method_combo")
        self.recon_method_combo.addItem("Auto (SAM 3D Hybrid / 2DGS)", "auto")
        self.recon_method_combo.addItem("2DGS (gsplat + UV)", "2dgs")
        self.recon_method_combo.addItem("TSDF + nvdiffrast", "tsdf_nvdiffrast")
        self.recon_method_combo.addItem("SAM 3D Objects (1-View)", "sam3d")
        self.recon_method_combo.addItem("SAM 3D Hybrid (Multi-View)", "sam3d_hybrid")
        self.recon_method_combo.addItem("BundleSDF (Legacy)", "bundlesdf")
        init_rm_idx = self.recon_method_combo.findData(
            str(getattr(self.backend.config, "recon_method", "auto"))
        )
        if init_rm_idx >= 0:
            self.recon_method_combo.setCurrentIndex(init_rm_idx)
        self.recon_method_combo.currentIndexChanged.connect(self._on_recon_method_changed)
        recon_row.addWidget(self.recon_method_combo, stretch=1)
        mf_vbox.addLayout(recon_row)

        mf_onb_btns = QGridLayout()
        mf_onb_btns.setHorizontalSpacing(3)
        mf_onb_btns.setVerticalSpacing(3)
        self.btn_mf_start_onboard = QPushButton("2. Start Onboarding")
        self.btn_mf_start_onboard.setObjectName("btn_mf_start_onboard")
        self.btn_mf_pause_auto = QPushButton("Pause Auto")
        self.btn_mf_pause_auto.setObjectName("btn_mf_pause_auto")
        self.btn_mf_pause_auto.setToolTip("Pause or resume motion-gated auto frame capture")
        self.btn_mf_collect_frame = QPushButton("Capture Frame")
        self.btn_mf_collect_frame.setObjectName("btn_mf_collect_frame")
        self.btn_mf_collect_frame.setToolTip("Capture current view manually (Space)")

        self.btn_mf_finish_recon = QPushButton("3. Finish && Reconstruct")
        self.btn_mf_finish_recon.setObjectName("btn_mf_finish_recon")
        self.btn_mf_cancel_onboard = QPushButton("Cancel Onboarding")
        self.btn_mf_cancel_onboard.setObjectName("btn_mf_cancel_onboard")
        self.btn_mf_cancel_onboard.setToolTip("Abort onboarding and return to SEGMENTED")
        self.btn_mf_cancel_recon = QPushButton("Cancel Recon")
        self.btn_mf_cancel_recon.setObjectName("btn_mf_cancel_recon")
        self.btn_mf_cancel_recon.setToolTip("Cancel running 3D reconstruction safely and keep frames")

        self.btn_mf_start_track = QPushButton("Start Tracking")
        self.btn_mf_start_track.setObjectName("btn_mf_start_track")
        self.btn_mf_start_track.setToolTip("Confirm reconstructed 3D mesh and start 6-DoF tracking")
        self.btn_mf_re_reconstruct = QPushButton("Re-Reconstruct")
        self.btn_mf_re_reconstruct.setObjectName("btn_mf_re_reconstruct")
        self.btn_mf_re_reconstruct.setToolTip("Re-run NOM reconstruction on kept frames with current Live Parameters")
        self.btn_mf_add_views = QPushButton("Add More Views")
        self.btn_mf_add_views.setObjectName("btn_mf_add_views")
        self.btn_mf_add_views.setToolTip("Keep captured views and return to ONBOARDING to collect more angles")

        set_button_variant(self.btn_mf_start_onboard, "primary")
        set_button_variant(self.btn_mf_finish_recon, "success")
        set_button_variant(self.btn_mf_cancel_recon, "danger")
        set_button_variant(self.btn_mf_start_track, "success")
        set_button_variant(self.btn_mf_re_reconstruct, "primary")

        self.btn_mf_start_onboard.clicked.connect(self.on_mf_start_onboarding)
        self.btn_mf_pause_auto.clicked.connect(self.on_mf_toggle_auto_collect)
        self.btn_mf_collect_frame.clicked.connect(self.on_mf_collect_frame)
        self.btn_mf_finish_recon.clicked.connect(self.on_mf_finish_reconstruct)
        self.btn_mf_cancel_onboard.clicked.connect(self.on_mf_cancel_onboarding)
        self.btn_mf_cancel_recon.clicked.connect(self.on_mf_cancel_reconstruction)
        self.btn_mf_start_track.clicked.connect(self.on_mf_start_tracking)
        self.btn_mf_re_reconstruct.clicked.connect(self.on_mf_re_reconstruct)
        self.btn_mf_add_views.clicked.connect(self.on_mf_add_more_views)

        mf_onb_btns.addWidget(self.btn_mf_start_onboard, 0, 0)
        mf_onb_btns.addWidget(self.btn_mf_pause_auto, 0, 1)
        mf_onb_btns.addWidget(self.btn_mf_collect_frame, 0, 2)
        mf_onb_btns.addWidget(self.btn_mf_finish_recon, 1, 0)
        mf_onb_btns.addWidget(self.btn_mf_cancel_onboard, 1, 1)
        mf_onb_btns.addWidget(self.btn_mf_cancel_recon, 1, 2)
        mf_onb_btns.addWidget(self.btn_mf_start_track, 2, 0)
        mf_onb_btns.addWidget(self.btn_mf_re_reconstruct, 2, 1)
        mf_onb_btns.addWidget(self.btn_mf_add_views, 2, 2)
        mf_onb_btns.setColumnStretch(0, 1)
        mf_onb_btns.setColumnStretch(1, 1)
        mf_onb_btns.setColumnStretch(2, 1)
        mf_vbox.addLayout(mf_onb_btns)

        self.lbl_onboarding = QLabel("Prompt: click video (FG/BG) or drag box, then Segment")
        self.lbl_onboarding.setObjectName("lbl_onboarding")
        self.lbl_onboarding.setWordWrap(True)
        mf_vbox.addWidget(self.lbl_onboarding)

        self.pb_onb_coverage = QProgressBar()
        self.pb_onb_coverage.setObjectName("pb_onb_coverage")
        self.pb_onb_coverage.setRange(0, 100)
        self.pb_onb_coverage.setValue(0)
        self.pb_onb_coverage.setFixedHeight(12)
        self.pb_onb_coverage.setStyleSheet(
            "QProgressBar { font-size: 9px; text-align: center; border-radius: 3px; "
            "background: #1e293b; border: 1px solid #334155; color: #e2e8f0; padding: 0px; margin: 0px; } "
            "QProgressBar::chunk { background: #38bdf8; border-radius: 2px; }"
        )
        self.pb_onb_coverage.setFormat("360° Coverage: %p% (0/12)")
        self.pb_onb_coverage.setToolTip(
            "Estimated 360° azimuth view coverage across 12 sectors during onboarding (target >= 75%)"
        )
        mf_vbox.addWidget(self.pb_onb_coverage)

        cad_row = QHBoxLayout()
        cad_row.setSpacing(4)
        self.edt_cad_name = QLineEdit()
        self.edt_cad_name.setObjectName("edt_cad_name")
        self.edt_cad_name.setPlaceholderText("CAD name (e.g. my_object)")
        self.txt_cad_name = self.edt_cad_name
        self.chk_cad_overwrite = QCheckBox("Overwrite")
        self.chk_cad_overwrite.setObjectName("chk_cad_overwrite")
        self.btn_save_cad = QPushButton("Save CAD")
        self.btn_save_cad.setObjectName("btn_save_cad")
        set_button_variant(self.btn_save_cad, "primary")
        self.btn_save_cad.clicked.connect(self.on_mf_save_cad)
        self.btn_save_add_multi = QPushButton("Save && Add Multi")
        self.btn_save_add_multi.setObjectName("btn_save_add_multi")
        self.btn_save_add_multi.setToolTip(
            "Save CAD mesh, switch to Model-Based, and append to multi-object tracking pool"
        )
        set_button_variant(self.btn_save_add_multi, "success")
        self.btn_save_add_multi.clicked.connect(self.on_mf_save_and_add_multi)
        cad_row.addWidget(self.edt_cad_name, stretch=1)
        cad_row.addWidget(self.chk_cad_overwrite)
        cad_row.addWidget(self.btn_save_cad)
        cad_row.addWidget(self.btn_save_add_multi)
        mf_vbox.addLayout(cad_row)

        obj_vbox.addWidget(self.mf_group)

        # Shared Stop / Reset / Quit Controls
        common_row = QHBoxLayout()
        common_row.setSpacing(4)
        self.btn_stop_pose = QPushButton("Stop Pose")
        self.btn_mf_reset_segment = QPushButton("Reset to Segment")
        self.btn_mf_reset_segment.setObjectName("btn_mf_reset_segment")
        self.btn_mf_reset_segment.setToolTip(
            "Reset model-free session back to initial segmentation (clears masks, frames, and mesh)"
        )
        self.btn_quit = QPushButton("Quit")
        set_button_variant(self.btn_stop_pose, "danger")
        set_button_variant(self.btn_mf_reset_segment, "danger")
        self.btn_stop_pose.clicked.connect(self.on_stop_pose)
        self.btn_mf_reset_segment.clicked.connect(self.on_mf_reset_to_segment)
        self.btn_quit.clicked.connect(self.on_quit)
        common_row.addWidget(self.btn_stop_pose)
        common_row.addWidget(self.btn_mf_reset_segment)
        common_row.addWidget(self.btn_quit)
        obj_vbox.addLayout(common_row)

        right_layout.addWidget(obj_box)

        # 3. Live Parameters（5×2 双列紧凑布局 + 滚轮防误触）
        param_box = QGroupBox("Live Parameters")
        param_grid = QGridLayout(param_box)
        param_grid.setContentsMargins(6, 5, 6, 4)
        param_grid.setHorizontalSpacing(6)
        param_grid.setVerticalSpacing(2)

        cfg = self.backend.config
        self.spn_est_iter = GuardedSpinBox()
        self.spn_est_iter.setRange(1, 30)
        self.spn_est_iter.setValue(cfg.est_refine_iter)

        self.spn_track_iter = GuardedSpinBox()
        self.spn_track_iter.setRange(1, 15)
        self.spn_track_iter.setValue(cfg.track_refine_iter)

        self.spn_kf_scale = GuardedDoubleSpinBox()
        self.spn_kf_scale.setDecimals(3)
        self.spn_kf_scale.setRange(0.001, 1.000)
        self.spn_kf_scale.setSingleStep(0.01)
        self.spn_kf_scale.setValue(cfg.kf_scale)

        self.spn_conf_thresh = GuardedDoubleSpinBox()
        self.spn_conf_thresh.setDecimals(2)
        self.spn_conf_thresh.setRange(0.05, 0.99)
        self.spn_conf_thresh.setSingleStep(0.05)
        self.spn_conf_thresh.setValue(cfg.conf_threshold)

        self.spn_stab_thresh = GuardedDoubleSpinBox()
        self.spn_stab_thresh.setDecimals(2)
        self.spn_stab_thresh.setRange(0.10, 0.99)
        self.spn_stab_thresh.setSingleStep(0.05)
        self.spn_stab_thresh.setValue(cfg.stability_score_thresh)

        self.spn_tpl_radius = GuardedDoubleSpinBox()
        self.spn_tpl_radius.setDecimals(2)
        self.spn_tpl_radius.setRange(0.15, 2.00)
        self.spn_tpl_radius.setSingleStep(0.05)
        self.spn_tpl_radius.setValue(cfg.template_radius)

        min_onb_frames = (
            1
            if (str(cfg.recon_method) == "sam3d" or bool(cfg.allow_single_view))
            else 2
        )
        self.spn_onboard_frames = GuardedSpinBox()
        self.spn_onboard_frames.setObjectName("spn_onboard_frames")
        self.spn_onboard_frames.setRange(min_onb_frames, 300)
        self.spn_onboard_frames.setValue(int(cfg.onboarding_max_frames))

        self.spn_nom_keyframes = GuardedSpinBox()
        self.spn_nom_keyframes.setObjectName("spn_nom_keyframes")
        self.spn_nom_keyframes.setRange(8, 80)
        self.spn_nom_keyframes.setValue(int(cfg.onboarding_num_keyframes))

        self.spn_nom_steps = GuardedSpinBox()
        self.spn_nom_steps.setObjectName("spn_nom_steps")
        self.spn_nom_steps.setRange(50, 2000)
        self.spn_nom_steps.setSingleStep(25)
        self.spn_nom_steps.setValue(int(cfg.nom_steps))

        self.spn_mesh_res = GuardedDoubleSpinBox()
        self.spn_mesh_res.setObjectName("spn_mesh_res")
        self.spn_mesh_res.setDecimals(1)
        self.spn_mesh_res.setRange(1.0, 15.0)
        self.spn_mesh_res.setSingleStep(0.5)
        self.spn_mesh_res.setValue(round(float(cfg.mesh_resolution) * 1000.0, 2))
        self._sync_recon_method_controls()

        # Guarded*SpinBox / GuardedComboBox 构造期已内置 WheelGuardFilter，无需重复挂载
        for widget in (
            self.spn_est_iter,
            self.spn_track_iter,
            self.spn_kf_scale,
            self.spn_conf_thresh,
            self.spn_stab_thresh,
            self.spn_tpl_radius,
            self.spn_onboard_frames,
            self.spn_nom_keyframes,
            self.spn_nom_steps,
            self.spn_mesh_res,
        ):
            widget.valueChanged.connect(self._on_params_changed)

        param_items = (
            ("Est Iter:", self.spn_est_iter, "Track Iter:", self.spn_track_iter),
            ("KF Scale:", self.spn_kf_scale, "CNOS Thresh:", self.spn_conf_thresh),
            ("SAM2 Stab:", self.spn_stab_thresh, "Tpl Radius (m):", self.spn_tpl_radius),
            ("Onb Frames:", self.spn_onboard_frames, "NOM Keyframes:", self.spn_nom_keyframes),
            ("NOM Steps:", self.spn_nom_steps, "Mesh Res (mm):", self.spn_mesh_res),
        )
        for row_idx, (l1, w1, l2, w2) in enumerate(param_items):
            param_grid.addWidget(QLabel(l1), row_idx, 0)
            param_grid.addWidget(w1, row_idx, 1)
            param_grid.addWidget(QLabel(l2), row_idx, 2)
            param_grid.addWidget(w2, row_idx, 3)
        param_grid.setColumnStretch(1, 1)
        param_grid.setColumnStretch(3, 1)
        right_layout.addWidget(param_box)

        # 4. Live Telemetry & 6D Pose（紧凑网格）
        tel_box = QGroupBox("Live Status && 6-DoF Pose")
        tel_grid = QGridLayout(tel_box)
        tel_grid.setContentsMargins(5, 4, 5, 3)
        tel_grid.setHorizontalSpacing(6)
        tel_grid.setVerticalSpacing(2)

        self.lbl_state = QLabel("IDLE")
        self.lbl_state.setStyleSheet("font-weight: bold; padding: 2px 6px; border-radius: 3px;")
        self.lbl_fps = QLabel("Cam: 0.0 fps | Track: 0.0 fps (0 ms)")
        self.lbl_frame = QLabel("-")
        self.lbl_cnos = QLabel("-")
        self.lbl_trans = QLabel("X: -   Y: -   Z: -")
        self.lbl_rot = QLabel("R: -   P: -   Y: -")
        self.lbl_bbox = QLabel("[-1, -1, 0, 0]")
        self.lbl_lost = QLabel("0")

        tel_grid.addWidget(QLabel("State:"), 0, 0)
        tel_grid.addWidget(self.lbl_state, 0, 1)
        tel_grid.addWidget(QLabel("Lost:"), 0, 2)
        tel_grid.addWidget(self.lbl_lost, 0, 3)

        tel_grid.addWidget(QLabel("Rate:"), 1, 0)
        tel_grid.addWidget(self.lbl_fps, 1, 1, 1, 3)

        tel_grid.addWidget(QLabel("Frame:"), 2, 0)
        tel_grid.addWidget(self.lbl_frame, 2, 1)
        tel_grid.addWidget(QLabel("CNOS:"), 2, 2)
        tel_grid.addWidget(self.lbl_cnos, 2, 3)

        tel_grid.addWidget(QLabel("Trans (mm):"), 3, 0)
        tel_grid.addWidget(self.lbl_trans, 3, 1, 1, 3)

        tel_grid.addWidget(QLabel("Rot (deg):"), 4, 0)
        tel_grid.addWidget(self.lbl_rot, 4, 1, 1, 3)

        tel_grid.addWidget(QLabel("2D BBox:"), 5, 0)
        tel_grid.addWidget(self.lbl_bbox, 5, 1, 1, 3)
        tel_grid.setColumnStretch(1, 2)
        tel_grid.setColumnStretch(3, 1)
        right_layout.addWidget(tel_box)
        right_layout.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setWidget(right_inner)

        # 5. Event Log（固定在 right_scroll 外部底部，默认窗口下无需滚动直接可见）
        log_box = QGroupBox("Log")
        log_layout = QVBoxLayout(log_box)
        log_layout.setContentsMargins(5, 4, 5, 3)
        log_layout.setSpacing(2)
        self.log_text = QTextEdit()
        self.log_text.setObjectName("log_text")
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(140)
        self.log_text.setMaximumHeight(142)
        self.log_text.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        log_layout.addWidget(self.log_text)

        right_column = QWidget()
        right_column.setMinimumWidth(440)
        right_col_layout = QVBoxLayout(right_column)
        right_col_layout.setContentsMargins(0, 0, 0, 0)
        right_col_layout.setSpacing(4)
        right_col_layout.addWidget(right_scroll, stretch=1)
        right_col_layout.addWidget(log_box, stretch=0)

        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.addWidget(view_splitter)
        main_splitter.addWidget(right_column)
        main_splitter.setStretchFactor(0, 3)
        main_splitter.setStretchFactor(1, 2)
        main_splitter.setSizes([830, 530])

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.addWidget(main_splitter)

    # =========================
    # 帧与遥测队列推送/消费（纯 Python 入队 -> GUI 线程消费）
    # =========================
    def _enqueue_main_rgb(self, rgb: np.ndarray) -> None:
        if self._closed:
            return
        with self._q_lock:
            if self._main_frame_q.full():
                try:
                    self._main_frame_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._main_frame_q.put_nowait(rgb)
            except queue.Full:
                pass

    def _enqueue_aux_rgb(self, rgb: Optional[np.ndarray]) -> None:
        if self._closed:
            return
        with self._q_lock:
            if self._aux_frame_q.full():
                try:
                    self._aux_frame_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._aux_frame_q.put_nowait(rgb)
            except queue.Full:
                pass

    def _enqueue_telemetry(self, tel: TrackingTelemetry) -> None:
        if self._closed:
            return
        with self._q_lock:
            if self._telemetry_q.full():
                try:
                    self._telemetry_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._telemetry_q.put_nowait(tel)
            except queue.Full:
                pass

    @staticmethod
    def _enqueue_fifo_drop_oldest(q: "queue.Queue[str]", msg: str) -> None:
        try:
            q.put_nowait(msg)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def _enqueue_status(self, msg: str) -> None:
        if self._closed:
            return
        self._enqueue_fifo_drop_oldest(self._status_q, msg)

    def _enqueue_error(self, msg: str) -> None:
        if self._closed:
            return
        self._enqueue_fifo_drop_oldest(self._error_q, msg)

    def _aux_placeholder_text(
        self,
        aux_mode: Optional[str] = None,
        pipeline_mode: Optional[str] = None,
    ) -> str:
        amode = aux_mode if aux_mode is not None else self.aux_mode_combo.currentData()
        pmode = pipeline_mode if pipeline_mode is not None else self.backend.mode
        if amode == OnlinePoseBackend.AUX_MODE_CUTIE:
            return "Waiting for Live Cutie 2D Mask..."
        if amode == OnlinePoseBackend.AUX_MODE_DEPTH:
            return "Waiting for Depth Stream..."
        if pmode == "model-free":
            return "Waiting for Initial Segmentation (SAM2)..."
        return "Waiting for Initial Segmentation..."

    def _clear_aux_display(self) -> None:
        self._last_aux_qimage = None
        self.aux_label.clear()
        self.aux_label.setText(self._aux_placeholder_text())

    def _drain_aux_queue_discard(self) -> None:
        while True:
            try:
                self._aux_frame_q.get_nowait()
            except queue.Empty:
                break

    def _drain_aux_once(self) -> None:
        got_aux = False
        aux: Optional[np.ndarray] = None
        try:
            aux = self._aux_frame_q.get_nowait()
            got_aux = True
        except queue.Empty:
            pass
        if not got_aux:
            return
        if aux is None:
            self._clear_aux_display()
            return
        self.aux_frame.set_aspect_ratio(aux.shape[1], aux.shape[0])
        qimg_aux = rgb_to_qimage(aux)
        self._last_aux_qimage = qimg_aux
        pix = _qimage_to_scaled_pixmap(
            qimg_aux,
            self.aux_label.width(),
            self.aux_label.height(),
            smooth=False,
        )
        self.aux_label.setPixmap(pix)

    def _rescale_cached_main(self) -> None:
        if self._last_main_qimage is None or self._closed:
            return
        pix = _qimage_to_scaled_pixmap(
            self._last_main_qimage,
            self.video_label.width(),
            self.video_label.height(),
            smooth=True,
        )
        self.video_label.setPixmap(pix)

    def _rescale_cached_aux(self) -> None:
        if self._last_aux_qimage is None or self._closed:
            return
        pix = _qimage_to_scaled_pixmap(
            self._last_aux_qimage,
            self.aux_label.width(),
            self.aux_label.height(),
            smooth=True,
        )
        self.aux_label.setPixmap(pix)

    def _drain_frames(self) -> None:
        if self._closed:
            return

        try:
            rgb = self._main_frame_q.get_nowait()
        except queue.Empty:
            rgb = None
        if rgb is not None:
            self.video_frame.set_aspect_ratio(rgb.shape[1], rgb.shape[0])
            self.video_label.set_raw_image_size(rgb.shape[0], rgb.shape[1])
            qimg = rgb_to_qimage(rgb)
            self._last_main_qimage = qimg
            pix = _qimage_to_scaled_pixmap(
                qimg,
                self.video_label.width(),
                self.video_label.height(),
                smooth=False,
            )
            self.video_label.setPixmap(pix)

        self._drain_aux_once()

        try:
            tel = self._telemetry_q.get_nowait()
        except queue.Empty:
            tel = None
        if tel is not None:
            self._signals.telemetry.emit(tel)

        for _ in range(128):
            try:
                msg = self._status_q.get_nowait()
            except queue.Empty:
                break
            self._signals.status.emit(msg)

        for _ in range(128):
            try:
                err = self._error_q.get_nowait()
            except queue.Empty:
                break
            self._signals.error.emit(err)

        self._drain_ticks += 1
        if self._py_none_floor is None or self._drain_ticks <= 5:
            self._py_none_floor = max(
                self._py_none_floor or 50_000,
                sys.getrefcount(None) - 10,
            )
        floor = self._py_none_floor
        _ensure_py_none_refcount_floor(floor=floor, target=floor + 30)

    # =========================
    # UI 交互槽函数
    # =========================
    def _is_text_input_focused(self) -> bool:
        fw = QApplication.focusWidget()
        if fw is None:
            return False
        if isinstance(fw, (QLineEdit, QTextEdit, QAbstractSpinBox)):
            return True
        if isinstance(fw.parentWidget(), QAbstractSpinBox):
            return True
        return False

    def _can_space_capture(self) -> bool:
        return (
            not self._closed
            and self.backend.mode == "model-free"
            and self._last_ui_state == OnlineState.ONBOARDING
            and not self._is_text_input_focused()
        )

    def _sync_space_shortcut(self) -> None:
        if hasattr(self, "_space_shortcut"):
            self._space_shortcut.setEnabled(self._can_space_capture())

    def _on_app_focus_changed(self, _old, _new) -> None:
        if not self._closed:
            self._sync_space_shortcut()

    def _on_space_capture_shortcut(self) -> None:
        if self._can_space_capture():
            self.on_mf_collect_frame()

    def keyPressEvent(self, event) -> None:
        if (
            event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
            and self._can_space_capture()
        ):
            self.on_mf_collect_frame()
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_multi_object_toggled(self, checked: bool) -> None:
        self.multi_obj_list.setVisible(bool(checked))

    def _get_checked_multi_objects(self) -> List[str]:
        selected: List[str] = []
        for idx in range(self.multi_obj_list.count()):
            item = self.multi_obj_list.item(idx)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                txt = item.text().strip()
                if txt and txt not in selected:
                    selected.append(txt)
        return selected

    def _refresh_objects(self, select_name: str = "") -> None:
        prev_checked = set(self._get_checked_multi_objects()) | set(self._initial_objects)
        self._initial_objects = []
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

        self.multi_obj_list.clear()
        for name in objs:
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = (name in prev_checked) or (not prev_checked and name == select_name)
            it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.multi_obj_list.addItem(it)

    def _on_aux_mode_changed(self) -> None:
        mode = self.aux_mode_combo.currentData()
        if mode:
            self._drain_aux_queue_discard()
            self._clear_aux_display()
            self.backend.set_aux_mode(mode)
            self._drain_aux_once()

    def _sync_mode_ui(self, mode: str) -> None:
        if mode == self._last_mode_synced:
            return
        prev_mode = self._last_mode_synced
        self._last_mode_synced = mode
        is_mf = (mode == "model-free")
        idx = self.mode_combo.findData(mode)
        if idx >= 0 and self.mode_combo.currentIndex() != idx:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(idx)
            self.mode_combo.blockSignals(False)
        seg_label = "Initial Segmentation (SAM2)" if is_mf else "CNOS Segmentation"
        if self.aux_mode_combo.count() > 0 and self.aux_mode_combo.itemText(0) != seg_label:
            self.aux_mode_combo.setItemText(0, seg_label)
        self.mb_controls_widget.setVisible(not is_mf)
        self.mf_group.setVisible(is_mf)
        self.btn_mf_reset_segment.setVisible(is_mf)
        self.video_label.set_prompt_enabled(is_mf)
        if is_mf and hasattr(self, "recon_method_combo"):
            rm_idx = self.recon_method_combo.findData(
                str(getattr(self.backend.config, "recon_method", "auto"))
            )
            if rm_idx >= 0 and self.recon_method_combo.currentIndex() != rm_idx:
                self.recon_method_combo.blockSignals(True)
                self.recon_method_combo.setCurrentIndex(rm_idx)
                self.recon_method_combo.blockSignals(False)
        if self._last_aux_qimage is None:
            self.aux_label.setText(self._aux_placeholder_text(pipeline_mode=mode))
        if prev_mode is not None and mode == "model-based":
            self._refresh_objects(select_name=self.obj_combo.currentText())

    def _on_mode_combo_changed(self) -> None:
        target_mode = self.mode_combo.currentData()
        if not target_mode or target_mode == self.backend.mode:
            return
        try:
            self._pending_prompt_deadline = None
            self._pending_onboard_deadline = None
            self.backend.set_mode(target_mode)
            self.video_label.clear_prompt()
            self.preview_3d.clear()
            if self.aux_mode_combo.currentData() != OnlinePoseBackend.AUX_MODE_DEPTH:
                self._drain_aux_queue_discard()
                self._clear_aux_display()
            self._sync_mode_ui(self.backend.mode)
            self._drain_aux_once()
            if self.backend.mode == "model-based":
                self._refresh_objects(select_name=self.obj_combo.currentText())
            self._sync_button_states(
                self.backend.state,
                has_mask=False,
                mode=self.backend.mode,
                has_reconstructed_mesh=False,
                has_onboarding_frames=False,
            )
        except Exception as e:
            self._append_error(f"切换模式失败：{e}")
            self._sync_mode_ui(self.backend.mode)

    def _on_prompt_mode_changed(self) -> None:
        pmode = self.prompt_mode_combo.currentData()
        if pmode:
            self.video_label.set_prompt_mode(pmode)

    def _sync_recon_method_controls(self) -> None:
        """Disable multi-view-only spinboxes when single-view SAM 3D is active."""
        is_sam3d = str(getattr(self.backend.config, "recon_method", "auto")) == "sam3d"
        for spn in (self.spn_nom_keyframes, self.spn_nom_steps, self.spn_mesh_res):
            spn.setEnabled(not is_sam3d)

    def _sync_onboard_frames_min(self) -> None:
        cfg = self.backend.config
        min_f = 1 if (str(cfg.recon_method) == "sam3d" or bool(cfg.allow_single_view)) else 2
        if self.spn_onboard_frames.minimum() != min_f:
            self.spn_onboard_frames.blockSignals(True)
            self.spn_onboard_frames.setMinimum(min_f)
            if self.spn_onboard_frames.value() < min_f:
                self.spn_onboard_frames.setValue(min_f)
            self.spn_onboard_frames.blockSignals(False)
        self._sync_recon_method_controls()

    def _on_recon_method_changed(self) -> None:
        rmethod = self.recon_method_combo.currentData()
        if not rmethod:
            return
        cfg = self.backend.config
        prev_method = str(getattr(cfg, "recon_method", "auto"))
        if rmethod == prev_method:
            self._sync_onboard_frames_min()
            return
        try:
            update_kw: Dict[str, Any] = {"recon_method": str(rmethod)}
            allow_1v = (str(rmethod) == "sam3d") or bool(cfg.allow_single_view)
            if str(rmethod) == "sam3d":
                if prev_method != "sam3d" and int(cfg.onboarding_max_frames) >= 2:
                    self._saved_multiview_onboard_frames = int(cfg.onboarding_max_frames)
                update_kw["onboarding_max_frames"] = 1
            elif prev_method == "sam3d":
                if self._saved_multiview_onboard_frames is not None and self._saved_multiview_onboard_frames >= 2:
                    update_kw["onboarding_max_frames"] = int(self._saved_multiview_onboard_frames)
                elif not allow_1v and int(cfg.onboarding_max_frames) < 2:
                    update_kw["onboarding_max_frames"] = 2
            elif not allow_1v and int(cfg.onboarding_max_frames) < 2:
                update_kw["onboarding_max_frames"] = 2
            self.backend.update_config(**update_kw)
            self._sync_onboard_frames_min()
            if "onboarding_max_frames" in update_kw:
                self._last_synced_onboard_target = int(update_kw["onboarding_max_frames"])
                self.spn_onboard_frames.blockSignals(True)
                self.spn_onboard_frames.setValue(int(update_kw["onboarding_max_frames"]))
                self.spn_onboard_frames.blockSignals(False)
            tel_now = self.backend.get_telemetry()
            self._sync_button_states(
                tel_now.state,
                has_mask=tel_now.has_mask,
                mode=tel_now.mode,
                has_reconstructed_mesh=tel_now.has_reconstructed_mesh,
                has_onboarding_frames=tel_now.has_onboarding_frames,
                onboarding_full=tel_now.onboarding_full,
            )
            self._append_status(f"3D 重建算法切换为: {rmethod}")
        except Exception as e:
            self._append_error(f"切换重建算法失败：{e}")
            cur_idx = self.recon_method_combo.findData(
                str(getattr(self.backend.config, "recon_method", "auto"))
            )
            if cur_idx >= 0:
                self.recon_method_combo.blockSignals(True)
                self.recon_method_combo.setCurrentIndex(cur_idx)
                self.recon_method_combo.blockSignals(False)

    def _build_current_prompt_spec(self):
        from model_free.types import PromptSpec

        pmode = self.video_label._prompt_mode
        if pmode == "bbox":
            box = self.video_label.current_bbox_xyxy
            if box is None:
                return None
            return PromptSpec(mode="bbox", bbox_xyxy=box)
        pts = self.video_label.current_points
        if not pts:
            return None
        pts_xy = np.array([[p[0], p[1]] for p in pts], dtype=np.float32)
        labels = np.array([p[2] for p in pts], dtype=np.int32)
        return PromptSpec(mode="points", points_xy=pts_xy, point_labels=labels)

    def _apply_initial_prompt(self) -> None:
        if self._initial_prompt is None or self.backend.mode != "model-free":
            return
        try:
            self.backend.segment_prompt(self._initial_prompt)
        except Exception as e:
            self._append_error(f"初始 Prompt 分割失败：{e}")

    def _can_mf_prompt_now(self) -> bool:
        return (
            not self._closed
            and self.backend.mode == "model-free"
            and self.backend.state in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED, OnlineState.SEGMENTING)
        )

    def _schedule_pending_prompt_retry(self) -> None:
        if self._closed:
            return
        self._pending_prompt_deadline = time.monotonic() + self._pending_wait_timeout_s
        if self._pending_prompt_timer_active:
            return
        self._pending_prompt_timer_active = True
        QTimer.singleShot(15, self._retry_pending_prompt)

    @staticmethod
    def _is_reconstructed_state(state: OnlineState) -> bool:
        return state == OnlineState.RECONSTRUCTED

    def _is_prompt_blocked_state(self, state: OnlineState) -> bool:
        return state in (
            OnlineState.ONBOARDING,
            OnlineState.RECONSTRUCTING,
            OnlineState.REGISTERING,
            OnlineState.TRACKING,
            OnlineState.STOPPED,
            OnlineState.ERROR,
        ) or self._is_reconstructed_state(state)

    def _retry_pending_prompt(self) -> None:
        self._pending_prompt_timer_active = False
        if (
            self._closed
            or self._pending_prompt_deadline is None
            or self.backend.mode != "model-free"
        ):
            self._pending_prompt_deadline = None
            return
        if self.backend.state == OnlineState.SEGMENTING:
            deadline = self._pending_prompt_deadline
            if deadline is not None and time.monotonic() < deadline:
                self._pending_prompt_timer_active = True
                QTimer.singleShot(15, self._retry_pending_prompt)
            else:
                self._pending_prompt_deadline = None
            return
        self._pending_prompt_deadline = None
        if self._is_prompt_blocked_state(self.backend.state):
            return
        prompt = self._build_current_prompt_spec()
        if prompt is None:
            return
        if prompt.mode == "points" and (
            prompt.point_labels is None or not np.any(np.asarray(prompt.point_labels) == 1)
        ):
            return
        try:
            self.backend.segment_prompt(prompt)
        except Exception as e:
            self._append_error(f"Prompt 分割失败：{e}")

    def _on_video_bbox_selected(self, x1: float, y1: float, x2: float, y2: float) -> None:
        if self.backend.mode != "model-free":
            return
        if self.backend.state == OnlineState.SEGMENTING:
            self._schedule_pending_prompt_retry()
            return
        if self._is_prompt_blocked_state(self.backend.state):
            return
        from model_free.types import PromptSpec

        try:
            self.backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(x1, y1, x2, y2)))
        except Exception as e:
            self._append_error(f"BBox 分割失败：{e}")

    def _on_video_points_changed(self, pts: list) -> None:
        if self.backend.mode != "model-free" or not pts:
            return
        if not any(int(p[2]) == 1 for p in pts):
            self._append_status("已添加背景点，请左键点击至少一个前景目标点后再执行分割。")
            return
        if self.backend.state == OnlineState.SEGMENTING:
            self._schedule_pending_prompt_retry()
            return
        if self._is_prompt_blocked_state(self.backend.state):
            return
        prompt = self._build_current_prompt_spec()
        if prompt is not None:
            try:
                self.backend.segment_prompt(prompt)
            except Exception as e:
                self._append_error(f"点提示分割失败：{e}")

    def on_mf_segment_prompt(self) -> None:
        prompt = self._build_current_prompt_spec() or self._initial_prompt
        if prompt is None:
            self._append_status("请先在主画面上拖拽 2D 框或左/右键点击前景/背景点。")
            return
        if prompt.mode == "points" and (
            prompt.point_labels is None or not np.any(np.asarray(prompt.point_labels) == 1)
        ):
            self._append_status("请先左键点击至少一个前景目标点后再执行分割。")
            return
        try:
            self.backend.segment_prompt(prompt)
        except Exception as e:
            self._append_error(f"Prompt 分割失败：{e}")

    def on_mf_clear_prompt(self) -> None:
        self._pending_prompt_deadline = None
        self.video_label.clear_prompt()
        self._initial_prompt = None

    def _retry_pending_onboard(self) -> None:
        self._pending_onboard_timer_active = False
        if (
            self._closed
            or self._pending_onboard_deadline is None
            or self.backend.mode != "model-free"
        ):
            self._pending_onboard_deadline = None
            return
        self.on_mf_start_onboarding()

    def on_mf_start_onboarding(self) -> None:
        if self._closed:
            return
        waiting = self._pending_prompt_timer_active or self.backend.state == OnlineState.SEGMENTING
        if waiting:
            now = time.monotonic()
            if self._pending_onboard_deadline is None:
                self._pending_onboard_deadline = now + self._pending_wait_timeout_s
            if now < self._pending_onboard_deadline:
                if not self._pending_onboard_timer_active:
                    self._pending_onboard_timer_active = True
                    QTimer.singleShot(15, self._retry_pending_onboard)
                return
        self._pending_onboard_deadline = None
        auto_collect = not isinstance(self.backend.source, OfflineReplaySource)
        try:
            self.backend.start_onboarding(auto_collect=auto_collect)
            self._last_onboarding_auto_collect = auto_collect
            self._set_text_cached(
                "btn_mf_pause_auto",
                self.btn_mf_pause_auto,
                "Pause Auto" if auto_collect else "Resume Auto",
            )
        except Exception as e:
            self._append_error(f"启动 Onboarding 失败：{e}")

    def on_mf_toggle_auto_collect(self) -> None:
        target = not self._last_onboarding_auto_collect
        try:
            new_val = self.backend.set_onboarding_auto_collect(target)
            self._last_onboarding_auto_collect = bool(new_val)
            self._set_text_cached(
                "btn_mf_pause_auto",
                self.btn_mf_pause_auto,
                "Pause Auto" if self._last_onboarding_auto_collect else "Resume Auto",
            )
        except Exception as e:
            self._append_error(f"切换自动采集状态失败：{e}")

    def on_mf_collect_frame(self) -> None:
        try:
            self.backend.collect_onboarding_frame(wait_new=False)
        except Exception as e:
            self._append_error(f"采集 Onboarding 帧失败：{e}")

    def on_mf_cancel_onboarding(self) -> None:
        try:
            self.preview_3d.clear()
            self.backend.cancel_onboarding()
        except Exception as e:
            self._append_error(f"取消 Onboarding 失败：{e}")

    def on_mf_finish_reconstruct(self) -> None:
        try:
            self.backend.finish_onboarding_and_reconstruct()
        except Exception as e:
            self._append_error(f"完成 Onboarding 重建失败：{e}")

    def on_mf_cancel_reconstruction(self) -> None:
        try:
            self.backend.cancel_reconstruction()
        except Exception as e:
            self._append_error(f"取消 3D 重建失败：{e}")

    def on_mf_start_tracking(self) -> None:
        try:
            self.backend.start_tracking_reconstructed()
        except Exception as e:
            self._append_error(f"启动 6-DoF 追踪失败：{e}")

    def on_mf_re_reconstruct(self) -> None:
        try:
            self.backend.re_reconstruct()
        except Exception as e:
            self._append_error(f"重新 3D 重建失败：{e}")

    def on_mf_add_more_views(self) -> None:
        try:
            self.backend.resume_onboarding_add_views()
        except Exception as e:
            self._append_error(f"继续补采视角失败：{e}")

    def on_mf_reset_to_segment(self) -> None:
        self._pending_prompt_deadline = None
        self._pending_onboard_deadline = None
        self.video_label.clear_prompt()
        self._initial_prompt = None
        self.preview_3d.clear()
        if self.aux_mode_combo.currentData() != OnlinePoseBackend.AUX_MODE_DEPTH:
            self._drain_aux_queue_discard()
            self._clear_aux_display()
        try:
            self.backend.reset_to_segment()
        except Exception as e:
            self._append_error(f"重置回初始分割失败：{e}")

    def on_mf_save_cad(self) -> None:
        name = self.edt_cad_name.text().strip()
        if not name:
            self._append_error("CAD 名称不能为空，请输入有效物体名称。")
            return
        overwrite = bool(self.chk_cad_overwrite.isChecked())
        try:
            out_path = self.backend.save_reconstructed_object(name, overwrite=overwrite)
        except FileExistsError as e:
            self._append_error(f"保存 CAD 模型失败（文件已存在，请更换名称或勾选 Overwrite）：{e}")
            return
        except Exception as e:
            self._append_error(f"保存 CAD 模型失败：{e}")
            return
        self._refresh_objects(select_name=name)
        self._append_status(f"已保存 CAD 模型 '{name}' -> {out_path}，已刷新 Model-Based 物体列表。")

    def on_mf_save_and_add_multi(self) -> None:
        name = self.edt_cad_name.text().strip()
        if not name:
            self._append_error("CAD 名称不能为空，请输入有效物体名称。")
            return
        overwrite = bool(self.chk_cad_overwrite.isChecked())
        prev_checked = self._get_checked_multi_objects()
        try:
            out_path, merged = self.backend.save_reconstructed_and_add_to_multi(
                name,
                existing_objects=prev_checked,
                overwrite=overwrite,
                force_rerender=True,
            )
        except FileExistsError as e:
            self._append_error(f"保存 CAD 模型失败（文件已存在，请更换名称或勾选 Overwrite）：{e}")
            return
        except Exception as e:
            self._append_error(f"保存并加入多物体失败：{e}")
            return
        self._refresh_objects(select_name=name)
        merged_set = set(merged)
        for idx in range(self.multi_obj_list.count()):
            item = self.multi_obj_list.item(idx)
            if item is not None:
                item.setCheckState(
                    Qt.CheckState.Checked if item.text().strip() in merged_set else Qt.CheckState.Unchecked
                )
        self.video_label.clear_prompt()
        self.preview_3d.clear()
        if len(merged) > 1 and not self.chk_multi_object.isChecked():
            self.chk_multi_object.setChecked(True)
        self._sync_mode_ui("model-based")
        self._append_status(
            f"已保存 '{name}' ({out_path}) 并切换至 Model-Based 加载：{', '.join(merged)}"
        )

    def _on_params_changed(self) -> None:
        try:
            max_frames = int(self.spn_onboard_frames.value())
            self._last_synced_onboard_target = max_frames
            self.backend.update_config(
                est_refine_iter=int(self.spn_est_iter.value()),
                track_refine_iter=int(self.spn_track_iter.value()),
                kf_scale=float(self.spn_kf_scale.value()),
                conf_threshold=float(self.spn_conf_thresh.value()),
                stability_score_thresh=float(self.spn_stab_thresh.value()),
                template_radius=float(self.spn_tpl_radius.value()),
                onboarding_max_frames=max_frames,
                onboarding_num_keyframes=int(self.spn_nom_keyframes.value()),
                nom_steps=int(self.spn_nom_steps.value()),
                mesh_resolution=round(float(self.spn_mesh_res.value()) / 1000.0, 6),
            )
        except Exception as e:
            self._append_error(f"更新参数失败：{e}")

    def _on_replay_pause_toggle(self) -> None:
        if isinstance(self.backend.source, OfflineReplaySource):
            new_paused = not self.backend.source.is_paused
            self.backend.set_replay_paused(new_paused)
            self.btn_replay_pause.setText("Resume" if new_paused else "Pause")

    def on_initialise(self) -> None:
        if self.chk_multi_object.isChecked():
            multi_objs = self._get_checked_multi_objects()
            if not multi_objs:
                self._append_status("请至少勾选 1 个物体（多物体模式需勾选 2 个及以上）。")
                return
            self.preview_3d.clear()
            if self.aux_mode_combo.currentData() != OnlinePoseBackend.AUX_MODE_DEPTH:
                self._drain_aux_queue_discard()
                self._clear_aux_display()
            if len(multi_objs) > 1 and hasattr(self.backend, "load_objects"):
                self.backend.load_objects(multi_objs, force_rerender=self.chk_force_rerender.isChecked())
            else:
                self.backend.load_object(multi_objs[0], force_rerender=self.chk_force_rerender.isChecked())
            return
        obj = self.obj_combo.currentText().strip()
        if not obj:
            self._append_status("请先在下拉框中选择一个物体。")
            return
        self.preview_3d.clear()
        if self.aux_mode_combo.currentData() != OnlinePoseBackend.AUX_MODE_DEPTH:
            self._drain_aux_queue_discard()
            self._clear_aux_display()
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
            if getattr(self, "_focus_signal_connected", False):
                app = QApplication.instance()
                if app is not None:
                    try:
                        app.focusChanged.disconnect(self._on_app_focus_changed)
                    except (RuntimeError, TypeError):
                        pass
                self._focus_signal_connected = False
            if hasattr(self, "_space_shortcut"):
                self._space_shortcut.setEnabled(False)
            self.backend.clear_callbacks()
            for q in (
                self._main_frame_q,
                self._aux_frame_q,
                self._telemetry_q,
                self._status_q,
                self._error_q,
            ):
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
            self.backend.stop(wait=True, timeout=15.0)
            floor = self._py_none_floor if self._py_none_floor is not None else 50_000
            _ensure_py_none_refcount_floor(floor=floor, target=floor + 30)
        super().closeEvent(event)

    # =========================
    # 遥测与日志渲染
    # =========================
    def _set_enabled_cached(self, key: str, widget: QWidget, enabled: bool) -> None:
        b = bool(enabled)
        if self._last_btn_states.get(key) == b:
            return
        self._last_btn_states[key] = b
        widget.setEnabled(b)

    def _set_text_cached(self, key: str, widget: Any, text: str) -> None:
        if self._last_text_cache.get(key) == text:
            return
        self._last_text_cache[key] = text
        widget.setText(text)

    def _sync_button_states(
        self,
        state: OnlineState,
        has_mask: bool = False,
        mode: Optional[str] = None,
        has_reconstructed_mesh: bool = False,
        has_onboarding_frames: bool = False,
        onboarding_full: bool = False,
    ) -> None:
        self._last_ui_state = state
        active_mode = mode if mode is not None else self.backend.mode
        is_mf = active_mode == "model-free"
        busy = state in (
            OnlineState.LOADING_OBJECT,
            OnlineState.SEGMENTING,
            OnlineState.RECONSTRUCTING,
            OnlineState.REGISTERING,
        )
        tracking = state == OnlineState.TRACKING
        onboarding = state == OnlineState.ONBOARDING
        reconstructing = state == OnlineState.RECONSTRUCTING
        reconstructed = self._is_reconstructed_state(state)
        stopped_or_err = state in (OnlineState.STOPPED, OnlineState.ERROR)

        can_switch_mode = (
            (not busy)
            and (not tracking)
            and (not onboarding)
            and ((not stopped_or_err) or (state == OnlineState.ERROR and self.backend.is_running()))
        )
        self._set_enabled_cached("mode_combo", self.mode_combo, can_switch_mode)

        # Model-Based controls
        can_init = (
            (not is_mf)
            and (not busy)
            and (not tracking)
            and (not stopped_or_err)
        )
        can_seg = (not is_mf) and state in (OnlineState.READY, OnlineState.SEGMENTED)
        can_start = (not is_mf) and (state == OnlineState.SEGMENTED) and has_mask

        self._set_enabled_cached("obj_combo", self.obj_combo, can_init)
        self._set_enabled_cached("btn_refresh", self.btn_refresh, can_init)
        self._set_enabled_cached("btn_init", self.btn_init, can_init)
        self._set_enabled_cached("btn_segment", self.btn_segment, can_seg)
        self._set_enabled_cached("btn_seg_and_track", self.btn_seg_and_track, can_seg)
        self._set_enabled_cached("btn_start_pose", self.btn_start_pose, can_start)

        # Model-Free controls
        can_mf_prompt = (
            is_mf
            and (not busy)
            and (not tracking)
            and (not onboarding)
            and (not reconstructed)
            and (not stopped_or_err)
        )
        can_mf_video_prompt = (
            (not self._closed)
            and is_mf
            and state in (
                OnlineState.IDLE,
                OnlineState.READY,
                OnlineState.SEGMENTED,
                OnlineState.SEGMENTING,
            )
        )
        self.video_label.set_prompt_enabled(can_mf_video_prompt)
        self._set_enabled_cached("prompt_mode_combo", self.prompt_mode_combo, can_mf_prompt)
        if hasattr(self, "recon_method_combo"):
            self._set_enabled_cached(
                "recon_method_combo",
                self.recon_method_combo,
                is_mf and (not busy) and (state != OnlineState.STOPPED),
            )
        self._set_enabled_cached("btn_mf_segment", self.btn_mf_segment, can_mf_prompt)
        self._set_enabled_cached("btn_mf_clear_prompt", self.btn_mf_clear_prompt, can_mf_prompt)
        self._set_enabled_cached(
            "btn_mf_start_onboard",
            self.btn_mf_start_onboard,
            is_mf and state == OnlineState.SEGMENTED and has_mask,
        )
        self._set_enabled_cached(
            "btn_mf_pause_auto",
            self.btn_mf_pause_auto,
            is_mf and onboarding,
        )
        self._set_enabled_cached(
            "btn_mf_collect_frame",
            self.btn_mf_collect_frame,
            is_mf and onboarding,
        )
        self._set_enabled_cached(
            "btn_mf_cancel_onboard",
            self.btn_mf_cancel_onboard,
            is_mf and onboarding,
        )
        single_view_ok = (
            str(getattr(self.backend.config, "recon_method", "auto")) == "sam3d"
            or bool(getattr(self.backend.config, "allow_single_view", False))
        )
        can_direct_1v = is_mf and single_view_ok and (state == OnlineState.SEGMENTED) and has_mask
        self._set_enabled_cached(
            "btn_mf_finish_recon",
            self.btn_mf_finish_recon,
            (is_mf and onboarding) or can_direct_1v,
        )
        self._set_text_cached(
            "btn_mf_finish_recon_text",
            self.btn_mf_finish_recon,
            "2. Reconstruct (1-View)" if can_direct_1v else "3. Finish && Reconstruct",
        )
        self._set_enabled_cached(
            "btn_mf_cancel_recon",
            self.btn_mf_cancel_recon,
            is_mf and reconstructing,
        )
        self._set_enabled_cached(
            "btn_mf_start_track",
            self.btn_mf_start_track,
            is_mf and reconstructed and has_reconstructed_mesh,
        )
        can_re_recon = is_mf and (
            (reconstructed and (has_onboarding_frames or has_reconstructed_mesh))
            or ((tracking or state == OnlineState.ERROR) and has_onboarding_frames)
        )
        self._set_enabled_cached("btn_mf_re_reconstruct", self.btn_mf_re_reconstruct, can_re_recon)
        can_add_views = is_mf and (
            reconstructed
            or tracking
            or (onboarding and onboarding_full)
            or (state == OnlineState.ERROR and has_onboarding_frames)
        )
        self._set_enabled_cached("btn_mf_add_views", self.btn_mf_add_views, can_add_views)
        self._set_enabled_cached(
            "btn_mf_reset_segment",
            self.btn_mf_reset_segment,
            is_mf and state != OnlineState.STOPPED,
        )
        self._set_text_cached(
            "btn_mf_reset_segment_text",
            self.btn_mf_reset_segment,
            "Reset All" if onboarding else "Reset to Segment",
        )

        can_cad_input = is_mf and (not stopped_or_err)
        can_save_cad = (
            is_mf
            and (not stopped_or_err)
            and (not busy)
            and (reconstructed or tracking or has_reconstructed_mesh)
        )
        self._set_enabled_cached("edt_cad_name", self.edt_cad_name, can_cad_input)
        self._set_enabled_cached("chk_cad_overwrite", self.chk_cad_overwrite, can_cad_input)
        self._set_enabled_cached("btn_save_cad", self.btn_save_cad, can_save_cad)
        if hasattr(self, "btn_save_add_multi"):
            self._set_enabled_cached("btn_save_add_multi", self.btn_save_add_multi, can_save_cad)

        self._set_enabled_cached(
            "btn_stop_pose", self.btn_stop_pose, tracking or state == OnlineState.REGISTERING
        )
        self._set_enabled_cached(
            "btn_use_offline_mask",
            self.btn_use_offline_mask,
            (can_seg or can_mf_prompt) and self._has_first_mask,
        )
        self._sync_space_shortcut()

    def _on_telemetry_ui(self, tel: TrackingTelemetry) -> None:
        self._sync_mode_ui(tel.mode)
        text, color = _STATE_STYLE.get(tel.state, (tel.state.value.upper(), "#cccccc"))
        if tel.is_tracking_lost:
            text, color = f"LOST ({tel.fail_count})", "#ea4335"
        badge_key = (text, color)
        if self._last_state_badge != badge_key:
            self._last_state_badge = badge_key
            self.lbl_state.setText(text)
            self.lbl_state.setStyleSheet(
                f"font-weight: bold; color: #111; background-color: {color}; padding: 2px 6px; border-radius: 3px;"
            )

        self._set_text_cached(
            "lbl_fps",
            self.lbl_fps,
            f"Cam: {tel.camera_fps:.1f} fps | Track: {tel.tracking_fps:.1f} fps ({tel.track_latency_ms:.0f} ms)",
        )
        if tel.total_frames > 0:
            frame_txt = f"{tel.frame_index} / {tel.total_frames - 1} ({tel.frame_id})"
        else:
            frame_txt = tel.frame_id or "-"
        self._set_text_cached("lbl_frame", self.lbl_frame, frame_txt)

        if tel.cnos_score is not None:
            ms_txt = f" ({tel.cnos_latency_ms:.0f} ms)" if tel.cnos_latency_ms is not None else ""
            cnos_txt = f"{tel.cnos_score:.3f}{ms_txt}"
        else:
            cnos_txt = "-"
        self._set_text_cached("lbl_cnos", self.lbl_cnos, cnos_txt)

        if tel.translation_m is not None and tel.euler_xyz_deg is not None:
            tx, ty, tz = tel.translation_m
            rx, ry, rz = tel.euler_xyz_deg
            trans_txt = f"X: {tx*1000:+.1f}  Y: {ty*1000:+.1f}  Z: {tz*1000:+.1f}"
            rot_txt = f"R: {rx:+.1f}  P: {ry:+.1f}  Y: {rz:+.1f}"
        else:
            trans_txt = "X: -   Y: -   Z: -"
            rot_txt = "R: -   P: -   Y: -"
        self._set_text_cached("lbl_trans", self.lbl_trans, trans_txt)
        self._set_text_cached("lbl_rot", self.lbl_rot, rot_txt)

        self._set_text_cached("lbl_bbox", self.lbl_bbox, str(tel.bbox_2d))
        active_objs = list(getattr(tel, "active_objects", None) or [])
        if len(active_objs) > 1:
            per_poses = getattr(tel, "per_object_poses", {}) or {}
            n_tracked = sum(1 for n in active_objs if per_poses.get(n) is not None)
            lost_txt = f"{tel.fail_count}  (Tracked {n_tracked}/{len(active_objs)})"
        else:
            lost_txt = str(tel.fail_count)
        self._set_text_cached("lbl_lost", self.lbl_lost, lost_txt)

        has_onb_frames = bool(getattr(tel, "has_onboarding_frames", False))
        auto_on = bool(getattr(tel, "onboarding_auto_collect", False))
        onb_full = bool(getattr(tel, "onboarding_full", False))
        cutie_live = bool(getattr(tel, "cutie_live_active", False))

        if tel.mode == "model-free":
            self._last_onboarding_auto_collect = auto_on
            self._set_text_cached(
                "btn_mf_pause_auto",
                self.btn_mf_pause_auto,
                "Pause Auto" if auto_on else "Resume Auto",
            )
            if tel.onboarding_target > 0 and tel.onboarding_target != self._last_synced_onboard_target:
                self._last_synced_onboard_target = tel.onboarding_target
                spn = self.spn_onboard_frames
                le = spn.lineEdit()
                if not spn.hasFocus() and (le is None or not le.hasFocus()):
                    if tel.onboarding_target > spn.maximum():
                        spn.setMaximum(tel.onboarding_target)
                    if spn.value() != tel.onboarding_target:
                        spn.blockSignals(True)
                        spn.setValue(tel.onboarding_target)
                        spn.blockSignals(False)

            tgt_val = tel.onboarding_target if tel.onboarding_target > 0 else int(self.spn_onboard_frames.value())
            onb_style = "color: #cbd5e1;"
            if self._is_reconstructed_state(tel.state):
                onb_txt = (
                    f"Mesh Ready ({tel.onboarding_count} views) — inspect 3D mesh, then Track / Re-Recon / Save"
                )
                onb_style = "color: #c4b5fd; font-weight: 600;"
            elif tel.state == OnlineState.ONBOARDING:
                if onb_full:
                    onb_txt = f"Onboarding: {tel.onboarding_count} / {tgt_val} frames (Full) — Finish or raise Onb Frames"
                    onb_style = "color: #fbbf24; font-weight: 600;"
                else:
                    mode_tag = "Auto ON" if auto_on else "Paused"
                    onb_txt = f"Onboarding: {tel.onboarding_count} / {tgt_val} frames ({mode_tag}) | Space=Capture"
                    onb_style = "color: #7dd3fc;"
            elif tel.state == OnlineState.RECONSTRUCTING:
                onb_txt = f"Reconstructing 3D mesh ({tel.onboarding_count} frames)... Click Cancel Recon to abort"
                onb_style = "color: #fbbf24;"
            elif tel.state == OnlineState.SEGMENTED:
                live_tag = "Live Cutie ON" if cutie_live else "Mask Ready"
                onb_txt = f"Segmented ({live_tag}) — click 2. Start Onboarding to collect views"
            elif tel.state == OnlineState.TRACKING:
                onb_txt = f"Tracking ({tel.onboarding_count} views) — Stop / Re-Recon / Add Views / Save CAD"
                onb_style = "color: #86efac;"
            elif tel.state == OnlineState.ERROR:
                if has_onb_frames:
                    onb_txt = f"Error ({tel.onboarding_count} frames kept) — Re-Reconstruct, Add More Views, or Reset"
                else:
                    onb_txt = "Error — click Reset to Segment to recover"
                onb_style = "color: #fca5a5;"
            else:
                onb_txt = "Prompt: click video (FG/BG) or drag box, then 1. Segment"

            self._set_text_cached("lbl_onboarding", self.lbl_onboarding, onb_txt)
            if self._last_onboarding_style != onb_style:
                self._last_onboarding_style = onb_style
                self.lbl_onboarding.setStyleSheet(onb_style)
            if hasattr(self, "pb_onb_coverage"):
                cov_pct = int(round(float(getattr(tel, "onboarding_coverage_pct", 0.0))))
                cov_pct = max(0, min(100, cov_pct))
                cov_bins = int(getattr(tel, "onboarding_coverage_bins", 0))
                cov_tot = max(1, int(getattr(tel, "onboarding_coverage_total_bins", 12)))
                if self.pb_onb_coverage.value() != cov_pct:
                    self.pb_onb_coverage.setValue(cov_pct)
                fmt = f"360° View Coverage: {cov_pct}% ({cov_bins}/{cov_tot})"
                if self.pb_onb_coverage.format() != fmt:
                    self.pb_onb_coverage.setFormat(fmt)

        if isinstance(self.backend.source, OfflineReplaySource):
            self._set_text_cached(
                "btn_replay_pause",
                self.btn_replay_pause,
                "Resume" if tel.paused else "Pause",
            )

        if tel.onboarding_preview is not None:
            self.preview_3d.set_preview_snapshot(tel.onboarding_preview)
        else:
            self.preview_3d.clear()

        self._sync_button_states(
            tel.state,
            has_mask=tel.has_mask,
            mode=tel.mode,
            has_reconstructed_mesh=tel.has_reconstructed_mesh,
            has_onboarding_frames=has_onb_frames,
            onboarding_full=onb_full,
        )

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
