"""Pose-Pipeline 在线客户端统一暗色工程主题与滚轮防误触工具。"""
from __future__ import annotations

import ctypes
import os
import sys
from typing import Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import numpy as _np  # noqa: F401
    import cv2 as _cv2  # noqa: F401
except Exception:
    pass

import PySide6
from PySide6.QtCore import QEvent, QObject, QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QPushButton,
    QSpinBox,
    QWidget,
)

_NEEDS_PY_NONE_GUARD = (
    sys.version_info < (3, 12) and str(getattr(PySide6, "__version__", "")).startswith("6.12.")
)
if _NEEDS_PY_NONE_GUARD:
    _py_incref = ctypes.pythonapi.Py_IncRef
    _py_incref.argtypes = [ctypes.py_object]
    _py_incref.restype = None
else:
    _py_incref = None


def _ensure_py_none_refcount_floor(floor: int = 50_000, target: int = 50_050) -> None:
    """在 Python <3.12 + PySide6 6.12 环境下维持 Py_None 引用计数安全下限（不超出 target）。"""
    if _py_incref is None:
        return
    cur = sys.getrefcount(None)
    if cur < floor:
        for _ in range(target - cur):
            _py_incref(None)

DARK_ENGINEERING_QSS = """
QWidget#OnlineMainWindow, QWidget {
    background-color: #12161c;
    color: #e2e8f0;
    font-size: 12px;
}

QGroupBox {
    background-color: #181e27;
    border: 1px solid #2a3444;
    border-radius: 5px;
    margin-top: 7px;
    padding: 4px 5px 3px 5px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    color: #7dd3fc;
    background-color: #181e27;
}

QLabel {
    background-color: transparent;
    color: #cbd5e1;
}

QCheckBox {
    background-color: transparent;
    color: #cbd5e1;
    spacing: 6px;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #475569;
    border-radius: 3px;
    background-color: #0f141b;
}

QCheckBox::indicator:checked {
    background-color: #1d6feb;
    border-color: #38bdf8;
}

QPushButton {
    background-color: #243042;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 2px 6px;
    color: #e2e8f0;
    font-weight: 500;
    min-height: 18px;
}

QPushButton:hover {
    background-color: #2f3e54;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #1b2432;
}

QPushButton:disabled {
    background-color: #171c24;
    border-color: #232b37;
    color: #5b6676;
}

QPushButton[variant="primary"] {
    background-color: #1d6feb;
    border-color: #2f81f7;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[variant="primary"]:hover {
    background-color: #2b7df7;
}

QPushButton[variant="primary"]:disabled {
    background-color: #182b47;
    border-color: #213757;
    color: #6b7c93;
}

QPushButton[variant="success"] {
    background-color: #198754;
    border-color: #22a065;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[variant="success"]:hover {
    background-color: #209c62;
}

QPushButton[variant="success"]:disabled {
    background-color: #163024;
    border-color: #1d4030;
    color: #6b8075;
}

QPushButton[variant="danger"] {
    background-color: #9e2a2b;
    border-color: #c23b3c;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[variant="danger"]:hover {
    background-color: #b53233;
}

QPushButton[variant="danger"]:disabled {
    background-color: #321b1c;
    border-color: #422425;
    color: #7c6465;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #0f141b;
    border: 1px solid #303c4e;
    border-radius: 4px;
    padding: 2px 6px;
    color: #f1f5f9;
    min-height: 18px;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border: 1px solid #38bdf8;
}

QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
    background-color: #141920;
    border-color: #232b36;
    color: #64748b;
}

QComboBox::drop-down {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 20px;
    background-color: #1b2330;
    border-left: 1px solid #334155;
    border-top-right-radius: 3px;
    border-bottom-right-radius: 3px;
}

QComboBox::drop-down:hover {
    background-color: #253042;
}

QComboBox::drop-down:disabled {
    background-color: #151a22;
    border-left: 1px solid #232b36;
}

QComboBox::down-arrow {
    image: none;
    width: 0px;
    height: 0px;
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    background-color: #1b2330;
    border-left: 1px solid #334155;
    border-bottom: 1px solid #263142;
    border-top-right-radius: 3px;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    background-color: #1b2330;
    border-left: 1px solid #334155;
    border-bottom-right-radius: 3px;
}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #253042;
}

QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {
    background-color: #151c26;
}

QSpinBox::up-button:disabled, QDoubleSpinBox::up-button:disabled,
QSpinBox::down-button:disabled, QDoubleSpinBox::down-button:disabled {
    background-color: #151a22;
    border-left-color: #232b36;
}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow,
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: none;
    width: 0px;
    height: 0px;
}

QComboBox QAbstractItemView {
    background-color: #151b24;
    border: 1px solid #334155;
    color: #e2e8f0;
    selection-background-color: #1d6feb;
}

QTextEdit#log_text {
    background-color: #0d1117;
    border: 1px solid #263040;
    border-radius: 4px;
    color: #cbd5e1;
    font-family: monospace;
    font-size: 11px;
    padding: 4px;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QScrollBar:vertical {
    background-color: #12161c;
    width: 8px;
    margin: 0px;
}

QScrollBar::handle:vertical {
    background-color: #334155;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background-color: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QSplitter::handle {
    background-color: #232c3a;
}

QSplitter::handle:horizontal {
    width: 4px;
}

QSplitter::handle:vertical {
    height: 4px;
}
"""


def set_button_variant(btn: QPushButton, variant: str) -> None:
    """为 QPushButton 设置语义样式属性（primary / success / danger）。"""
    btn.setProperty("variant", str(variant))


class WheelGuardFilter(QObject):
    """阻止未获得焦点的数值控件及组合框在鼠标悬停滚轮时意外改变值。"""

    def __init__(self, owner: QWidget, parent: Optional[QObject] = None):
        super().__init__(parent if parent is not None else owner)
        self._owner = owner

    def _owner_has_focus(self) -> bool:
        if self._owner.hasFocus():
            return True
        if isinstance(self._owner, QAbstractSpinBox):
            le = self._owner.lineEdit()
            if le is not None and le.hasFocus():
                return True
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and not self._owner_has_focus():
            event.ignore()
            return True
        return super().eventFilter(watched, event)


def install_wheel_guard(widget: QWidget) -> WheelGuardFilter:
    """为控件（及其内部 lineEdit）安装 StrongFocus 与未聚焦滚轮拦截器。"""
    widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    filt = WheelGuardFilter(widget, parent=widget)
    widget.installEventFilter(filt)
    if isinstance(widget, QAbstractSpinBox):
        le = widget.lineEdit()
        if le is not None:
            le.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            le.installEventFilter(filt)
    return filt


def _paint_spinbox_arrows(widget: QAbstractSpinBox) -> None:
    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor("#cbd5e1") if widget.isEnabled() else QColor("#5b6676")
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    cx = float(widget.width()) - 9.0
    h = float(widget.height())
    cy_up = h * 0.28
    cy_dn = h * 0.72
    p.drawPolygon(
        QPolygonF([QPointF(cx - 3.5, cy_up + 2.0), QPointF(cx + 3.5, cy_up + 2.0), QPointF(cx, cy_up - 2.5)])
    )
    p.drawPolygon(
        QPolygonF([QPointF(cx - 3.5, cy_dn - 2.0), QPointF(cx + 3.5, cy_dn - 2.0), QPointF(cx, cy_dn + 2.5)])
    )
    p.end()
    _ensure_py_none_refcount_floor(floor=50_000, target=50_050)


class GuardedSpinBox(QSpinBox):
    """仅在获得焦点后才响应鼠标滚轮的整数输入控件。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._wheel_guard = install_wheel_guard(self)
        _ensure_py_none_refcount_floor(floor=50_000, target=50_050)

    def wheelEvent(self, event) -> None:
        le = self.lineEdit()
        if not self.hasFocus() and (le is None or not le.hasFocus()):
            event.ignore()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spinbox_arrows(self)


class GuardedDoubleSpinBox(QDoubleSpinBox):
    """仅在获得焦点后才响应鼠标滚轮的浮点数输入控件。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._wheel_guard = install_wheel_guard(self)
        _ensure_py_none_refcount_floor(floor=50_000, target=50_050)

    def wheelEvent(self, event) -> None:
        le = self.lineEdit()
        if not self.hasFocus() and (le is None or not le.hasFocus()):
            event.ignore()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        _paint_spinbox_arrows(self)


class GuardedComboBox(QComboBox):
    """仅在获得焦点后才响应鼠标滚轮的下拉框控件。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._wheel_guard = install_wheel_guard(self)
        _ensure_py_none_refcount_floor(floor=50_000, target=50_050)

    def wheelEvent(self, event) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        col = QColor("#cbd5e1") if self.isEnabled() else QColor("#5b6676")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        cx = float(self.width()) - 10.0
        cy = float(self.height()) * 0.5
        p.drawPolygon(
            QPolygonF([QPointF(cx - 4.0, cy - 2.0), QPointF(cx + 4.0, cy - 2.0), QPointF(cx, cy + 3.0)])
        )
        p.end()
        _ensure_py_none_refcount_floor(floor=50_000, target=50_050)
