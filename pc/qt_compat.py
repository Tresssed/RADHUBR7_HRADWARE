"""跨平台 Qt 兼容层：统一 PySide6 / PyQt6 / PyQt5。

必须在 `import pyqtgraph` 之前导入本模块。
可通过环境变量 `QT_API`（pyside6 / pyqt6 / pyqt5）强制指定后端。
"""

import os

_pref = (os.environ.get("QT_API") or "").strip().lower()
_order = ["pyside6", "pyqt6", "pyqt5"]
if _pref in _order:
    _order.remove(_pref)
    _order.insert(0, _pref)

QT_API = None
QtCore = QtGui = QtWidgets = None
_last_err = None

for _name in _order:
    try:
        if _name == "pyside6":
            from PySide6 import QtCore, QtGui, QtWidgets  # type: ignore
            QT_API = "PySide6"
        elif _name == "pyqt6":
            from PyQt6 import QtCore, QtGui, QtWidgets  # type: ignore
            QT_API = "PyQt6"
        else:
            from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore
            QT_API = "PyQt5"
        break
    except Exception as _exc:
        _last_err = _exc

if QT_API is None:
    raise ImportError("未找到可用的 Qt 绑定（PySide6 / PyQt6 / PyQt5）：%s" % _last_err)

os.environ.setdefault("PYQTGRAPH_QT_LIB", QT_API)

IS_QT6 = QT_API in ("PySide6", "PyQt6")
Signal = getattr(QtCore, "Signal", None) or getattr(QtCore, "pyqtSignal")
Slot = getattr(QtCore, "Slot", None) or getattr(QtCore, "pyqtSlot")

# QShortcut 在 Qt6 位于 QtGui，在 Qt5 位于 QtWidgets
QShortcut = getattr(QtGui, "QShortcut", None) or getattr(QtWidgets, "QShortcut")
QAction = getattr(QtGui, "QAction", None) or getattr(QtWidgets, "QAction")


def _enum(cls, group, name):
    g = getattr(cls, group, None)
    if g is not None and hasattr(g, name):
        return getattr(g, name)
    return getattr(cls, name)


Qt = QtCore.Qt
AlignLeft = _enum(Qt, "AlignmentFlag", "AlignLeft")
AlignRight = _enum(Qt, "AlignmentFlag", "AlignRight")
AlignCenter = _enum(Qt, "AlignmentFlag", "AlignCenter")
AlignVCenter = _enum(Qt, "AlignmentFlag", "AlignVCenter")
AlignHCenter = _enum(Qt, "AlignmentFlag", "AlignHCenter")
Horizontal = _enum(Qt, "Orientation", "Horizontal")
Vertical = _enum(Qt, "Orientation", "Vertical")
NoPen = _enum(Qt, "PenStyle", "NoPen")
SolidLine = _enum(Qt, "PenStyle", "SolidLine")
DashLine = _enum(Qt, "PenStyle", "DashLine")
DotLine = _enum(Qt, "PenStyle", "DotLine")
NoBrush = _enum(Qt, "BrushStyle", "NoBrush")
Antialiasing = _enum(QtGui.QPainter, "RenderHint", "Antialiasing")
KeepAspectRatio = _enum(Qt, "AspectRatioMode", "KeepAspectRatio")
SmoothTransformation = _enum(Qt, "TransformationMode", "SmoothTransformation")
PointingHandCursor = _enum(Qt, "CursorShape", "PointingHandCursor")
NoWrap = _enum(QtWidgets.QPlainTextEdit, "LineWrapMode", "NoWrap")
FixedFont = _enum(QtGui.QFontDatabase, "SystemFont", "FixedFont")
UserRole = _enum(Qt, "ItemDataRole", "UserRole")
ScrollBarAlwaysOff = _enum(Qt, "ScrollBarPolicy", "ScrollBarAlwaysOff")
ScrollBarAsNeeded = _enum(Qt, "ScrollBarPolicy", "ScrollBarAsNeeded")
NoFrame = _enum(QtWidgets.QFrame, "Shape", "NoFrame")
LeftButton = _enum(Qt, "MouseButton", "LeftButton")

StdYes = _enum(QtWidgets.QMessageBox, "StandardButton", "Yes")
StdNo = _enum(QtWidgets.QMessageBox, "StandardButton", "No")

AA_EnableHighDpiScaling = getattr(Qt, "AA_EnableHighDpiScaling", None)
AA_UseHighDpiPixmaps = getattr(Qt, "AA_UseHighDpiPixmaps", None)


def enable_hidpi():
    if not IS_QT6:
        if AA_EnableHighDpiScaling is not None:
            QtWidgets.QApplication.setAttribute(AA_EnableHighDpiScaling, True)
        if AA_UseHighDpiPixmaps is not None:
            QtWidgets.QApplication.setAttribute(AA_UseHighDpiPixmaps, True)


def event_pos(event):
    if hasattr(event, "position"):
        p = event.position()
        return QtCore.QPointF(p.x(), p.y())
    p = event.pos()
    return QtCore.QPointF(float(p.x()), float(p.y()))


def exec_app(app):
    return app.exec() if hasattr(app, "exec") else app.exec_()
