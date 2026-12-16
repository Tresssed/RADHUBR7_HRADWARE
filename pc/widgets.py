"""R7 双雷达上位机自定义控件：View3D / PowerSparkline / StatusCard / AreaLampBar / TimeAxis。"""

import math
import time
from collections import deque

from qt_compat import (
    AlignCenter,
    AlignLeft,
    AlignRight,
    AlignVCenter,
    Antialiasing,
    DashLine,
    DotLine,
    NoBrush,
    NoPen,
    QtCore,
    QtGui,
    QtWidgets,
    SolidLine,
    event_pos,
)
import pyqtgraph as pg


def fit_boxes(boxes):
    """固件 area 行：[xmin,xmax,ymin,ymax,zmin,zmax] × N。"""
    out = []
    if not boxes:
        return out
    for box in boxes:
        if isinstance(box, (list, tuple)) and len(box) >= 6:
            out.append([float(v) for v in box[:6]])
    return out


class TimeAxis(pg.AxisItem):
    def tickStrings(self, values, scale, spacing):
        out = []
        for v in values:
            try:
                out.append(time.strftime("%H:%M:%S", time.localtime(v)))
            except Exception:
                out.append("")
        return out


class View3D(QtWidgets.QWidget):
    """无 OpenGL 依赖的软件透视 3D 点云视图（macOS/Linux/offscreen 通用）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cloud = []
        self.targets = []
        self.det = []
        self.noise = []
        self.dist24_m = None
        self.show_ring24 = True
        self.show_fov = True
        self.az = 38.0
        self.el = 26.0
        self.dist = 8.2
        self._drag = None
        self.setMinimumHeight(240)
        self.setMouseTracking(True)

    def set_data(self, cloud=None, targets=None, det=None, noise=None,
                 dist24_m="KEEP", show_ring24=None, show_fov=None):
        if cloud is not None:
            self.cloud = cloud
        if targets is not None:
            self.targets = targets
        if det is not None:
            self.det = det
        if noise is not None:
            self.noise = noise
        if dist24_m != "KEEP":
            self.dist24_m = dist24_m
        if show_ring24 is not None:
            self.show_ring24 = bool(show_ring24)
        if show_fov is not None:
            self.show_fov = bool(show_fov)
        self.update()

    def _project(self, p):
        w = max(self.width(), 80)
        h = max(self.height(), 60)
        cx, cy, cz = 0.0, 1.8, 0.8
        a = math.radians(self.az)
        e = math.radians(self.el)
        dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
        x1 = dx * math.cos(a) - dy * math.sin(a)
        y1 = dx * math.sin(a) + dy * math.cos(a)
        sy = dz * math.cos(e) - y1 * math.sin(e)
        depth = y1 * math.cos(e) + dz * math.sin(e)
        denom = self.dist + depth
        if denom < self.dist * 0.35:
            return None
        f = self.dist * 1.15
        k = f / denom
        scale = min(w, h) / (2.0 * self.dist) * 1.2
        return (w * 0.5 + x1 * k * scale,
                h * 0.5 - sy * k * scale, depth, k)

    def _line(self, qp, p0, p1, color, width, style=SolidLine):
        q0 = self._project(p0)
        q1 = self._project(p1)
        if q0 is None or q1 is None:
            return
        pen = QtGui.QPen(color, width)
        pen.setStyle(style)
        qp.setPen(pen)
        qp.drawLine(QtCore.QPointF(q0[0], q0[1]), QtCore.QPointF(q1[0], q1[1]))

    def _box(self, qp, box, color, label=None):
        x1, x2, y1, y2, z1, z2 = box[:6]
        if abs(x2 - x1) < 1e-3 and abs(y2 - y1) < 1e-3:
            return
        zb = max(-1.0, min(4.0, z1))
        zt = max(zb + 0.02, min(4.0, z2))
        c = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        for i in range(4):
            a, b = c[i], c[(i + 1) % 4]
            self._line(qp, [a[0], a[1], zb], [b[0], b[1], zb], color, 1.3)
            self._line(qp, [a[0], a[1], zt], [b[0], b[1], zt], color, 1.3)
            self._line(qp, [a[0], a[1], zb], [a[0], a[1], zt], color, 1.0)
        if label:
            pt = self._project([x1, y1, zt])
            if pt is not None:
                qp.setPen(color)
                qp.setFont(QtGui.QFont("Sans", 8))
                qp.drawText(QtCore.QPointF(pt[0] + 3, pt[1] - 3), label)

    def paintEvent(self, _event):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(Antialiasing, True)
        qp.fillRect(self.rect(), QtGui.QColor("#0f141a"))
        w, h = self.width(), self.height()

        # 地面网格（-4..4 m, 1 m 步进）
        for m in range(-4, 5):
            alpha = 110 if m % 2 == 0 else 55
            col = QtGui.QColor(72, 86, 108, alpha)
            self._line(qp, [m, -4.0, 0.0], [m, 4.0, 0.0], col, 1.0)
            self._line(qp, [-4.0, m, 0.0], [4.0, m, 0.0], col, 1.0)

        # 坐标轴
        self._line(qp, [-4.0, 0.0, 0.0], [4.2, 0.0, 0.0], QtGui.QColor(239, 108, 108, 190), 1.4)
        self._line(qp, [0.0, -4.0, 0.0], [0.0, 4.2, 0.0], QtGui.QColor(92, 206, 134, 190), 1.4)
        self._line(qp, [0.0, 0.0, 0.0], [0.0, 0.0, 3.0], QtGui.QColor(96, 165, 250, 190), 1.4)
        qp.setFont(QtGui.QFont("Sans", 8))
        for pos, txt, col in (
            ([4.35, 0, 0], "+X", QtGui.QColor("#ef8a8a")),
            ([0, 4.35, 0], "+Y", QtGui.QColor("#7dd99e")),
            ([0, 0, 3.15], "+Z", QtGui.QColor("#8ab8fa")),
        ):
            pr = self._project(pos)
            if pr is not None:
                qp.setPen(col)
                qp.drawText(QtCore.QPointF(pr[0] + 2, pr[1]), txt)

        # ±60° 水平视场参考线
        if self.show_fov:
            r_fov = 4.5
            for deg in (-60, 60):
                rad = math.radians(deg)
                self._line(qp, [0, 0, 0.02],
                           [r_fov * math.sin(rad), r_fov * math.cos(rad), 0.02],
                           QtGui.QColor(56, 189, 248, 70), 1.0, DashLine)

        # 24G 径向距离圆弧叠加（±60° 扇弧 + 淡色整圆）
        if self.show_ring24 and self.dist24_m and 0.1 < self.dist24_m <= 8.5:
            r = float(self.dist24_m)
            prev = None
            for deg in range(-60, 61, 6):
                rad = math.radians(deg)
                cur = [r * math.sin(rad), r * math.cos(rad), 0.03]
                if prev is not None:
                    self._line(qp, prev, cur, QtGui.QColor(167, 139, 250, 210), 1.6, DashLine)
                prev = cur
            lp = self._project([0.0, r, 0.08])
            if lp is not None:
                qp.setPen(QtGui.QColor("#c4b5fd"))
                qp.drawText(QtCore.QPointF(lp[0] + 4, lp[1] - 4),
                            "24G %.2fm" % r)

        # 干扰区（红）与检测区（绿）
        for idx, box in enumerate(self.noise):
            self._box(qp, box, QtGui.QColor(248, 81, 73, 195), "干%d" % idx)
        for idx, box in enumerate(self.det):
            self._box(qp, box, QtGui.QColor(63, 185, 80, 215), "检%d" % idx)

        # 雷达原点标记
        op = self._project([0.0, 0.0, 0.0])
        if op is not None:
            qp.setBrush(QtGui.QColor("#facc15"))
            qp.setPen(QtGui.QPen(QtGui.QColor("#1f2937"), 1.2))
            ox, oy = op[0], op[1]
            tri = QtGui.QPolygonF([
                QtCore.QPointF(ox, oy - 6),
                QtCore.QPointF(ox - 5, oy + 4),
                QtCore.QPointF(ox + 5, oy + 4),
            ])
            qp.drawPolygon(tri)

        # 60G 点云
        for p in self.cloud[:500]:
            if len(p) < 3:
                continue
            proj = self._project(p)
            if proj is None:
                continue
            sx, sy, depth, k = proj
            if not (0 <= sx < w and 0 <= sy < h):
                continue
            shade = max(0.35, min(1.0, 1.15 - depth / 11.0))
            color = QtGui.QColor(int(40 + 60 * shade),
                                 int(175 + 55 * shade),
                                 int(225 + 30 * shade), 225)
            r = max(1.3, 2.2 * k)
            qp.setBrush(color)
            qp.setPen(NoPen)
            qp.drawEllipse(QtCore.QPointF(sx, sy), r, r)

        # 60G 跟踪目标
        for idx, t in enumerate(self.targets):
            if len(t) < 3:
                continue
            proj = self._project(t[:3])
            if proj is None:
                continue
            sx, sy, _, k = proj
            # 地面投影垂线
            gp = self._project([t[0], t[1], 0.0])
            if gp is not None:
                self._line(qp, [t[0], t[1], 0.0], [t[0], t[1], t[2]],
                           QtGui.QColor(251, 146, 60, 110), 1.0, DotLine)
            qp.setBrush(QtGui.QColor(251, 146, 60, 240))
            qp.setPen(QtGui.QPen(QtGui.QColor(255, 224, 194, 240), 1.4))
            r = 5.2 * max(0.75, min(1.4, k))
            qp.drawEllipse(QtCore.QPointF(sx, sy), r, r)
            qp.setPen(QtGui.QColor("#fed7aa"))
            qp.setFont(QtGui.QFont("Sans", 8))
            qp.drawText(QtCore.QPointF(sx + r + 4, sy - r + 2),
                        "T%d (%.2f, %.2f, %.2f)" % (idx, t[0], t[1], t[2]))

        # 图例与操作提示
        qp.setPen(QtGui.QColor("#8b949e"))
        qp.setFont(QtGui.QFont("Sans", 8))
        qp.drawText(10, 18, "● 60G点云   ● 60G目标   □ 检测区   □ 干扰区   --- 24G距离弧   ▲ 雷达原点")
        qp.drawText(10, h - 8,
                    "拖拽旋转 · 滚轮缩放 · 双击复位   az %.0f°  el %.0f°  dist %.1fm   点数 %d" %
                    (self.az, self.el, self.dist, len(self.cloud)))
        qp.end()

    def mousePressEvent(self, event):
        self._drag = event_pos(event)

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        cur = event_pos(event)
        dx = cur.x() - self._drag.x()
        dy = cur.y() - self._drag.y()
        self._drag = cur
        self.az = (self.az + dx * 0.6) % 360.0
        self.el = max(-10.0, min(85.0, self.el + dy * 0.4))
        self.update()

    def mouseReleaseEvent(self, _event):
        self._drag = None

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        self.dist = max(3.0, min(18.0, self.dist - delta / 240.0))
        self.update()

    def mouseDoubleClickEvent(self, _event):
        self.az, self.el, self.dist = 38.0, 26.0, 8.2
        self.update()


class PowerSparkline(QtWidgets.QWidget):
    """INA219 V60 电压（min 蓝 / avg 绿 / 3.10 V 红虚线）+ 电流（橙）实时曲线。"""

    def __init__(self, window_s=30.0, parent=None):
        super().__init__(parent)
        self.window_s = float(window_s)
        self.hist = deque()  # (t_mono, vmin, vavg, vmax, iavg, imax)
        self.setMinimumHeight(145)

    def add(self, vmin, vavg, vmax, iavg=None, imax=None):
        now = time.monotonic()
        self.hist.append((now, vmin, vavg, vmax, iavg, imax))
        cutoff = now - self.window_s
        while self.hist and self.hist[0][0] < cutoff:
            self.hist.popleft()
        self.update()

    def clear(self):
        self.hist.clear()
        self.update()

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QtGui.QColor("#0f141a"))
        p.setPen(QtGui.QPen(QtGui.QColor("#2a3442"), 1))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 5, 5)

        if len(self.hist) < 2:
            p.setPen(QtGui.QColor("#7b8a9a"))
            p.setFont(QtGui.QFont("Sans", 9))
            p.drawText(self.rect(), AlignCenter,
                       "V60 / 电流曲线（最近 %gs，等待 INA219 数据）" % self.window_s)
            p.end()
            return

        left, right, top, bottom = 46, 46, 20, 20
        pw = max(20, w - left - right)
        ph = max(20, h - top - bottom)
        vvals = [v for _, a, b, c, _, _ in self.hist for v in (a, b, c)]
        lo = min(min(vvals) - 0.04, 3.05)
        hi = max(max(vvals) + 0.04, 3.38)
        span = max(hi - lo, 0.05)

        ivals = [x for _, _, _, _, ia, im in self.hist for x in (ia, im) if x is not None]
        ihi = max(max(ivals) * 1.15 if ivals else 800.0, 200.0)
        ihi = math.ceil(ihi / 200.0) * 200.0

        now = self.hist[-1][0]
        t0 = now - self.window_s

        def x_of(t):
            return left + max(0.0, min(1.0, (t - t0) / self.window_s)) * pw

        def yv(v):
            return top + (hi - v) / span * ph

        def yi(cur):
            return top + (1.0 - max(0.0, min(ihi, cur)) / ihi) * ph

        # 网格线与左轴电压刻度
        p.setFont(QtGui.QFont("Sans", 7))
        for k in range(4):
            val = lo + span * k / 3.0
            yy = yv(val)
            p.setPen(QtGui.QPen(QtGui.QColor(48, 58, 72, 160), 1))
            p.drawLine(QtCore.QPointF(left, yy), QtCore.QPointF(left + pw, yy))
            p.setPen(QtGui.QColor("#8b949e"))
            p.drawText(QtCore.QRectF(2, yy - 7, left - 6, 14), AlignRight | AlignVCenter,
                       "%.2fV" % val)
            ival = ihi * k / 3.0
            p.setPen(QtGui.QColor("#d29922"))
            p.drawText(QtCore.QRectF(left + pw + 4, yy - 7, right - 6, 14), AlignLeft | AlignVCenter,
                       "%.0fmA" % ival)

        # 3.10 V 欠压告警红虚线
        y_warn = yv(3.10)
        if top <= y_warn <= top + ph:
            pen = QtGui.QPen(QtGui.QColor("#f85149"), 1.2, DashLine)
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(left, y_warn), QtCore.QPointF(left + pw, y_warn))
            p.setPen(QtGui.QColor("#f85149"))
            p.drawText(QtCore.QPointF(left + 4, y_warn - 3), "3.10V 最低限")

        # 电流曲线（峰值橙虚线，均值橙实线）
        def draw_series(pts, color, width, style=SolidLine):
            if len(pts) < 2:
                return
            path = QtGui.QPainterPath()
            path.moveTo(pts[0][0], pts[0][1])
            for xx, yy in pts[1:]:
                path.lineTo(xx, yy)
            pen = QtGui.QPen(color, width, style)
            p.setPen(pen)
            p.setBrush(NoBrush)
            p.drawPath(path)

        pts_imax = [(x_of(t), yi(im)) for t, _, _, _, _, im in self.hist if im is not None]
        pts_iavg = [(x_of(t), yi(ia)) for t, _, _, _, ia, _ in self.hist if ia is not None]
        draw_series(pts_imax, QtGui.QColor(251, 146, 60, 110), 1.0, DotLine)
        draw_series(pts_iavg, QtGui.QColor(210, 153, 34, 185), 1.2)

        # 电压 min / avg
        pts_vmin = [(x_of(t), yv(vn)) for t, vn, _, _, _, _ in self.hist]
        pts_vavg = [(x_of(t), yv(va)) for t, _, va, _, _, _ in self.hist]
        draw_series(pts_vmin, QtGui.QColor("#38bdf8"), 1.3)
        draw_series(pts_vavg, QtGui.QColor("#3fb950"), 1.6)

        # 顶栏图例
        p.setFont(QtGui.QFont("Sans", 7))
        p.setPen(QtGui.QColor("#3fb950"))
        p.drawText(left, 13, "— V60 avg")
        p.setPen(QtGui.QColor("#38bdf8"))
        p.drawText(left + 58, 13, "— V60 min")
        p.setPen(QtGui.QColor("#d29922"))
        p.drawText(left + 116, 13, "— I60 avg")
        p.setPen(QtGui.QColor("#8b949e"))
        p.drawText(QtCore.QRectF(left, h - 16, pw, 14), AlignCenter,
                   "最近 %gs" % self.window_s)
        p.end()


class StatusCard(QtWidgets.QFrame):
    """紧凑指标卡片：标题 + 主数值 + 可选副说明。"""

    def __init__(self, title, value="--", sub="", accent="#e6edf3", parent=None):
        super().__init__(parent)
        self.setObjectName("statusCard")
        self.setStyleSheet(
            "#statusCard { background:#1b232e; border:1px solid #2a3442; border-radius:6px; }"
        )
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(1)
        self.lbl_title = QtWidgets.QLabel(title)
        self.lbl_title.setStyleSheet("color:#8b949e; font-size:10px; border:none; background:transparent;")
        self.lbl_val = QtWidgets.QLabel(value)
        self.lbl_val.setStyleSheet(
            "color:%s; font-size:14px; font-weight:bold; border:none; background:transparent;" % accent
        )
        self.lbl_sub = QtWidgets.QLabel(sub)
        self.lbl_sub.setStyleSheet("color:#7b8a9a; font-size:9px; border:none; background:transparent;")
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_val)
        lay.addWidget(self.lbl_sub)

    def set_value(self, value, sub=None, accent=None):
        self.lbl_val.setText(str(value))
        if sub is not None:
            self.lbl_sub.setText(str(sub))
        if accent is not None:
            self.lbl_val.setStyleSheet(
                "color:%s; font-size:14px; font-weight:bold; border:none; background:transparent;" % accent
            )


class AreaLampBar(QtWidgets.QWidget):
    """60G 四个检测区的独立状态指示灯。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self.lamps = []
        for i in range(4):
            lbl = QtWidgets.QLabel("Z%d" % i)
            lbl.setAlignment(AlignCenter)
            lbl.setFixedSize(22, 18)
            lbl.setToolTip("60G 检测区 %d" % i)
            lay.addWidget(lbl)
            self.lamps.append(lbl)
        self.set_states([None, None, None, None])

    def set_states(self, states):
        for i, lbl in enumerate(self.lamps):
            v = states[i] if i < len(states) else None
            if v is None:
                lbl.setStyleSheet(
                    "background:#21262d; color:#6e7681; border:1px solid #30363d;"
                    "border-radius:3px; font-size:9px; font-weight:bold;"
                )
            elif v:
                lbl.setStyleSheet(
                    "background:#7c2d12; color:#fed7aa; border:1px solid #fb923c;"
                    "border-radius:3px; font-size:9px; font-weight:bold;"
                )
            else:
                lbl.setStyleSheet(
                    "background:#12261e; color:#3fb950; border:1px solid #238636;"
                    "border-radius:3px; font-size:9px; font-weight:bold;"
                )
