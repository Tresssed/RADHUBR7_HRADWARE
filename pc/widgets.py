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
    """无 OpenGL 依赖的软件透视 3D 点云视图（macOS/Linux/offscreen 通用，预计算投影优化版）。"""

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
        # 预创建复用画笔/画刷/字体，避免每帧 paintEvent 反复构造数百个 Qt 对象
        self._bg = QtGui.QColor("#0f141a")
        self._font_sm = QtGui.QFont("Sans", 8)
        self._pen_grid_hi = QtGui.QPen(QtGui.QColor(72, 86, 108, 110), 1.0)
        self._pen_grid_lo = QtGui.QPen(QtGui.QColor(72, 86, 108, 55), 1.0)
        self._pen_ax_x = QtGui.QPen(QtGui.QColor(239, 108, 108, 190), 1.4)
        self._pen_ax_y = QtGui.QPen(QtGui.QColor(92, 206, 134, 190), 1.4)
        self._pen_ax_z = QtGui.QPen(QtGui.QColor(96, 165, 250, 190), 1.4)
        self._pen_fov = QtGui.QPen(QtGui.QColor(56, 189, 248, 70), 1.0, DashLine)
        self._pen_ring = QtGui.QPen(QtGui.QColor(167, 139, 250, 210), 1.6, DashLine)
        self._pen_noise = QtGui.QPen(QtGui.QColor(248, 81, 73, 195), 1.2)
        self._pen_det = QtGui.QPen(QtGui.QColor(63, 185, 80, 215), 1.2)
        self._pen_drop = QtGui.QPen(QtGui.QColor(251, 146, 60, 110), 1.0, DotLine)
        self._pen_tg = QtGui.QPen(QtGui.QColor(255, 224, 194, 240), 1.4)
        self._brush_tg = QtGui.QBrush(QtGui.QColor(251, 146, 60, 240))
        self._brush_ori = QtGui.QBrush(QtGui.QColor("#facc15"))
        self._pen_ori = QtGui.QPen(QtGui.QColor("#1f2937"), 1.2)
        self._col_noise = QtGui.QColor(248, 81, 73, 195)
        self._col_det = QtGui.QColor(63, 185, 80, 215)
        self._col_ring_txt = QtGui.QColor("#c4b5fd")
        self._col_tg_txt = QtGui.QColor("#fed7aa")
        self._col_hint = QtGui.QColor("#8b949e")
        self._col_ax_x = QtGui.QColor("#ef8a8a")
        self._col_ax_y = QtGui.QColor("#7dd99e")
        self._col_ax_z = QtGui.QColor("#8ab8fa")
        # 6 档深度明暗画刷表（替代逐点 QColor 分配）
        self._pt_brushes = [
            QtGui.QBrush(QtGui.QColor(
                int(40 + 60 * s), int(175 + 55 * s), int(225 + 30 * s), 225
            ))
            for s in (0.35, 0.48, 0.61, 0.74, 0.87, 1.0)
        ]
        # 预计算 24G 扇弧三角表（-60..60°，步进 6°）
        self._arc_sc = [(math.sin(math.radians(d)), math.cos(math.radians(d)))
                        for d in range(-60, 61, 6)]
        self._fov_sc = [(math.sin(math.radians(d)), math.cos(math.radians(d)))
                        for d in (-60, 60)]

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
        if self.isVisible():
            self.update()

    def _make_proj(self, w, h):
        a = math.radians(self.az)
        e = math.radians(self.el)
        ca, sa = math.cos(a), math.sin(a)
        ce, se = math.cos(e), math.sin(e)
        dist = self.dist
        dmin = dist * 0.35
        f = dist * 1.15
        scale = min(max(w, 80), max(h, 60)) / (2.0 * dist) * 1.2
        hw, hh = w * 0.5, h * 0.5

        def proj(px, py, pz):
            dx = px
            dy = py - 1.8
            dz = pz - 0.8
            x1 = dx * ca - dy * sa
            y1 = dx * sa + dy * ca
            sy = dz * ce - y1 * se
            depth = y1 * ce + dz * se
            denom = dist + depth
            if denom < dmin:
                return None
            k = f / denom
            ks = k * scale
            return (hw + x1 * ks, hh - sy * ks, depth, k)

        return proj

    def _draw_seg(self, qp, proj, p0, p1):
        q0 = proj(p0[0], p0[1], p0[2])
        q1 = proj(p1[0], p1[1], p1[2])
        if q0 is not None and q1 is not None:
            qp.drawLine(QtCore.QPointF(q0[0], q0[1]), QtCore.QPointF(q1[0], q1[1]))

    def _box(self, qp, proj, box, pen, txt_col, label=None):
        x1, x2, y1, y2, z1, z2 = box[:6]
        if abs(x2 - x1) < 1e-3 and abs(y2 - y1) < 1e-3:
            return
        zb = max(-1.0, min(4.0, z1))
        zt = max(zb + 0.02, min(4.0, z2))
        c = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        qp.setPen(pen)
        for i in range(4):
            a, b = c[i], c[(i + 1) & 3]
            self._draw_seg(qp, proj, (a[0], a[1], zb), (b[0], b[1], zb))
            self._draw_seg(qp, proj, (a[0], a[1], zt), (b[0], b[1], zt))
            self._draw_seg(qp, proj, (a[0], a[1], zb), (a[0], a[1], zt))
        if label:
            pt = proj(x1, y1, zt)
            if pt is not None:
                qp.setPen(txt_col)
                qp.drawText(QtCore.QPointF(pt[0] + 3, pt[1] - 3), label)

    def paintEvent(self, _event):
        qp = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        qp.fillRect(0, 0, w, h, self._bg)
        qp.setFont(self._font_sm)
        proj = self._make_proj(w, h)

        # 地面网格（关抗锯齿 + 复用画笔）
        qp.setRenderHint(Antialiasing, False)
        for m in range(-4, 5):
            qp.setPen(self._pen_grid_hi if (m & 1) == 0 else self._pen_grid_lo)
            self._draw_seg(qp, proj, (m, -4.0, 0.0), (m, 4.0, 0.0))
            self._draw_seg(qp, proj, (-4.0, m, 0.0), (4.0, m, 0.0))

        # 干扰区（红）与检测区（绿）
        for idx, box in enumerate(self.noise):
            self._box(qp, proj, box, self._pen_noise, self._col_noise, "干%d" % idx)
        for idx, box in enumerate(self.det):
            self._box(qp, proj, box, self._pen_det, self._col_det, "检%d" % idx)

        # 60G 点云（极速无抗锯齿小方块 + 6 档缓存画刷，避免逐点 QColor 构造）
        qp.setPen(NoPen)
        brushes = self._pt_brushes
        for p in self.cloud[:500]:
            if len(p) < 3:
                continue
            pr = proj(p[0], p[1], p[2])
            if pr is None:
                continue
            sx, sy, depth, k = pr
            if 0.0 <= sx < w and 0.0 <= sy < h:
                bi = int((1.15 - depth / 11.0 - 0.35) / 0.13)
                if bi < 0:
                    bi = 0
                elif bi > 5:
                    bi = 5
                r = 2.2 * k
                if r < 1.3:
                    r = 1.3
                qp.setBrush(brushes[bi])
                qp.drawRect(QtCore.QRectF(sx - r, sy - r, r * 2.0, r * 2.0))

        # 以下少量矢量元素开启抗锯齿
        qp.setRenderHint(Antialiasing, True)

        # 坐标轴
        qp.setPen(self._pen_ax_x)
        self._draw_seg(qp, proj, (-4.0, 0.0, 0.0), (4.2, 0.0, 0.0))
        qp.setPen(self._pen_ax_y)
        self._draw_seg(qp, proj, (0.0, -4.0, 0.0), (0.0, 4.2, 0.0))
        qp.setPen(self._pen_ax_z)
        self._draw_seg(qp, proj, (0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
        for pos, txt, col in (
            ((4.35, 0.0, 0.0), "+X", self._col_ax_x),
            ((0.0, 4.35, 0.0), "+Y", self._col_ax_y),
            ((0.0, 0.0, 3.15), "+Z", self._col_ax_z),
        ):
            pr = proj(pos[0], pos[1], pos[2])
            if pr is not None:
                qp.setPen(col)
                qp.drawText(QtCore.QPointF(pr[0] + 2, pr[1]), txt)

        # ±60° 水平视场参考线
        if self.show_fov:
            qp.setPen(self._pen_fov)
            for sn, cs in self._fov_sc:
                self._draw_seg(qp, proj, (0.0, 0.0, 0.02), (4.5 * sn, 4.5 * cs, 0.02))

        # 24G 径向距离圆弧叠加
        if self.show_ring24 and self.dist24_m and 0.1 < self.dist24_m <= 8.5:
            r = float(self.dist24_m)
            qp.setPen(self._pen_ring)
            prev = None
            for sn, cs in self._arc_sc:
                cur = (r * sn, r * cs, 0.03)
                if prev is not None:
                    self._draw_seg(qp, proj, prev, cur)
                prev = cur
            lp = proj(0.0, r, 0.08)
            if lp is not None:
                qp.setPen(self._col_ring_txt)
                qp.drawText(QtCore.QPointF(lp[0] + 4, lp[1] - 4), "24G %.2fm" % r)

        # 雷达原点标记
        op = proj(0.0, 0.0, 0.0)
        if op is not None:
            qp.setBrush(self._brush_ori)
            qp.setPen(self._pen_ori)
            ox, oy = op[0], op[1]
            tri = QtGui.QPolygonF([
                QtCore.QPointF(ox, oy - 6),
                QtCore.QPointF(ox - 5, oy + 4),
                QtCore.QPointF(ox + 5, oy + 4),
            ])
            qp.drawPolygon(tri)

        # 60G 跟踪目标
        for idx, t in enumerate(self.targets):
            if len(t) < 3:
                continue
            pr = proj(t[0], t[1], t[2])
            if pr is None:
                continue
            sx, sy, _, k = pr
            qp.setPen(self._pen_drop)
            self._draw_seg(qp, proj, (t[0], t[1], 0.0), (t[0], t[1], t[2]))
            qp.setBrush(self._brush_tg)
            qp.setPen(self._pen_tg)
            r = 5.2 * max(0.75, min(1.4, k))
            qp.drawEllipse(QtCore.QPointF(sx, sy), r, r)
            qp.setPen(self._col_tg_txt)
            qp.drawText(QtCore.QPointF(sx + r + 4, sy - r + 2),
                        "T%d (%.2f, %.2f, %.2f)" % (idx, t[0], t[1], t[2]))

        # 图例与操作提示
        qp.setPen(self._col_hint)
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
        self._last_n = None
        self._last_paint_req = 0.0
        self.setMinimumHeight(145)

    def add(self, vmin, vavg, vmax, iavg=None, imax=None, n=None):
        now = time.monotonic()
        self.hist.append((now, vmin, vavg, vmax, iavg, imax))
        if n is not None:
            self._last_n = int(n)
        cutoff = now - self.window_s
        while self.hist and self.hist[0][0] < cutoff:
            self.hist.popleft()
        if self.isVisible() and (now - self._last_paint_req) >= 0.24:
            self._last_paint_req = now
            self.update()

    def clear(self):
        self.hist.clear()
        self._last_n = None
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

        # 电流曲线（峰值橙虚线，均值橙实线；采样间隔 > 1.5s 自动断线，避免空洞拉成直线）
        def draw_series(pts, color, width, style=SolidLine):
            if len(pts) < 2:
                return
            path = QtGui.QPainterPath()
            prev_t = None
            for t, xx, yy in pts:
                if prev_t is None or (t - prev_t) > 1.5:
                    path.moveTo(xx, yy)
                else:
                    path.lineTo(xx, yy)
                prev_t = t
            pen = QtGui.QPen(color, width, style)
            p.setPen(pen)
            p.setBrush(NoBrush)
            p.drawPath(path)

        pts_imax = [(t, x_of(t), yi(im)) for t, _, _, _, _, im in self.hist if im is not None]
        pts_iavg = [(t, x_of(t), yi(ia)) for t, _, _, _, ia, _ in self.hist if ia is not None]
        draw_series(pts_imax, QtGui.QColor(251, 146, 60, 110), 1.0, DotLine)
        draw_series(pts_iavg, QtGui.QColor(210, 153, 34, 185), 1.2)

        # 电压 min / avg
        pts_vmin = [(t, x_of(t), yv(vn)) for t, vn, _, _, _, _ in self.hist]
        pts_vavg = [(t, x_of(t), yv(va)) for t, _, va, _, _, _ in self.hist]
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
        sub_txt = "最近 %gs" % self.window_s
        if self._last_n is not None:
            sub_txt += " · %d pts · n=%d/窗" % (len(self.hist), self._last_n)
        p.drawText(QtCore.QRectF(left, h - 16, pw, 14), AlignCenter, sub_txt)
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
        self._last_val = str(value)
        self._last_sub = str(sub)
        self._last_accent = accent
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_val)
        lay.addWidget(self.lbl_sub)

    def set_value(self, value, sub=None, accent=None):
        sv = str(value)
        if sv != self._last_val:
            self._last_val = sv
            self.lbl_val.setText(sv)
        if sub is not None:
            ss = str(sub)
            if ss != self._last_sub:
                self._last_sub = ss
                self.lbl_sub.setText(ss)
        if accent is not None and accent != self._last_accent:
            self._last_accent = accent
            self.lbl_val.setStyleSheet(
                "color:%s; font-size:14px; font-weight:bold; border:none; background:transparent;" % accent
            )


class AreaLampBar(QtWidgets.QWidget):
    """60G 四个检测区的独立状态指示灯（带样式脏检查，避免高频 CSS 重解析）。"""

    _CSS_NONE = (
        "background:#21262d; color:#6e7681; border:1px solid #30363d;"
        "border-radius:3px; font-size:9px; font-weight:bold;"
    )
    _CSS_ON = (
        "background:#7c2d12; color:#fed7aa; border:1px solid #fb923c;"
        "border-radius:3px; font-size:9px; font-weight:bold;"
    )
    _CSS_OFF = (
        "background:#12261e; color:#3fb950; border:1px solid #238636;"
        "border-radius:3px; font-size:9px; font-weight:bold;"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self.lamps = []
        self._prev = [object()] * 4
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
            raw = states[i] if i < len(states) else None
            v = None if raw is None else bool(raw)
            if v is self._prev[i]:
                continue
            self._prev[i] = v
            lbl.setStyleSheet(
                self._CSS_NONE if v is None else (self._CSS_ON if v else self._CSS_OFF)
            )
