#!/usr/bin/env python3
"""RADARHUB_R7 双雷达 PC 上位机（LD2410S 24G + LD6002B 60G + EC200U 4G + 遥测）。"""

import argparse
from collections import deque
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time

PC_DIR = os.path.dirname(os.path.abspath(__file__))
if PC_DIR not in sys.path:
    sys.path.insert(0, PC_DIR)

# 必须在 import pyqtgraph 之前导入 qt_compat
from qt_compat import (
    AlignCenter,
    AlignLeft,
    AlignRight,
    AlignVCenter,
    DashLine,
    DotLine,
    FixedFont,
    Horizontal,
    NoFrame,
    NoWrap,
    QShortcut,
    QtCore,
    QtGui,
    QtWidgets,
    SolidLine,
    UserRole,
    Vertical,
    enable_hidpi,
    exec_app,
)
import pyqtgraph as pg

import ble_link
import camera as cam_mod
import fusion as fusion_mod
import modelreg
import serial_link
from session import DualSession, GATES, GATE_M, feature_export, load_replay, nice_ceiling
from widgets import AreaLampBar, PowerSparkline, StatusCard, TimeAxis, View3D, fit_boxes

GATE_X = [(i + 0.5) * GATE_M for i in range(GATES)]
GATE_W = 0.56
HISTORY_S = 120.0
ST_TEXT = {0: "无人", 1: "无人(1)", 2: "有人", 3: "有人(3)"}
SENS_KEYS = ("low", "mid", "high")
SPEED_KEYS = ("slow", "mid", "fast")
MOUNT_KEYS = ("top", "side")
ZONE_LABELS = (
    [("干%d" % i, "干扰区 %d (ID %d)" % (i, i)) for i in range(4)]
    + [("检%d" % i, "检测区 %d (ID %d)" % (i, i + 4)) for i in range(4)]
)
FONT_FAMILY = '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif'

DARK_QSS = f"""
* {{ font-family: {FONT_FAMILY}; font-size: 12px; color: #e6edf3; }}
QMainWindow, QWidget {{ background: #0d1117; }}
QFrame#topBar {{ background: #151b23; border-bottom: 1px solid #2a3442; }}
QFrame#card, QGroupBox {{
    background: #151b23; border: 1px solid #2a3442; border-radius: 6px;
}}
QGroupBox {{
    margin-top: 10px; padding: 10px 8px 8px 8px; font-weight: bold; color: #c9d1d9;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8b949e; font-size: 11px;
}}
QLabel {{ background: transparent; border: none; }}
QLabel.muted {{ color: #8b949e; font-size: 11px; }}
QLabel.mono {{ font-family: Menlo, Consolas, monospace; font-size: 11px; color: #9fb0c3; }}
QTabWidget::pane {{
    border: 1px solid #2a3442; background: #151b23; border-radius: 5px; top: -1px;
}}
QTabBar::tab {{
    background: #0f141a; color: #8b949e; border: 1px solid #2a3442;
    padding: 5px 10px; margin-right: 2px; border-top-left-radius: 5px; border-top-right-radius: 5px;
}}
QTabBar::tab:selected {{ background: #1b232e; color: #e6edf3; border-bottom-color: #1b232e; font-weight: bold; }}
QTabBar::tab:hover {{ color: #e6edf3; }}
QPushButton {{
    background: #1b232e; border: 1px solid #30363d; border-radius: 5px;
    padding: 4px 9px; color: #e6edf3;
}}
QPushButton:hover {{ background: #263040; border-color: #48566a; }}
QPushButton:pressed {{ background: #121820; }}
QPushButton:disabled {{ color: #6e7681; background: #131820; }}
QPushButton[accent="primary"] {{ background: #1f6feb; border-color: #388bfd; font-weight: bold; }}
QPushButton[accent="primary"]:hover {{ background: #388bfd; }}
QPushButton[accent="ok"] {{ background: #1a472a; border-color: #2ea043; color: #aff5b4; font-weight: bold; }}
QPushButton[accent="ok"]:hover {{ background: #235d38; }}
QPushButton[accent="warn"] {{ background: #5a2515; border-color: #d29922; color: #fde68a; font-weight: bold; }}
QPushButton[accent="danger"] {{ background: #4c1d24; border-color: #f85149; color: #ffdcd7; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background: #0f141a; border: 1px solid #30363d; border-radius: 4px;
    padding: 3px 6px; color: #e6edf3; min-height: 20px;
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: #388bfd; }}
QComboBox QAbstractItemView {{ background: #151b23; border: 1px solid #30363d; selection-background-color: #1f6feb; }}
QCheckBox {{ spacing: 6px; background: transparent; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border-radius: 3px; }}
QCheckBox::indicator:unchecked {{ border: 1px solid #526075; background: #0f141a; }}
QCheckBox::indicator:unchecked:hover {{ border-color: #388bfd; }}
QCheckBox::indicator:checked {{ border: 1px solid #388bfd; background: #1f6feb; }}
QPlainTextEdit {{
    background: #0a0e13; border: 1px solid #2a3442; border-radius: 5px;
    color: #9fb0c3; font-size: 11px;
}}
QSplitter::handle {{ background: #212936; }}
QSplitter::handle:horizontal {{ width: 4px; }}
QSplitter::handle:vertical {{ height: 4px; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: #151b23; }}
QScrollBar:vertical {{ background: #0f141a; width: 7px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #30363d; border-radius: 3px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: #0f141a; height: 7px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #30363d; border-radius: 3px; min-width: 24px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QSlider::groove:horizontal {{ height: 4px; background: #2a3442; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #388bfd; width: 12px; margin: -4px 0; border-radius: 6px; }}
"""


def _wrap_scroll(widget):
    sc = QtWidgets.QScrollArea()
    sc.setFrameShape(NoFrame)
    sc.setWidgetResizable(True)
    sc.setWidget(widget)
    return sc


def _make_pill(bg="#1b232e", border="#2a3442"):
    fr = QtWidgets.QFrame()
    fr.setObjectName("pill")
    fr.setStyleSheet(f"#pill {{ background:{bg}; border:1px solid {border}; border-radius:12px; }}")
    lay = QtWidgets.QHBoxLayout(fr)
    lay.setContentsMargins(8, 3, 8, 3)
    lay.setSpacing(5)
    return fr, lay


def _make_dot(color="#6e7681", tip=""):
    d = QtWidgets.QLabel()
    d.setFixedSize(8, 8)
    d.setStyleSheet(f"background:{color}; border-radius:4px; border:none;")
    if tip:
        d.setToolTip(tip)
    return d


def _set_dot(lbl, state):
    prev = getattr(lbl, "_last_dot_state", "__unset__")
    if state is prev:
        return
    lbl._last_dot_state = state
    col = "#3fb950" if state is True else ("#484f58" if state is False else "#6e7681")
    lbl.setStyleSheet(f"background:{col}; border-radius:4px; border:none;")


def _set_pill_style(fr, bg, border):
    key = (bg, border)
    if getattr(fr, "_last_pill_style", None) == key:
        return
    fr._last_pill_style = key
    fr.setStyleSheet(f"#pill {{ background:{bg}; border:1px solid {border}; border-radius:12px; }}")


def _open_path(path):
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


class Simulator:
    """内置离线演示数据源，第 1 帧即输出完整双雷达 / 遥测 / 4G 状态。"""

    def __init__(self):
        self.k = 0
        self.rng = random.Random(42)
        self.det = [[-1.6, 1.6, 0.3, 3.6, 0.0, 2.2], [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        self.noise = [[1.9, 2.7, 1.2, 2.1, 0.0, 1.5], [0, 0, 0, 0, 0, 0],
                      [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        self.cfg60 = {
            "t": "cfg60", "r": 1, "dev": "radar-02", "cloud": True, "target": True,
            "sens": 1, "speed": 1, "mount": 1, "hold": 15, "sleep_ms": 1000,
            "lowpower": 0, "zrange": [0.0, 2.4], "workmode": 0,
            "det": [list(b) for b in self.det], "noise": [list(b) for b in self.noise],
        }
        self.cfg24 = {
            "t": "cfg", "r": 0, "dev": "radar-01", "fw": "1.1.1", "sn": "SIM2410S01",
            "max": 12, "min": 0, "delay": 10, "srate": 8.0, "drate": 8.0, "speed": 10,
            "trig": [48 - i for i in range(GATES)],
            "hold": [36 - i for i in range(GATES)],
            "mode": "B", "feats": False,
        }

    def step(self):
        k = self.k
        self.k += 1
        ms = k * 150
        evs = []
        if k == 0:
            evs.extend([
                {"t": "hi", "v": 5, "board": "RADARHUB_R7", "dev": "radar-01",
                 "mem": 7850000, "psram_mb": 8.0},
                {"t": "role", "role": "gateway", "modem": True, "modem_note": "already_on",
                 "uart_mode": "3uart", "i2c": ["0x19", "0x38", "0x40"],
                 "devs": ["radar-01", "radar-02"]},
                dict(self.cfg24, ms=ms),
                dict(self.cfg60, ms=ms),
            ])
        ph = k * 0.14
        present = (k % 260) < 210
        tx = 0.25 * math.sin(ph * 0.7) if present else 0.0
        ty = 1.65 + 0.18 * math.cos(ph * 0.5) if present else 0.0
        tz = 1.08 + 0.04 * math.sin(ph * 1.1) if present else 0.0
        gates = []
        for i in range(GATES):
            d_m = GATE_X[i]
            base = 110 + self.rng.randint(0, 75)
            if present:
                peak = 5500 * math.exp(-((d_m - ty) ** 2) / 0.28)
                base += int(peak * (0.9 + 0.2 * self.rng.random()))
            gates.append(max(20, base))
        cm = int(round(math.hypot(tx, ty) * 100)) if present else 0
        prob = min(0.99, max(0.02, (0.91 + 0.05 * math.sin(ph)) if present else 0.08 + 0.04 * math.sin(ph)))
        evs.append({"t": "d", "r": 0, "ms": ms, "st": 2 if present else 0, "cm": cm,
                    "g": gates, "p": round(prob, 3), "dev": "radar-01"})

        pts = []
        if present:
            for _ in range(52):
                pts.append([round(self.rng.gauss(tx, 0.22), 3),
                            round(self.rng.gauss(ty, 0.24), 3),
                            round(max(0.05, self.rng.gauss(tz, 0.30)), 3),
                            round(self.rng.gauss(0.0, 0.08), 3), 1])
        for _ in range(4):
            pts.append([round(self.rng.uniform(1.95, 2.65), 3),
                        round(self.rng.uniform(1.25, 2.05), 3),
                        round(self.rng.uniform(0.2, 1.3), 3), 0.0, 0])
        evs.append({"t": "p60", "r": 1, "ms": ms, "n": len(pts), "pc": pts, "dev": "radar-02"})
        tgs = [[round(tx, 3), round(ty, 3), round(tz, 3), round(0.03 * math.cos(ph), 3), 1]] if present else []
        evs.append({"t": "t60", "r": 1, "ms": ms, "n": len(tgs), "tg": tgs, "dev": "radar-02"})
        evs.append({"t": "a60", "r": 1, "ms": ms, "ar": [1 if present else 0, 0, 0, 0], "dev": "radar-02"})

        if k % 2 == 0:
            vavg = int(3258 + 8 * math.sin(ph * 0.9) + self.rng.randint(-4, 4))
            vmin = vavg - self.rng.randint(14, 24)
            vmax = vavg + self.rng.randint(6, 12)
            iavg = round(185 + 22 * math.sin(ph * 1.3) + self.rng.uniform(-8, 8), 1)
            imax = round(iavg + self.rng.uniform(360, 440), 1)
            evs.append({"t": "pwr", "ms": ms, "n": 25, "p24": 1 if present else 0,
                        "p60": 1 if present else 0,
                        "v": [vmin, vavg, vmax, 1 if vmin < 3100 else 0],
                        "i": [round(iavg - 65, 1), iavg, imax]})
        if k == 0 or k % 14 == 0:
            evs.append({"t": "env", "ms": ms, "temp": round(25.1 + 0.1 * math.sin(ph * 0.2), 2),
                        "rh": round(25.4 + 0.2 * math.cos(ph * 0.2), 1),
                        "ax": 0.02, "ay": -0.03, "az": 0.998, "tilt": 2.1,
                        "devs": ["0x19", "0x38", "0x40"], "mem": 7850000,
                        "p24": 1 if present else 0, "p60": 1 if present else 0})
        if k == 0 or k % 40 == 0:
            evs.append({"t": "cell", "ms": ms, "msg": "status", "up": True, "rssi": 28,
                        "net": "FDD LTE", "band": "LTE BAND 3", "q": 0, "sent": 12 + k // 40,
                        "fail": 0, "time_ok": True, "err": None})
        return evs

    def handle_cmd(self, obj):
        c, cmd, v = str(obj.get("c", "")), str(obj.get("cmd", "")), obj.get("v")
        out = []
        if c == "ping":
            out.append({"t": "pong", "ms": self.k * 150})
        elif c == "60":
            if cmd == "cloud":
                self.cfg60["cloud"] = bool(v)
            elif cmd == "target":
                self.cfg60["target"] = bool(v)
            elif cmd == "sens" and v in SENS_KEYS:
                self.cfg60["sens"] = SENS_KEYS.index(v)
            elif cmd == "speed" and v in SPEED_KEYS:
                self.cfg60["speed"] = SPEED_KEYS.index(v)
            elif cmd == "mount" and v in MOUNT_KEYS:
                self.cfg60["mount"] = MOUNT_KEYS.index(v)
            elif cmd == "hold" and v is not None:
                self.cfg60["hold"] = int(v)
            elif cmd == "sleep" and v is not None:
                self.cfg60["sleep_ms"] = int(v)
            elif cmd == "lowpower":
                self.cfg60["lowpower"] = 1 if v else 0
            elif cmd == "zrange" and isinstance(v, list) and len(v) == 2:
                self.cfg60["zrange"] = [float(v[0]), float(v[1])]
            elif cmd == "area" and isinstance(v, list) and len(v) == 7:
                aid = int(v[0])
                key = "det" if aid >= 4 else "noise"
                self.cfg60[key][aid % 4] = [float(x) for x in v[1:7]]
                out.append({"t": "area60", "r": 1, key: [list(b) for b in self.cfg60[key]]})
            elif cmd == "clear_noise":
                self.cfg60["noise"] = [[0, 0, 0, 0, 0, 0] for _ in range(4)]
                out.append({"t": "area60", "r": 1, "noise": [list(b) for b in self.cfg60["noise"]]})
            elif cmd == "reset_det":
                self.cfg60["det"] = [[-1.6, 1.6, 0.3, 3.6, 0.0, 2.2]] + [[0] * 6 for _ in range(3)]
                out.append({"t": "area60", "r": 1, "det": [list(b) for b in self.cfg60["det"]]})
            out.append({"t": "ctl60", "r": 1, "c": cmd, "v": v, "ok": True, "ack": True})
            out.append(dict(self.cfg60))
        elif c == "24" and cmd in ("params", "mode", "feats"):
            if cmd == "params" and isinstance(v, dict):
                self.cfg24.update(v)
            elif cmd == "mode":
                self.cfg24["mode"] = str(v)
            elif cmd == "feats":
                self.cfg24["feats"] = bool(v)
            out.append(dict(self.cfg24))
        elif c == "sys" and cmd == "scan":
            out.append({"t": "sys", "i2c": ["0x19", "0x38", "0x40"]})
        elif c == "4g" and cmd == "status":
            out.append({"t": "cell", "msg": "status", "up": True, "rssi": 28,
                        "net": "FDD LTE", "band": "LTE BAND 3", "q": 0, "sent": 12,
                        "fail": 0, "time_ok": True, "err": None})
        out.append({"t": "ctl", "c": c, "cmd": cmd, "ok": True, "note": "sim"})
        return out


def _create_xy_bundle(plot_widget, title):
    plot_widget.setBackground("#0f141a")
    plot_widget.setTitle(title, color="#c9d1d9", size="10pt")
    plot_widget.setLabel("bottom", "X (m)", color="#9fb0c3")
    plot_widget.setLabel("left", "Y (m)", color="#9fb0c3")
    plot_widget.showGrid(x=True, y=True, alpha=0.22)
    plot_widget.setAspectLocked(True, 1.0)
    plot_widget.setXRange(-4.2, 4.2, padding=0.02)
    plot_widget.setYRange(-0.8, 5.2, padding=0.02)
    for ax in ("bottom", "left"):
        plot_widget.getAxis(ax).setTextPen("#8b949e")
        plot_widget.getAxis(ax).setPen("#2a3442")

    fov_items = []
    for deg in (-60, 60):
        rad = math.radians(deg)
        it = plot_widget.plot(
            [0.0, 5.0 * math.sin(rad)], [0.0, 5.0 * math.cos(rad)],
            pen=pg.mkPen(color=(56, 189, 248, 95), width=1.1, style=DashLine),
        )
        fov_items.append(it)
    ring24 = plot_widget.plot([], [], pen=pg.mkPen(color=(167, 139, 250, 215), width=1.7, style=DashLine))
    det_lines = [plot_widget.plot([], [], pen=pg.mkPen(color=(63, 185, 80, 220), width=1.6)) for _ in range(4)]
    noise_lines = [plot_widget.plot([], [], pen=pg.mkPen(color=(248, 81, 73, 210), width=1.5)) for _ in range(4)]
    cloud = pg.ScatterPlotItem(size=4.5, pen=None, brush=pg.mkBrush(56, 189, 248, 215))
    targets = pg.ScatterPlotItem(size=12, pen=pg.mkPen("#ffe0c2", width=1.4), brush=pg.mkBrush(251, 146, 60, 240))
    origin = pg.ScatterPlotItem(
        pos=[(0.0, 0.0)], symbol="t1", size=12,
        pen=pg.mkPen("#1f2937", width=1.2), brush=pg.mkBrush("#facc15"),
    )
    plot_widget.addItem(cloud)
    plot_widget.addItem(targets)
    plot_widget.addItem(origin)
    return {"plot": plot_widget, "fov": fov_items, "ring": ring24,
            "det": det_lines, "noise": noise_lines, "cloud": cloud, "targets": targets}


class DualStudio(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("RADARHUB_R7 双雷达上位机")
        self.q = queue.Queue(maxsize=16384)
        self.stop_evt = threading.Event()
        self.reader = None
        self.sim = Simulator() if args.sim else None
        self._session_lock = threading.Lock()
        self.session = None
        self._last_rx_alert = (0, 0, 0)
        self.fusion = fusion_mod.FusionEngine("only60" if args.only60 else "board_dual")
        self.model = None
        self.cam_thread = None
        self.cam_stop = None

        self._cfg_guard = False
        self._slider_drag = False
        self.connected = False
        self.last_ts = int(time.time() * 1000)
        self.last_frame_mono = 0.0
        self.fps_times = deque(maxlen=120)

        self.st24 = None
        self.cm24 = 0
        self.p_board_val = None
        self.p_src = None
        self.p24_val = None
        self.board_model_name = None
        self.gates24 = [0] * GATES
        self.plocal = None
        self.pres24_pin = None
        self.pres60_pin = None
        self.area60 = [0, 0, 0, 0]
        self.has_area60 = False
        self.cloud60 = []
        self.targets60 = []
        self.det60 = [[0.0] * 6 for _ in range(4)]
        self.noise60 = [[0.0] * 6 for _ in range(4)]
        self.zrange60 = None
        self.cfg60 = {}
        self.cfg24 = {}
        self.vlow_total = 0
        self.pwr_on = True
        self.last_env = {}
        self.last_cell = {}
        self.last_role = {}
        self.last_pwr_txt = "V60 --"
        self.last_cell_txt = "4G --"

        self.energy_top = 1000.0
        self._over = 0
        self._low_since = None
        self.prob_hist = deque()
        self.mark_lines = []
        self.baseline_buf = None
        self.show_ring24 = True
        self.show_fov = True
        self._ui_dirty_60 = False
        self._ui_dirty_24 = False
        self._ui_dirty_prob = False
        self._zones_dirty = [True, True, True, True]
        self._last_draw_60 = 0.0
        self._last_draw_24 = 0.0
        self._last_draw_prob = 0.0
        self._last_fus_col = None

        self.replay_rows = []
        self.replay_idx = 0
        self.replay_paused = False
        self.replay_speed = 1.0
        self.replay_anchor_wall = 0.0
        self.replay_anchor_ts = 0
        self.replay_mode = False
        self._ble_devices = []
        self._ble_scanning = False

        self._build_ui()
        self._bind_shortcuts()
        self._refresh_ports()
        self._refresh_models()
        self._refresh_cameras()

        if args.only60:
            self.charts24.setVisible(False)
            self.pill_24.setVisible(False)
        view_map = {"3d": 0, "top": 1, "side": 2, "overview": 3}
        self.view_tabs.setCurrentIndex(view_map.get(args.view, 0))
        self.ctrl_tabs.setCurrentIndex(max(0, min(3, int(args.tab))))

        if args.model:
            self._load_model_path(args.model)

        if args.replay:
            self._start_replay(args.replay)
        elif args.sim:
            self._open_session(args.dir or self._default_session_dir("sim"), record=True)
            self.btn_conn.setText("断开 (模拟)")
            self.connected = True
            self._log("已启动离线模拟模式 (--sim)")
        else:
            self._open_session(args.dir or self._default_session_dir("live"), record=True)
            init_port = args.port or ("ble://R7-01" if getattr(args, "ble", False) else None)
            if init_port:
                idx = self.cmb_port.findData(init_port)
                if idx < 0:
                    lbl = ("[BLE] " + ble_link.strip_ble_prefix(init_port)) if ble_link.is_ble_target(init_port) else init_port
                    self.cmb_port.insertItem(0, lbl, init_port)
                    idx = 0
                self.cmb_port.setCurrentIndex(idx)
                self._connect_serial()
            elif self.cmb_port.count() > 0:
                self._connect_serial()

        if args.camera and not self.replay_mode:
            self._start_camera(args.camera)

        self.timer_poll = QtCore.QTimer(self)
        self.timer_poll.timeout.connect(self._tick_poll)
        self.timer_poll.start(25)

        if self.sim is not None:
            self._tick_sim()
            self.timer_sim = QtCore.QTimer(self)
            self.timer_sim.timeout.connect(self._tick_sim)
            self.timer_sim.start(150)

        self.timer_ui = QtCore.QTimer(self)
        self.timer_ui.timeout.connect(self._tick_ui)
        self.timer_ui.start(200)

        if args.shot:
            delay_ms = max(200, int(float(args.shot_delay) * 1000))
            QtCore.QTimer.singleShot(delay_ms, lambda: self._auto_shot(args.shot))

    def _default_session_dir(self, tag="live"):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return os.path.join(PC_DIR, "sessions", f"{stamp}-{tag}")

    def _build_ui(self):
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        vbox = QtWidgets.QVBoxLayout(root)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        # ---- Top bar ----
        top = QtWidgets.QFrame()
        top.setObjectName("topBar")
        top.setFixedHeight(44)
        tl = QtWidgets.QHBoxLayout(top)
        tl.setContentsMargins(10, 4, 10, 4)
        tl.setSpacing(6)

        self.cmb_port = QtWidgets.QComboBox()
        self.cmb_port.setMinimumWidth(170)
        self.cmb_port.setMaximumWidth(250)
        self.btn_refresh = QtWidgets.QPushButton("刷新")
        self.btn_refresh.clicked.connect(self._refresh_ports)
        self.btn_ble = QtWidgets.QPushButton("蓝牙")
        self.btn_ble.setToolTip("扫描周边 R7 BLE 无线设备（无需插 USB 线）")
        self.btn_ble.clicked.connect(self._scan_ble)
        self.btn_conn = QtWidgets.QPushButton("连接")
        self.btn_conn.setProperty("accent", "primary")
        self.btn_conn.clicked.connect(self._toggle_connect)
        tl.addWidget(self.cmb_port)
        tl.addWidget(self.btn_refresh)
        tl.addWidget(self.btn_ble)
        tl.addWidget(self.btn_conn)

        self.pill_24, p24l = _make_pill()
        self.dot_p24 = _make_dot("#6e7681", "GPIO4 PRES24 硬件电平")
        self.lbl_24 = QtWidgets.QLabel("24G --")
        self.lbl_24.setStyleSheet("font-weight:bold; font-size:11px;")
        p24l.addWidget(self.dot_p24)
        p24l.addWidget(self.lbl_24)
        tl.addWidget(self.pill_24)

        self.pill_60, p60l = _make_pill()
        self.dot_p60 = _make_dot("#6e7681", "GPIO5 PRES60 硬件电平")
        self.lbl_60 = QtWidgets.QLabel("60G --")
        self.lbl_60.setStyleSheet("font-weight:bold; font-size:11px;")
        self.area_lamps = AreaLampBar()
        p60l.addWidget(self.dot_p60)
        p60l.addWidget(self.lbl_60)
        p60l.addWidget(self.area_lamps)
        tl.addWidget(self.pill_60)

        self.pill_fus, pfl = _make_pill()
        self.lbl_fus = QtWidgets.QLabel("融合 --")
        self.lbl_fus.setStyleSheet("font-weight:bold; font-size:11px;")
        pfl.addWidget(self.lbl_fus)
        tl.addWidget(self.pill_fus)

        self.pill_truth, ptl = _make_pill("#1b232e", "#3b4252")
        self.lbl_truth = QtWidgets.QLabel("标注 --")
        self.lbl_truth.setStyleSheet("font-size:11px; color:#c9d1d9;")
        ptl.addWidget(self.lbl_truth)
        tl.addWidget(self.pill_truth)

        tl.addStretch(1)
        self.lbl_chip = QtWidgets.QLabel("V60 -- · 4G -- · 0.0 FPS")
        self.lbl_chip.setStyleSheet(
            "background:#0f141a; border:1px solid #2a3442; border-radius:10px;"
            "padding:3px 9px; font-size:11px; color:#9fb0c3;"
        )
        tl.addWidget(self.lbl_chip)
        vbox.addWidget(top)

        # ---- Main splitter ----
        main_sp = QtWidgets.QSplitter(Horizontal)
        main_sp.setContentsMargins(6, 6, 6, 6)
        vbox.addWidget(main_sp, 1)

        # Left pane
        left_sp = QtWidgets.QSplitter(Vertical)
        self.view_tabs = QtWidgets.QTabWidget()
        self.view_3d = View3D()
        self.view_tabs.addTab(self.view_3d, "3D 点云")

        self.pw_top = pg.PlotWidget()
        self.xy_top = _create_xy_bundle(self.pw_top, "俯视 x-y (m)")
        self.view_tabs.addTab(self.pw_top, "俯视 x-y")

        self.pw_side = pg.PlotWidget()
        self._init_side_plot()
        self.view_tabs.addTab(self.pw_side, "侧视 x-z")

        self.view_tabs.addTab(self._build_overview_tab(), "双雷达总览")
        self.view_tabs.currentChanged.connect(self._on_view_tab_changed)
        left_sp.addWidget(self.view_tabs)

        self.charts24 = self._build_charts24()
        left_sp.addWidget(self.charts24)
        left_sp.setSizes([450, 310])
        main_sp.addWidget(left_sp)

        # Right pane
        right = QtWidgets.QWidget()
        right.setMinimumWidth(360)
        right.setMaximumWidth(460)
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.setSpacing(6)

        self.ctrl_tabs = QtWidgets.QTabWidget()
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_tab_60()), "60G 控制")
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_tab_24()), "24G 与标注")
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_tab_hw()), "硬件与 4G")
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_tab_fus()), "融合与会话")
        rl.addWidget(self.ctrl_tabs, 1)

        self.replay_bar = self._build_replay_bar()
        self.replay_bar.setVisible(False)
        rl.addWidget(self.replay_bar)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(NoWrap)
        self.log.setMaximumBlockCount(400)
        self.log.setMinimumHeight(110)
        self.log.setMaximumHeight(150)
        mf = QtGui.QFontDatabase.systemFont(FixedFont)
        mf.setPointSize(10)
        self.log.setFont(mf)
        rl.addWidget(self.log)

        main_sp.addWidget(right)
        main_sp.setSizes([930, 410])



    def _init_side_plot(self):
        pw = self.pw_side
        pw.setBackground("#0f141a")
        pw.setTitle("侧视 x-z (m)", color="#c9d1d9", size="10pt")
        pw.setLabel("bottom", "X (m)", color="#9fb0c3")
        pw.setLabel("left", "Z (m)", color="#9fb0c3")
        pw.showGrid(x=True, y=True, alpha=0.22)
        pw.setXRange(-4.2, 4.2, padding=0.02)
        pw.setYRange(-0.4, 3.2, padding=0.02)
        for ax in ("bottom", "left"):
            pw.getAxis(ax).setTextPen("#8b949e")
            pw.getAxis(ax).setPen("#2a3442")
        self.side_zmin = pg.InfiniteLine(angle=0, pos=0.0, pen=pg.mkPen("#38bdf8", width=1.1, style=DashLine))
        self.side_zmax = pg.InfiniteLine(angle=0, pos=2.5, pen=pg.mkPen("#38bdf8", width=1.1, style=DashLine))
        self.side_zmin.setVisible(False)
        self.side_zmax.setVisible(False)
        pw.addItem(self.side_zmin)
        pw.addItem(self.side_zmax)
        self.side_det = [pw.plot([], [], pen=pg.mkPen(color=(63, 185, 80, 220), width=1.6)) for _ in range(4)]
        self.side_noise = [pw.plot([], [], pen=pg.mkPen(color=(248, 81, 73, 210), width=1.5)) for _ in range(4)]
        self.side_cloud = pg.ScatterPlotItem(size=4.5, pen=None, brush=pg.mkBrush(56, 189, 248, 215))
        self.side_targets = pg.ScatterPlotItem(size=12, pen=pg.mkPen("#ffe0c2", width=1.4), brush=pg.mkBrush(251, 146, 60, 240))
        pw.addItem(self.side_cloud)
        pw.addItem(self.side_targets)

    def _build_overview_tab(self):
        w = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(w)
        hl.setContentsMargins(6, 6, 6, 6)
        hl.setSpacing(8)
        self.pw_ov_top = pg.PlotWidget()
        self.xy_ov = _create_xy_bundle(self.pw_ov_top, "俯视 x-y 镜像 (m)")
        hl.addWidget(self.pw_ov_top, 3)

        col = QtWidgets.QVBoxLayout()
        col.setSpacing(8)
        self.spark_ov = PowerSparkline(window_s=30.0)
        self.spark_ov.setMinimumHeight(210)
        col.addWidget(self.spark_ov, 2)

        card = QtWidgets.QFrame()
        card.setObjectName("card")
        cl = QtWidgets.QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(4)
        hdr = QtWidgets.QLabel("环境 / 供电 / 4G 摘要")
        hdr.setStyleSheet("color:#8b949e; font-size:11px; font-weight:bold;")
        self.lbl_ov_info = QtWidgets.QLabel("等待板端遥测数据...")
        self.lbl_ov_info.setWordWrap(True)
        self.lbl_ov_info.setStyleSheet("color:#c9d1d9; font-size:11px; line-height:1.4;")
        cl.addWidget(hdr)
        cl.addWidget(self.lbl_ov_info, 1)
        col.addWidget(card, 1)
        hl.addLayout(col, 2)
        return w

    def _build_charts24(self):
        w = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(w)
        vl.setContentsMargins(0, 4, 0, 0)
        vl.setSpacing(4)

        self.pw_gate = pg.PlotWidget()
        self.pw_gate.setBackground("#0f141a")
        self.pw_gate.setTitle("24G 距离门能量", color="#c9d1d9", size="9.5pt")
        self.pw_gate.setLabel("left", "能量", color="#9fb0c3")
        self.pw_gate.setLabel("bottom", "距离 (m)", color="#9fb0c3")
        self.pw_gate.showGrid(x=True, y=True, alpha=0.2)
        self.pw_gate.setXRange(0.0, GATES * GATE_M, padding=0.01)
        self.pw_gate.setYRange(0.0, self.energy_top, padding=0.0)
        self.pw_gate.setMinimumHeight(130)
        for ax in ("bottom", "left"):
            self.pw_gate.getAxis(ax).setTextPen("#8b949e")
            self.pw_gate.getAxis(ax).setPen("#2a3442")
        self.bars24 = pg.BarGraphItem(
            x=GATE_X, height=[0] * GATES, width=GATE_W,
            brush=pg.mkBrush(56, 189, 248, 175), pen=pg.mkPen("#38bdf8", width=0.8),
        )
        self.pw_gate.addItem(self.bars24)
        self.ref8_line = pg.InfiniteLine(
            pos=8.0, angle=90, pen=pg.mkPen(color=(139, 148, 158, 90), width=1.0, style=DotLine)
        )
        self.pw_gate.addItem(self.ref8_line)
        self.dist24_line = pg.InfiniteLine(
            pos=0.0, angle=90, pen=pg.mkPen("#a78bfa", width=1.6, style=DashLine)
        )
        self.dist24_line.setVisible(False)
        self.pw_gate.addItem(self.dist24_line)

        # 右轴叠加可选 trig/hold 门限（dB 标度与能量轴分离）
        pi = self.pw_gate.getPlotItem()
        pi.showAxis("right")
        pi.getAxis("right").setLabel("门限", color="#7b8a9a")
        pi.getAxis("right").setTextPen("#7b8a9a")
        pi.getAxis("right").setPen("#2a3442")
        self.gate_rvb = pg.ViewBox()
        pi.scene().addItem(self.gate_rvb)
        pi.getAxis("right").linkToView(self.gate_rvb)
        self.gate_rvb.setXLink(pi.vb)
        self.gate_rvb.setYRange(0, 100, padding=0)
        self.trig_curve = pg.PlotDataItem(
            pen=pg.mkPen(color=(210, 153, 34, 155), width=1.1, style=DashLine),
            symbol="o", symbolSize=3.5, symbolBrush="#d29922", symbolPen=None,
        )
        self.hold_curve = pg.PlotDataItem(
            pen=pg.mkPen(color=(63, 185, 80, 130), width=1.0, style=DotLine),
        )
        self.gate_rvb.addItem(self.trig_curve)
        self.gate_rvb.addItem(self.hold_curve)
        pi.vb.sigResized.connect(self._sync_gate_rvb)
        vl.addWidget(self.pw_gate, 1)

        self.pw_prob = pg.PlotWidget(axisItems={"bottom": TimeAxis(orientation="bottom")})
        self.pw_prob.setBackground("#0f141a")
        self.pw_prob.setTitle("板端融合概率（近 120 s）  ━ 双雷达融合   ··· 旧24G   -- 本地模型", color="#c9d1d9", size="9.5pt")
        self.pw_prob.setLabel("left", "P", color="#9fb0c3")
        self.pw_prob.showGrid(x=True, y=True, alpha=0.2)
        self.pw_prob.setYRange(-0.04, 1.05, padding=0.0)
        self.pw_prob.setMinimumHeight(115)
        for ax in ("bottom", "left"):
            self.pw_prob.getAxis(ax).setTextPen("#8b949e")
            self.pw_prob.getAxis(ax).setPen("#2a3442")
        self.pw_prob.addItem(pg.InfiniteLine(pos=0.65, angle=0, pen=pg.mkPen(color=(248, 81, 73, 150), width=1.0, style=DashLine)))
        self.pw_prob.addItem(pg.InfiniteLine(pos=0.35, angle=0, pen=pg.mkPen(color=(63, 185, 80, 150), width=1.0, style=DashLine)))
        self.curve_pb = self.pw_prob.plot([], [], pen=pg.mkPen("#38bdf8", width=2.2))
        self.curve_p24 = self.pw_prob.plot([], [], pen=pg.mkPen("#f59e0b", width=1.4, style=DotLine))
        self.curve_pl = self.pw_prob.plot([], [], pen=pg.mkPen("#a78bfa", width=1.5, style=DashLine))
        vl.addWidget(self.pw_prob, 1)
        return w

    def _sync_gate_rvb(self):
        vb = self.pw_gate.getPlotItem().vb
        self.gate_rvb.setGeometry(vb.sceneBoundingRect())
        self.gate_rvb.linkedViewChanged(vb, self.gate_rvb.XAxis)

    def _build_tab_60(self):
        w = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(w)
        vl.setContentsMargins(8, 8, 8, 8)
        vl.setSpacing(8)

        g_sw = QtWidgets.QGroupBox("上报与叠加")
        sl = QtWidgets.QHBoxLayout(g_sw)
        self.chk_cloud = QtWidgets.QCheckBox("点云")
        self.chk_cloud.setChecked(True)
        self.chk_cloud.toggled.connect(lambda v: not self._cfg_guard and self._send({"c": "60", "cmd": "cloud", "v": bool(v)}))
        self.chk_target = QtWidgets.QCheckBox("目标")
        self.chk_target.setChecked(True)
        self.chk_target.toggled.connect(lambda v: not self._cfg_guard and self._send({"c": "60", "cmd": "target", "v": bool(v)}))
        self.chk_ring60 = QtWidgets.QCheckBox("24G 圆弧")
        self.chk_ring60.setChecked(True)
        self.chk_ring60.toggled.connect(self._set_ring24)
        sl.addWidget(self.chk_cloud)
        sl.addWidget(self.chk_target)
        sl.addWidget(self.chk_ring60)
        sl.addStretch(1)
        vl.addWidget(g_sw)

        g_p = QtWidgets.QGroupBox("工作参数")
        gl = QtWidgets.QGridLayout(g_p)
        gl.setSpacing(5)
        self.cmb_sens = QtWidgets.QComboBox()
        self.cmb_sens.addItems(["低 (low)", "中 (mid)", "高 (high)"])
        self.cmb_sens.setCurrentIndex(1)
        self.cmb_speed60 = QtWidgets.QComboBox()
        self.cmb_speed60.addItems(["慢 (slow)", "中 (mid)", "快 (fast)"])
        self.cmb_speed60.setCurrentIndex(1)
        self.cmb_mount = QtWidgets.QComboBox()
        self.cmb_mount.addItems(["顶装 (top)", "侧装 (side)"])
        self.cmb_mount.setCurrentIndex(1)
        self.spn_hold60 = QtWidgets.QSpinBox()
        self.spn_hold60.setRange(0, 65535)
        self.spn_hold60.setValue(15)
        self.spn_hold60.setSuffix(" s")
        self.spn_sleep60 = QtWidgets.QSpinBox()
        self.spn_sleep60.setRange(10, 60000)
        self.spn_sleep60.setSingleStep(100)
        self.spn_sleep60.setValue(1000)
        self.spn_sleep60.setSuffix(" ms")
        self.chk_lp60 = QtWidgets.QCheckBox("低功耗模式")
        self.spn_zmin = QtWidgets.QDoubleSpinBox()
        self.spn_zmin.setRange(-2.0, 6.0)
        self.spn_zmin.setSingleStep(0.1)
        self.spn_zmin.setValue(0.0)
        self.spn_zmin.setSuffix(" m")
        self.spn_zmax = QtWidgets.QDoubleSpinBox()
        self.spn_zmax.setRange(-2.0, 6.0)
        self.spn_zmax.setSingleStep(0.1)
        self.spn_zmax.setValue(2.4)
        self.spn_zmax.setSuffix(" m")

        rows = [
            ("灵敏度", self.cmb_sens, "速度", self.cmb_speed60),
            ("安装", self.cmb_mount, "保持", self.spn_hold60),
            ("休眠", self.spn_sleep60, "低功耗", self.chk_lp60),
            ("Z min", self.spn_zmin, "Z max", self.spn_zmax),
        ]
        for r, (l1, w1, l2, w2) in enumerate(rows):
            gl.addWidget(QtWidgets.QLabel(l1), r, 0)
            gl.addWidget(w1, r, 1)
            gl.addWidget(QtWidgets.QLabel(l2), r, 2)
            gl.addWidget(w2, r, 3)

        al = QtWidgets.QGridLayout()
        al.setSpacing(4)
        b_apply = QtWidgets.QPushButton("下发配置")
        b_apply.setProperty("accent", "primary")
        b_apply.clicked.connect(self._apply_60_to_board)
        b_query = QtWidgets.QPushButton("读回配置")
        b_query.clicked.connect(lambda: self._send({"c": "60", "cmd": "query"}))
        b_auto = QtWidgets.QPushButton("自动干扰区")
        b_auto.clicked.connect(lambda: self._send({"c": "60", "cmd": "auto_noise"}))
        b_clr = QtWidgets.QPushButton("清除干扰区")
        b_clr.clicked.connect(lambda: self._send({"c": "60", "cmd": "clear_noise"}))
        b_rdet = QtWidgets.QPushButton("重置检测区")
        b_rdet.clicked.connect(lambda: self._send({"c": "60", "cmd": "reset_det"}))
        b_rabs = QtWidgets.QPushButton("重置无人")
        b_rabs.clicked.connect(lambda: self._send({"c": "60", "cmd": "reset_absent"}))
        b_wake = QtWidgets.QPushButton("唤醒")
        b_wake.setProperty("accent", "warn")
        b_wake.clicked.connect(lambda: self._send({"c": "60", "cmd": "wake"}))
        btns = [b_apply, b_query, b_auto, b_clr, b_rdet, b_rabs, b_wake]
        for i, b in enumerate(btns):
            al.addWidget(b, i // 3, i % 3)
        gl.addLayout(al, 4, 0, 1, 4)
        vl.addWidget(g_p)

        g_z = QtWidgets.QGroupBox("区域编辑（干扰 0-3 / 检测 4-7）")
        zl = QtWidgets.QGridLayout(g_z)
        zl.setSpacing(5)
        self.cmb_zone = QtWidgets.QComboBox()
        for _, label in ZONE_LABELS:
            self.cmb_zone.addItem(label)
        self.cmb_zone.setCurrentIndex(4)
        self.cmb_zone.currentIndexChanged.connect(self._load_zone_editor)
        b_zsend = QtWidgets.QPushButton("下发区域")
        b_zsend.setProperty("accent", "ok")
        b_zsend.clicked.connect(self._send_zone)
        zl.addWidget(self.cmb_zone, 0, 0, 1, 3)
        zl.addWidget(b_zsend, 0, 3)
        self.spn_zone = []
        names = ("X min", "X max", "Y min", "Y max", "Z min", "Z max")
        for i, nm in enumerate(names):
            sb = QtWidgets.QDoubleSpinBox()
            sb.setRange(-8.0, 8.0)
            sb.setSingleStep(0.1)
            sb.setDecimals(2)
            self.spn_zone.append(sb)
            zl.addWidget(QtWidgets.QLabel(nm), 1 + i // 2, (i % 2) * 2)
            zl.addWidget(sb, 1 + i // 2, (i % 2) * 2 + 1)
        vl.addWidget(g_z)

        g_raw = QtWidgets.QGroupBox("原始 TinyFrame 透传")
        rl = QtWidgets.QHBoxLayout(g_raw)
        self.ed_raw60 = QtWidgets.QLineEdit()
        self.ed_raw60.setPlaceholderText("hex，如 01 00 01 00 ...")
        b_raw = QtWidgets.QPushButton("发送")
        b_raw.clicked.connect(self._send_raw60)
        rl.addWidget(self.ed_raw60, 1)
        rl.addWidget(b_raw)
        vl.addWidget(g_raw)

        self.lbl_cfg60 = QtWidgets.QLabel("配置读回：等待 cfg60...")
        self.lbl_cfg60.setWordWrap(True)
        self.lbl_cfg60.setStyleSheet("color:#8b949e; font-size:11px; padding:2px;")
        vl.addWidget(self.lbl_cfg60)
        vl.addStretch(1)
        return w

    def _build_tab_24(self):
        w = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(w)
        vl.setContentsMargins(8, 8, 8, 8)
        vl.setSpacing(8)

        g_p = QtWidgets.QGroupBox("24G LD2410S 参数")
        gl = QtWidgets.QGridLayout(g_p)
        gl.setSpacing(5)
        self.spn_24max = QtWidgets.QSpinBox(); self.spn_24max.setRange(1, 16); self.spn_24max.setValue(12)
        self.spn_24min = QtWidgets.QSpinBox(); self.spn_24min.setRange(0, 15); self.spn_24min.setValue(0)
        self.spn_24delay = QtWidgets.QSpinBox(); self.spn_24delay.setRange(1, 3600); self.spn_24delay.setValue(10); self.spn_24delay.setSuffix(" s")
        self.spn_24speed = QtWidgets.QSpinBox(); self.spn_24speed.setRange(1, 100); self.spn_24speed.setValue(10)
        self.spn_24srate = QtWidgets.QDoubleSpinBox(); self.spn_24srate.setRange(0.5, 10.0); self.spn_24srate.setSingleStep(0.5); self.spn_24srate.setDecimals(1); self.spn_24srate.setValue(8.0); self.spn_24srate.setSuffix(" Hz")
        self.spn_24drate = QtWidgets.QDoubleSpinBox(); self.spn_24drate.setRange(0.5, 10.0); self.spn_24drate.setSingleStep(0.5); self.spn_24drate.setDecimals(1); self.spn_24drate.setValue(8.0); self.spn_24drate.setSuffix(" Hz")
        self.cmb_24mode = QtWidgets.QComboBox(); self.cmb_24mode.addItems(["B", "A", "short"])
        self.chk_24feats = QtWidgets.QCheckBox("附带特征 f")
        for r, (a, wa, b, wb) in enumerate([
            ("最远门", self.spn_24max, "最近门", self.spn_24min),
            ("延时", self.spn_24delay, "速度", self.spn_24speed),
            ("状态率", self.spn_24srate, "距离率", self.spn_24drate),
            ("模式", self.cmb_24mode, "特征", self.chk_24feats),
        ]):
            gl.addWidget(QtWidgets.QLabel(a), r, 0); gl.addWidget(wa, r, 1)
            gl.addWidget(QtWidgets.QLabel(b), r, 2); gl.addWidget(wb, r, 3)
        bl = QtWidgets.QHBoxLayout()
        b_ap = QtWidgets.QPushButton("下发参数"); b_ap.setProperty("accent", "primary"); b_ap.clicked.connect(self._apply_24_to_board)
        b_re = QtWidgets.QPushButton("重跑握手"); b_re.clicked.connect(lambda: self._send({"c": "24", "cmd": "recfg"}))
        bl.addWidget(b_ap); bl.addWidget(b_re)
        gl.addLayout(bl, 4, 0, 1, 4)
        self.lbl_cfg24 = QtWidgets.QLabel("配置摘要：等待 cfg...")
        self.lbl_cfg24.setWordWrap(True)
        self.lbl_cfg24.setStyleSheet("color:#8b949e; font-size:11px;")
        gl.addWidget(self.lbl_cfg24, 5, 0, 1, 4)
        vl.addWidget(g_p)

        g_m = QtWidgets.QGroupBox("真值标注与录制")
        ml = QtWidgets.QVBoxLayout(g_m)
        ml.setSpacing(5)
        r1 = QtWidgets.QHBoxLayout()
        b_on = QtWidgets.QPushButton("有人 (1)"); b_on.setProperty("accent", "warn"); b_on.clicked.connect(lambda: self._mark("enter"))
        b_off = QtWidgets.QPushButton("无人 (0)"); b_off.setProperty("accent", "ok"); b_off.clicked.connect(lambda: self._mark("leave"))
        b_undo = QtWidgets.QPushButton("撤销 (Z)"); b_undo.clicked.connect(self._undo_mark)
        r1.addWidget(b_on); r1.addWidget(b_off); r1.addWidget(b_undo)
        ml.addLayout(r1)

        r2 = QtWidgets.QHBoxLayout()
        self.ed_note = QtWidgets.QLineEdit(); self.ed_note.setPlaceholderText("输入备注，回车写入...")
        self.ed_note.returnPressed.connect(self._add_note)
        b_note = QtWidgets.QPushButton("添加 (N)"); b_note.clicked.connect(self._add_note)
        r2.addWidget(self.ed_note, 1); r2.addWidget(b_note)
        ml.addLayout(r2)

        r3 = QtWidgets.QGridLayout()
        r3.setSpacing(4)
        self.btn_rec = QtWidgets.QPushButton("暂停记录 (R)"); self.btn_rec.clicked.connect(self._toggle_record)
        b_new = QtWidgets.QPushButton("新开一段 (C)"); b_new.clicked.connect(self._new_session)
        self.btn_base = QtWidgets.QPushButton("采底噪 (B)"); self.btn_base.clicked.connect(self._toggle_baseline)
        b_exp = QtWidgets.QPushButton("导出 train.csv"); b_exp.clicked.connect(self._export_train)
        r3.addWidget(self.btn_rec, 0, 0); r3.addWidget(b_new, 0, 1)
        r3.addWidget(self.btn_base, 1, 0); r3.addWidget(b_exp, 1, 1)
        ml.addLayout(r3)
        vl.addWidget(g_m)

        g_md = QtWidgets.QGroupBox("本地模型对比 (radar-model/1)")
        mdl = QtWidgets.QVBoxLayout(g_md)
        mdl.setSpacing(4)
        mr = QtWidgets.QHBoxLayout()
        self.cmb_model = QtWidgets.QComboBox()
        self.cmb_model.currentIndexChanged.connect(self._on_model_combo)
        b_br = QtWidgets.QPushButton("浏览"); b_br.clicked.connect(self._browse_model)
        mr.addWidget(self.cmb_model, 1); mr.addWidget(b_br)
        mdl.addLayout(mr)
        self.chk_hyst = QtWidgets.QCheckBox("启用滞回 (Tracker)")
        self.chk_hyst.setChecked(True)
        self.chk_hyst.toggled.connect(self._on_hyst_toggle)
        self.lbl_model = QtWidgets.QLabel("未加载模型")
        self.lbl_model.setWordWrap(True)
        self.lbl_model.setStyleSheet("color:#8b949e; font-size:11px;")
        mdl.addWidget(self.chk_hyst)
        mdl.addWidget(self.lbl_model)
        vl.addWidget(g_md)

        g_c = QtWidgets.QGroupBox("可选摄像头抓拍")
        cl = QtWidgets.QVBoxLayout(g_c)
        cr = QtWidgets.QHBoxLayout()
        self.cmb_cam = QtWidgets.QComboBox(); self.cmb_cam.setEditable(True)
        self.btn_cam = QtWidgets.QPushButton("开始抓拍 (V)"); self.btn_cam.clicked.connect(self._toggle_camera)
        cr.addWidget(self.cmb_cam, 1); cr.addWidget(self.btn_cam)
        self.lbl_cam = QtWidgets.QLabel("未启动")
        self.lbl_cam.setStyleSheet("color:#8b949e; font-size:11px;")
        cl.addLayout(cr); cl.addWidget(self.lbl_cam)
        vl.addWidget(g_c)

        self.lbl_recent = QtWidgets.QLabel("最近打点/备注：无")
        self.lbl_recent.setWordWrap(True)
        self.lbl_recent.setStyleSheet("color:#8b949e; font-size:11px;")
        vl.addWidget(self.lbl_recent)
        vl.addStretch(1)
        return w


    def _build_tab_hw(self):
        w = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(w)
        vl.setContentsMargins(8, 8, 8, 8)
        vl.setSpacing(8)

        g_p = QtWidgets.QGroupBox("INA219 · V60 供电监控 (0x40)")
        pl = QtWidgets.QVBoxLayout(g_p)
        pl.setSpacing(6)
        pr = QtWidgets.QHBoxLayout()
        self.card_v60 = StatusCard("V60 电压", "--", "min/max --", "#3fb950")
        self.card_i60 = StatusCard("I60 电流", "--", "peak --", "#d29922")
        self.card_vlow = StatusCard("欠压 <3.1V", "0", "累计次数", "#e6edf3")
        pr.addWidget(self.card_v60); pr.addWidget(self.card_i60); pr.addWidget(self.card_vlow)
        pl.addLayout(pr)
        self.spark_hw = PowerSparkline(window_s=30.0)
        pl.addWidget(self.spark_hw)
        self.chk_pwr = QtWidgets.QCheckBox("开启 V60 遥测上报 (4 Hz)")
        self.chk_pwr.setChecked(True)
        self.chk_pwr.toggled.connect(self._toggle_pwr)
        pl.addWidget(self.chk_pwr)
        vl.addWidget(g_p)

        g_e = QtWidgets.QGroupBox("环境 / 姿态 / GPIO / I2C")
        el = QtWidgets.QGridLayout(g_e)
        el.setSpacing(5)
        self.card_temp = StatusCard("温度 (AHT20-F)", "--", "0x38", "#38bdf8")
        self.card_rh = StatusCard("湿度 (AHT20-F)", "--", "0x38", "#38bdf8")
        self.card_tilt = StatusCard("倾角 (LIS2DH12)", "--", "0x19", "#c4b5fd")
        self.card_xyz = StatusCard("XYZ 加速度 (g)", "--", "±2g HR", "#c9d1d9")
        self.card_gpio = StatusCard("GPIO 存在电平", "--", "PRES24 / PRES60", "#e6edf3")
        self.card_i2c = StatusCard("I2C / RAM", "--", "扫描总线", "#9fb0c3")
        el.addWidget(self.card_temp, 0, 0); el.addWidget(self.card_rh, 0, 1)
        el.addWidget(self.card_tilt, 1, 0); el.addWidget(self.card_xyz, 1, 1)
        el.addWidget(self.card_gpio, 2, 0); el.addWidget(self.card_i2c, 2, 1)
        b_scan = QtWidgets.QPushButton("扫描 I2C")
        b_scan.clicked.connect(lambda: self._send({"c": "sys", "cmd": "scan"}))
        el.addWidget(b_scan, 3, 0, 1, 2)
        vl.addWidget(g_e)

        g_c = QtWidgets.QGroupBox("4G EC200U-CN 上行")
        cl = QtWidgets.QVBoxLayout(g_c)
        cl.setSpacing(5)
        self.card_cell = StatusCard("4G / MQTT 状态", "--", "等待 cell 事件", "#8b949e")
        cl.addWidget(self.card_cell)
        cr = QtWidgets.QHBoxLayout()
        b_st = QtWidgets.QPushButton("刷新状态"); b_st.clicked.connect(lambda: self._send({"c": "4g", "cmd": "status"}))
        b_hb = QtWidgets.QPushButton("发心跳"); b_hb.clicked.connect(lambda: self._send({"c": "4g", "cmd": "hb"}))
        b_rc = QtWidgets.QPushButton("重连 MQTT"); b_rc.setProperty("accent", "warn"); b_rc.clicked.connect(lambda: self._send({"c": "4g", "cmd": "reconnect"}))
        cr.addWidget(b_st); cr.addWidget(b_hb); cr.addWidget(b_rc)
        cl.addLayout(cr)
        vl.addWidget(g_c)
        vl.addStretch(1)
        return w

    def _build_tab_fus(self):
        w = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(w)
        vl.setContentsMargins(8, 8, 8, 8)
        vl.setSpacing(8)

        g_f = QtWidgets.QGroupBox("PC 侧融合显示模式")
        fl = QtWidgets.QVBoxLayout(g_f)
        self.cmb_fusion = QtWidgets.QComboBox()
        for key, label in fusion_mod.MODES:
            self.cmb_fusion.addItem(label, key)
        idx = self.cmb_fusion.findData(self.fusion.mode)
        if idx >= 0:
            self.cmb_fusion.setCurrentIndex(idx)
        self.cmb_fusion.currentIndexChanged.connect(self._on_fusion_change)
        self.card_fus = StatusCard("融合判定", "--", "等待双雷达数据", "#e6edf3")
        self.card_fus.lbl_val.setStyleSheet("color:#e6edf3; font-size:20px; font-weight:bold; border:none; background:transparent;")
        note = QtWidgets.QLabel("注：融合判定仅影响 PC 上位机展示；板端 MQTT 保持 radar-01 (24G) 与 radar-02 (60G) 独立上报，与 seat 后端 100% 兼容。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8b949e; font-size:11px;")
        fl.addWidget(self.cmb_fusion); fl.addWidget(self.card_fus); fl.addWidget(note)
        vl.addWidget(g_f)

        g_ov = QtWidgets.QGroupBox("视图叠加")
        ol = QtWidgets.QHBoxLayout(g_ov)
        self.chk_ring_fus = QtWidgets.QCheckBox("24G 圆弧")
        self.chk_ring_fus.setChecked(True)
        self.chk_ring_fus.toggled.connect(self._set_ring24)
        self.chk_fov = QtWidgets.QCheckBox("±60° 视场线")
        self.chk_fov.setChecked(True)
        self.chk_fov.toggled.connect(self._set_fov)
        ol.addWidget(self.chk_ring_fus); ol.addWidget(self.chk_fov); ol.addStretch(1)
        vl.addWidget(g_ov)

        g_s = QtWidgets.QGroupBox("会话与回放")
        sl = QtWidgets.QVBoxLayout(g_s)
        self.lbl_sdir = QtWidgets.QLabel("目录：--")
        self.lbl_sdir.setWordWrap(True)
        self.lbl_sdir.setStyleSheet("color:#9fb0c3; font-size:11px;")
        sl.addWidget(self.lbl_sdir)
        sg = QtWidgets.QGridLayout()
        b_od = QtWidgets.QPushButton("打开目录"); b_od.clicked.connect(lambda: self.session and _open_path(self.session.dir))
        b_rp = QtWidgets.QPushButton("打开回放..."); b_rp.clicked.connect(self._browse_replay)
        b_sh = QtWidgets.QPushButton("保存截图"); b_sh.clicked.connect(self._save_shot)
        b_lg = QtWidgets.QPushButton("导出日志"); b_lg.clicked.connect(self._export_log)
        sg.addWidget(b_od, 0, 0); sg.addWidget(b_rp, 0, 1)
        sg.addWidget(b_sh, 1, 0); sg.addWidget(b_lg, 1, 1)
        sl.addLayout(sg)
        vl.addWidget(g_s)

        g_j = QtWidgets.QGroupBox("原始 JSON 命令")
        jl = QtWidgets.QHBoxLayout(g_j)
        self.ed_json = QtWidgets.QLineEdit()
        self.ed_json.setPlaceholderText('{"c":"sys","cmd":"info"}')
        self.ed_json.returnPressed.connect(self._send_raw_json)
        b_js = QtWidgets.QPushButton("发送"); b_js.clicked.connect(self._send_raw_json)
        b_pg = QtWidgets.QPushButton("Ping"); b_pg.clicked.connect(lambda: self._send({"c": "ping"}))
        jl.addWidget(self.ed_json, 1); jl.addWidget(b_js); jl.addWidget(b_pg)
        vl.addWidget(g_j)

        g_hk = QtWidgets.QGroupBox("热键速查")
        hl = QtWidgets.QVBoxLayout(g_hk)
        hk = QtWidgets.QLabel(
            "1 / 0：标记有人 / 无人   ·   Space：切换有人/无人\n"
            "Z：撤销打点   ·   N：聚焦备注框   ·   R：暂停/继续录制\n"
            "C：新开一段   ·   B：采/停空房底噪   ·   P：回放暂停\n"
            "V：开始/停止摄像头抓拍"
        )
        hk.setStyleSheet("color:#8b949e; font-size:11px; line-height:1.45;")
        hl.addWidget(hk)
        vl.addWidget(g_hk)
        vl.addStretch(1)
        return w

    def _build_replay_bar(self):
        fr = QtWidgets.QFrame()
        fr.setObjectName("card")
        hl = QtWidgets.QHBoxLayout(fr)
        hl.setContentsMargins(6, 4, 6, 4)
        hl.setSpacing(5)
        self.btn_rplay = QtWidgets.QPushButton("暂停 (P)")
        self.btn_rplay.clicked.connect(self._toggle_replay_pause)
        self.sld_replay = QtWidgets.QSlider(Horizontal)
        self.sld_replay.sliderPressed.connect(lambda: setattr(self, "_slider_drag", True))
        self.sld_replay.sliderReleased.connect(self._on_replay_seek)
        self.lbl_rcur = QtWidgets.QLabel("0/0")
        self.lbl_rcur.setStyleSheet("font-size:11px; color:#9fb0c3; min-width:56px;")
        self.cmb_replay_speed = QtWidgets.QComboBox()
        for sp in (1.0, 2.0, 4.0, 8.0):
            self.cmb_replay_speed.addItem("%gx" % sp, sp)
        self.cmb_replay_speed.currentIndexChanged.connect(self._on_replay_speed)
        hl.addWidget(self.btn_rplay)
        hl.addWidget(self.sld_replay, 1)
        hl.addWidget(self.lbl_rcur)
        hl.addWidget(self.cmb_replay_speed)
        return fr

    def _typing(self):
        fw = QtWidgets.QApplication.focusWidget()
        return isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox,
                               QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit))

    def _bind_shortcuts(self):
        pairs = [
            ("1", lambda: self._mark("enter")),
            ("0", lambda: self._mark("leave")),
            ("Space", self._toggle_mark),
            ("Z", self._undo_mark),
            ("R", self._toggle_record),
            ("P", self._toggle_replay_pause),
            ("N", self._focus_note),
            ("C", self._new_session),
            ("B", self._toggle_baseline),
            ("V", self._toggle_camera),
        ]
        self._shortcuts = []
        for key, fn in pairs:
            sc = QShortcut(QtGui.QKeySequence(key), self)
            sc.activated.connect(lambda f=fn: (not self._typing()) and f())
            self._shortcuts.append(sc)

    def _log(self, text):
        ts = time.strftime("%H:%M:%S")
        self.log.appendPlainText(f"[{ts}] {text}")

    def _refresh_ports(self):
        cur = self.cmb_port.currentData()
        self.cmb_port.clear()
        for dev, label, _ in serial_link.list_candidate_ports():
            self.cmb_port.addItem(label, dev)
        for uri, label, _ in self._ble_devices:
            self.cmb_port.addItem(label, uri)
        if cur:
            idx = self.cmb_port.findData(cur)
            if idx >= 0:
                self.cmb_port.setCurrentIndex(idx)

    def _scan_ble(self):
        if not ble_link.BLE_AVAILABLE:
            self._log("蓝牙不可用：当前 Python 环境未安装 bleak")
            return
        if self._ble_scanning:
            return
        self._ble_scanning = True
        self.btn_ble.setEnabled(False)
        self.btn_ble.setText("扫描中…")
        self._log("正在扫描周边 BLE 设备（约 3.5 秒）...")

        def _worker():
            try:
                found = ble_link.scan_ble_devices(timeout=3.5)
                self.q.put_nowait({"t": "_ble_scan", "ok": True, "items": found})
            except Exception as exc:
                self.q.put_nowait({"t": "_ble_scan", "ok": False, "msg": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    def _toggle_connect(self):
        if self.sim is not None:
            self.timer_sim.stop()
            self.sim = None
            self.connected = False
            self.btn_conn.setText("连接")
            self._log("已停止模拟模式")
            return
        if self.replay_mode:
            self.replay_mode = False
            self.replay_bar.setVisible(False)
            self._log("已退出回放")
        if self.reader is not None:
            self._disconnect_serial()
        else:
            self._connect_serial()

    def _record_from_reader(self, ts_ms, ev):
        """串口读取线程直写落盘，完全不受 Qt UI 队列拥塞影响，确保零丢帧。"""
        with self._session_lock:
            sess = self.session
            replay = self.replay_mode
        if sess is not None and not replay:
            sess.write(ts_ms, ev)

    def _connect_serial(self):
        port = self.cmb_port.currentData() or self.cmb_port.currentText().strip() or serial_link.pick_port()
        if not port:
            self._log("未找到可用串口或蓝牙设备")
            return
        self.stop_evt.clear()
        self._last_rx_alert = (0, 0, 0)
        if ble_link.is_ble_target(port):
            self.reader = ble_link.BleReader(
                port, self.q, self.stop_evt,
                on_raw_event=self._record_from_reader,
            )
            self._log(f"正在通过 BLE 连接 {port} ...")
        else:
            self.reader = serial_link.Reader(
                port, self.args.baud, self.q, self.stop_evt,
                on_raw_event=self._record_from_reader,
            )
            self._log(f"正在连接 {port} @ {self.args.baud}...")
        self.reader.start()
        self.btn_conn.setText("断开")
        self.btn_conn.setProperty("accent", "danger")
        self.btn_conn.style().unpolish(self.btn_conn)
        self.btn_conn.style().polish(self.btn_conn)

    def _disconnect_serial(self):
        self.stop_evt.set()
        if self.reader is not None:
            self.reader.join(timeout=1.0)
            self.reader = None
        self.connected = False
        self.btn_conn.setText("连接")
        self.btn_conn.setProperty("accent", "primary")
        self.btn_conn.style().unpolish(self.btn_conn)
        self.btn_conn.style().polish(self.btn_conn)

    def _send(self, obj):
        if self.sim is not None:
            for ev in self.sim.handle_cmd(obj):
                self._on_event(ev, int(time.time() * 1000))
            return True
        if self.reader is not None and self.reader.send(obj):
            self._log("TX " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
            return True
        self._log("发送失败（未连接）：" + str(obj))
        return False

    def _tick_sim(self):
        if self.sim is None:
            return
        now_ms = int(time.time() * 1000)
        for ev in self.sim.step():
            self._on_event(ev, now_ms)

    def _tick_poll(self):
        if self.replay_mode and not self.replay_paused and not self._slider_drag and self.replay_rows:
            self._step_replay()
        for _ in range(1024):
            try:
                ev = self.q.get_nowait()
            except queue.Empty:
                break
            t = ev.get("t")
            if t == "_open":
                self.connected = True
                kind_lbl = "蓝牙已连接" if ev.get("baud") == "BLE" else "串口已打开"
                self._log(f"{kind_lbl} {ev.get('port')} @ {ev.get('baud')}")
                if self.reader is not None:
                    self.reader.send({"c": "sys", "cmd": "info"})
            elif t == "_ble_scan":
                self._ble_scanning = False
                self.btn_ble.setEnabled(True)
                self.btn_ble.setText("蓝牙")
                if ev.get("ok"):
                    items = ev.get("items") or []
                    self._ble_devices = items
                    self._refresh_ports()
                    if items:
                        # 自动选中第一个 R7 BLE 设备方便直接点“连接”
                        first_uri = items[0][0]
                        idx = self.cmb_port.findData(first_uri)
                        if idx >= 0 and not self.connected:
                            self.cmb_port.setCurrentIndex(idx)
                        self._log(f"蓝牙扫描完成：发现 {len(items)} 个设备（首选 {items[0][1]}）")
                    else:
                        self._log("蓝牙扫描完成：未发现周边 BLE 设备（请确认本机蓝牙已打开且板子上电）")
                else:
                    self._log("蓝牙扫描失败：" + str(ev.get("msg", "")))
            elif t == "_link":
                self.connected = False
                self._log(f"串口等待重连：{ev.get('msg')}")
            elif t == "_closed":
                self.connected = False
                self._log(f"串口已关闭 {ev.get('port')}")
            elif t == "_rx_stats":
                if self.session is not None:
                    self.session.update_rx_stats(ev)
                sig = (ev.get("seq_gaps", 0), ev.get("parse_errors", 0), ev.get("buf_overflows", 0))
                if ev.get("alert") and sig != self._last_rx_alert:
                    self._last_rx_alert = sig
                    self._log(
                        f"⚠ 串口完整性告警：seq_gaps={sig[0]} parse_err={sig[1]} "
                        f"overflow={sig[2]} ui_drops={ev.get('ui_drops', 0)}"
                    )
            elif t == "cam":
                if ev.get("ok"):
                    self.lbl_cam.setText("已抓拍 " + os.path.basename(ev.get("path", "")))
                else:
                    self.lbl_cam.setText("摄像头：" + str(ev.get("msg", "错误")))
                    self._log("CAM: " + str(ev.get("msg")))
            else:
                rx_ts = ev.pop("_rx_ts", None)
                already_recorded = bool(ev.pop("_recorded", False))
                self._on_event(ev, rx_ts if rx_ts is not None else int(time.time() * 1000),
                               record=not already_recorded)

        now_m = time.monotonic()
        if self._ui_dirty_60 and (now_m - self._last_draw_60) >= 0.065:
            self._ui_dirty_60 = False
            self._last_draw_60 = now_m
            self._redraw_60()
        if self._ui_dirty_24 and (now_m - self._last_draw_24) >= 0.10:
            self._ui_dirty_24 = False
            self._last_draw_24 = now_m
            self._redraw_24()
        if self._ui_dirty_prob and (now_m - self._last_draw_prob) >= 0.125:
            self._ui_dirty_prob = False
            self._last_draw_prob = now_m
            self._redraw_prob()



    def _on_event(self, ev, ts_ms, record=True):
        t = ev.get("t")
        if not t:
            return
        self.last_ts = int(ts_ms)
        if record and self.session is not None and not self.replay_mode:
            self.session.write(self.last_ts, ev)

        if t == "d":
            self.st24 = int(ev.get("st", 0))
            self.cm24 = int(ev.get("cm", 0))
            gates = ev.get("g") or []
            if len(gates) >= GATES:
                self.gates24 = [int(gates[i]) for i in range(GATES)]
                self._ui_dirty_24 = True
                if self.baseline_buf is not None:
                    self.baseline_buf.append(list(self.gates24))
                    self.btn_base.setText(f"停止底噪 ({len(self.baseline_buf)}帧)")
            p_b = ev.get("p")
            src = ev.get("src")
            p24_raw = ev.get("p24")
            self.p_board_val = float(p_b) if p_b is not None else None
            if src is not None:
                if src != self.p_src:
                    self.p_src = src
                    if src == "dual":
                        self.pw_prob.setTitle(
                            "双雷达 GBDT 融合概率（近 120 s）  ━ 双雷达融合   ··· 旧24G   -- 本地模型",
                            color="#c9d1d9", size="9.5pt",
                        )
                    else:
                        self.pw_prob.setTitle(
                            "24G 有人概率（近 120 s）  ━ 板端24G   -- 本地模型",
                            color="#c9d1d9", size="9.5pt",
                        )
            if p24_raw is not None:
                self.p24_val = float(p24_raw)
            elif src != "dual":
                self.p24_val = self.p_board_val
            else:
                self.p24_val = None
            if self.model is not None and len(gates) >= GATES:
                try:
                    self.plocal = self.model.push(self.gates24, self.last_ts)
                except Exception as exc:
                    self._log(f"本地模型出错：{exc}")
                    self.model = None
                    self.plocal = None
            else:
                self.plocal = None
            p24_plot = float(p24_raw) if p24_raw is not None else None
            self.prob_hist.append((self.last_ts / 1000.0, self.p_board_val, p24_plot, self.plocal))
            cutoff = self.last_ts / 1000.0 - HISTORY_S - 4.0
            while self.prob_hist and self.prob_hist[0][0] < cutoff:
                self.prob_hist.popleft()
            self._ui_dirty_prob = True
            self._ui_dirty_24 = True
            self._ui_dirty_60 = True
            self.fps_times.append(time.monotonic())
        elif t == "s":
            self.st24 = int(ev.get("st", 0))
            self.cm24 = int(ev.get("cm", 0))
            self._ui_dirty_24 = True
            self._ui_dirty_60 = True
            self.fps_times.append(time.monotonic())
        elif t == "p60":
            self.cloud60 = ev.get("pc") or []
            self._ui_dirty_60 = True
        elif t == "t60":
            self.targets60 = ev.get("tg") or []
            self._ui_dirty_60 = True
        elif t == "a60":
            ar = ev.get("ar") or [0, 0, 0, 0]
            self.area60 = [1 if x else 0 for x in (list(ar) + [0, 0, 0, 0])[:4]]
            self.has_area60 = True
            self.area_lamps.set_states(self.area60)
        elif t == "area60":
            if "det" in ev and ev["det"] is not None:
                self.det60 = (fit_boxes(ev["det"]) + [[0.0] * 6] * 4)[:4]
            if "noise" in ev and ev["noise"] is not None:
                self.noise60 = (fit_boxes(ev["noise"]) + [[0.0] * 6] * 4)[:4]
            self._load_zone_editor()
            self._zones_dirty = [True, True, True, True]
            self._ui_dirty_60 = True
        elif t == "cfg60":
            self._apply_cfg60(ev)
        elif t == "cfg":
            self._apply_cfg24(ev)
        elif t == "pwr":
            if "p24" in ev:
                self.pres24_pin = bool(ev["p24"])
                _set_dot(self.dot_p24, self.pres24_pin)
            if "p60" in ev:
                self.pres60_pin = bool(ev["p60"])
                _set_dot(self.dot_p60, self.pres60_pin)
            vv = ev.get("v")
            ii = ev.get("i")
            if vv and len(vv) >= 4:
                vmin, vavg, vmax, vlow = vv[0] / 1000.0, vv[1] / 1000.0, vv[2] / 1000.0, int(vv[3])
                self.vlow_total += vlow
                iavg = ii[1] if (ii and len(ii) >= 3) else None
                imax = ii[2] if (ii and len(ii) >= 3) else None
                col_v = "#f85149" if vmin < 3.10 else "#3fb950"
                self.card_v60.set_value(f"{vavg:.3f} V", f"min {vmin:.3f} / max {vmax:.3f}", col_v)
                if iavg is not None:
                    self.card_i60.set_value(f"{iavg:.0f} mA", f"peak {imax:.0f} mA", "#d29922")
                self.card_vlow.set_value(str(self.vlow_total), f"本窗 {vlow} · n={ev.get('n', 0)}",
                                         "#f85149" if self.vlow_total else "#3fb950")
                n_samp = ev.get("n")
                self.spark_hw.add(vmin, vavg, vmax, iavg, imax, n=n_samp)
                self.spark_ov.add(vmin, vavg, vmax, iavg, imax, n=n_samp)
                self.last_pwr_txt = f"V60 {vavg:.2f}V" + (f" {iavg:.0f}mA" if iavg is not None else "")
            self._refresh_gpio_card()
        elif t == "env":
            self.last_env = ev
            temp, rh = ev.get("temp"), ev.get("rh")
            self.card_temp.set_value(f"{temp:.2f} °C" if temp is not None else "--", "AHT20-F 0x38")
            self.card_rh.set_value(f"{rh:.1f} %" if rh is not None else "--", "AHT20-F 0x38")
            tilt = ev.get("tilt")
            self.card_tilt.set_value(f"{tilt:.1f}°" if tilt is not None else "--", "LIS2DH12TR")
            if ev.get("ax") is not None:
                self.card_xyz.set_value(f"{ev['ax']:+.2f}, {ev['ay']:+.2f}, {ev['az']:+.2f}", "±2g HR")
            else:
                self.card_xyz.set_value("--", "未检测到 0x19")
            devs = ev.get("devs") or []
            mem = ev.get("mem")
            mem_s = f"{mem / 1048576:.2f} MB" if isinstance(mem, (int, float)) else "--"
            self.card_i2c.set_value(f"{len(devs)} 器件", f"{' '.join(devs) or '无'} · RAM {mem_s}")
            if "p24" in ev:
                self.pres24_pin = bool(ev["p24"]); _set_dot(self.dot_p24, self.pres24_pin)
            if "p60" in ev:
                self.pres60_pin = bool(ev["p60"]); _set_dot(self.dot_p60, self.pres60_pin)
            self._refresh_gpio_card()
        elif t == "cell":
            msg = ev.get("msg", "")
            if msg == "status" or "up" in ev:
                self.last_cell = ev
                up = bool(ev.get("up"))
                rssi = ev.get("rssi")
                net = ev.get("net") or "-"
                band = ev.get("band") or ""
                sub = (f"RSSI {rssi if rssi is not None else '--'} · {net} {band}\n"
                       f"已发 {ev.get('sent', 0)} · 队列 {ev.get('q', 0)} · 失败 {ev.get('fail', 0)}"
                       + (f" · err:{ev['err']}" if ev.get("err") else ""))
                mode_lbl = str(ev.get("mode") or "MQTT").upper()
                self.card_cell.set_value(f"{mode_lbl} 在线" if up else f"{mode_lbl} 离线", sub,
                                         "#3fb950" if up else "#d29922")
                self.last_cell_txt = f"4G {'在线' if up else '离线'}" + (f"({rssi})" if rssi is not None else "")
            else:
                self._log(f"4G {msg}" + (f": {ev['x']}" if "x" in ev else ""))
        elif t == "hi":
            self._log(f"板端上线 {ev.get('board')} FW v{ev.get('v')} dev={ev.get('dev')} PSRAM={ev.get('psram_mb')}MB")
        elif t == "role":
            self.last_role = ev
            self._log(f"角色 {ev.get('role')} · {ev.get('uart_mode')} · I2C={ev.get('i2c')}")
        elif t == "sys":
            if "i2c" in ev:
                self._log(f"I2C 扫描：{ev['i2c']}")
            elif "info" in ev:
                info = ev["info"] or {}
                if info.get("dual_model"):
                    self.board_model_name = str(info["dual_model"])
                self._log("SYS " + json.dumps(info, ensure_ascii=False))
        elif t in ("ctl", "ctl60", "warn", "err", "pong", "raw60", "ack"):
            if t == "ack":
                return
            self._log(f"{t.upper()} " + json.dumps({k: v for k, v in ev.items() if k not in ("t", "ms")}, ensure_ascii=False))

    def _update_dist24_line(self):
        if self.cm24 and self.cm24 > 0:
            self.dist24_line.setPos(self.cm24 / 100.0)
            self.dist24_line.setVisible(True)
        else:
            self.dist24_line.setVisible(False)

    def _autoscale(self, peak):
        if peak > self.energy_top:
            self._over += 1
            if self._over >= 2 or peak > self.energy_top * 2.5:
                self.energy_top = nice_ceiling(peak * 1.2)
                self.pw_gate.setYRange(0.0, self.energy_top, padding=0.0)
                self._over = 0
            self._low_since = None
            return
        self._over = 0
        if peak < self.energy_top * 0.2:
            if self._low_since is None:
                self._low_since = time.monotonic()
            elif time.monotonic() - self._low_since > 10.0:
                top = nice_ceiling(max(peak * 2.0, 200.0))
                if top < self.energy_top:
                    self.energy_top = top
                    self.pw_gate.setYRange(0.0, self.energy_top, padding=0.0)
                self._low_since = None
        else:
            self._low_since = None

    def _apply_cfg60(self, ev):
        self.cfg60 = dict(ev)
        self._cfg_guard = True
        try:
            if ev.get("sens") in (0, 1, 2):
                self.cmb_sens.setCurrentIndex(int(ev["sens"]))
            if ev.get("speed") in (0, 1, 2):
                self.cmb_speed60.setCurrentIndex(int(ev["speed"]))
            if ev.get("mount") in (0, 1):
                self.cmb_mount.setCurrentIndex(int(ev["mount"]))
            if ev.get("hold") is not None:
                self.spn_hold60.setValue(int(ev["hold"]))
            if ev.get("sleep_ms") is not None:
                self.spn_sleep60.setValue(max(10, int(ev["sleep_ms"])))
            if ev.get("lowpower") is not None:
                self.chk_lp60.setChecked(bool(ev["lowpower"]))
            zr = ev.get("zrange")
            if isinstance(zr, (list, tuple)) and len(zr) >= 2:
                self.zrange60 = (float(zr[0]), float(zr[1]))
                self.spn_zmin.setValue(self.zrange60[0])
                self.spn_zmax.setValue(self.zrange60[1])
            if ev.get("cloud") is not None:
                self.chk_cloud.setChecked(bool(ev["cloud"]))
            if ev.get("target") is not None:
                self.chk_target.setChecked(bool(ev["target"]))
        finally:
            self._cfg_guard = False
        if ev.get("det") is not None:
            self.det60 = (fit_boxes(ev["det"]) + [[0.0] * 6] * 4)[:4]
        if ev.get("noise") is not None:
            self.noise60 = (fit_boxes(ev["noise"]) + [[0.0] * 6] * 4)[:4]
        self._load_zone_editor()
        self._zones_dirty = [True, True, True, True]
        self._ui_dirty_60 = True
        sm = ("低", "中", "高")[ev["sens"]] if ev.get("sens") in (0, 1, 2) else "?"
        sp = ("慢", "中", "快")[ev["speed"]] if ev.get("speed") in (0, 1, 2) else "?"
        mt = ("顶装", "侧装")[ev["mount"]] if ev.get("mount") in (0, 1) else "?"
        self.lbl_cfg60.setText(
            f"配置读回：灵敏度={sm} · 速度={sp} · {mt} · 保持={ev.get('hold')}s · "
            f"休眠={ev.get('sleep_ms')}ms · LP={ev.get('lowpower')} · Z={ev.get('zrange')}"
        )

    def _apply_cfg24(self, ev):
        self.cfg24 = dict(ev)
        self._cfg_guard = True
        try:
            if ev.get("max") is not None:
                self.spn_24max.setValue(int(ev["max"]))
            if ev.get("min") is not None:
                self.spn_24min.setValue(int(ev["min"]))
            if ev.get("delay") is not None:
                self.spn_24delay.setValue(int(ev["delay"]))
            if ev.get("speed") is not None:
                self.spn_24speed.setValue(int(ev["speed"]))
            if ev.get("srate") is not None:
                self.spn_24srate.setValue(float(ev["srate"]))
            if ev.get("drate") is not None:
                self.spn_24drate.setValue(float(ev["drate"]))
            if ev.get("mode") in ("B", "A", "short"):
                self.cmb_24mode.setCurrentText(str(ev["mode"]))
            if ev.get("feats") is not None:
                self.chk_24feats.setChecked(bool(ev["feats"]))
        finally:
            self._cfg_guard = False
        trig, hold = ev.get("trig"), ev.get("hold")
        if trig and len(trig) >= GATES:
            tv = [int(v) for v in trig[:GATES]]
            hv = [int(v) for v in hold[:GATES]] if (hold and len(hold) >= GATES) else [0] * GATES
            self.trig_curve.setData(GATE_X, tv)
            self.hold_curve.setData(GATE_X, hv)
            self.gate_rvb.setYRange(0, max(max(tv), max(hv), 20) * 1.35, padding=0)
            self._sync_gate_rvb()
        self.lbl_cfg24.setText(
            f"FW {ev.get('fw') or '?'} · SN {ev.get('sn') or '?'} · 模式 {ev.get('mode') or '?'} · "
            f"门 {ev.get('min')}..{ev.get('max')} · {ev.get('srate')}Hz"
        )

    def _refresh_gpio_card(self):
        s24 = "高(1)" if self.pres24_pin is True else ("低(0)" if self.pres24_pin is False else "-")
        s60 = "高(1)" if self.pres60_pin is True else ("低(0)" if self.pres60_pin is False else "-")
        self.card_gpio.set_value(f"{s24} / {s60}", "PRES24 / PRES60")

    def _on_view_tab_changed(self, _idx):
        self._ui_dirty_60 = False
        self._last_draw_60 = time.monotonic()
        self._redraw_60()
        if _idx == 3:
            self._refresh_overview_info()

    def _redraw_24(self):
        if not self.charts24.isVisible():
            return
        if self.gates24:
            self.bars24.setOpts(height=self.gates24)
            self._autoscale(max(self.gates24))
        self._update_dist24_line()

    def _redraw_60(self):
        tab = self.view_tabs.currentIndex()
        dist_m = self.cm24 / 100.0 if (self.cm24 and self.cm24 > 0) else None
        if tab == 0:
            self.view_3d.set_data(
                cloud=self.cloud60, targets=self.targets60, det=self.det60, noise=self.noise60,
                dist24_m=dist_m, show_ring24=self.show_ring24, show_fov=self.show_fov,
            )
            self._zones_dirty[0] = False
            return

        cx = [p[0] for p in self.cloud60 if len(p) >= 3]
        tx = [p[0] for p in self.targets60 if len(p) >= 3]

        def _rect(b, ix1, ix2, iy1, iy2):
            if abs(b[ix2] - b[ix1]) < 1e-3 and abs(b[iy2] - b[iy1]) < 1e-3:
                return [], []
            x1, x2, y1, y2 = b[ix1], b[ix2], b[iy1], b[iy2]
            return [x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1]

        if tab in (1, 3):
            bundle = self.xy_top if tab == 1 else self.xy_ov
            cy = [p[1] for p in self.cloud60 if len(p) >= 3]
            ty = [p[1] for p in self.targets60 if len(p) >= 3]
            if self._zones_dirty[tab]:
                for it in bundle["fov"]:
                    it.setVisible(self.show_fov)
                for i in range(4):
                    bundle["det"][i].setData(*_rect(self.det60[i], 0, 1, 2, 3))
                    bundle["noise"][i].setData(*_rect(self.noise60[i], 0, 1, 2, 3))
                self._zones_dirty[tab] = False
            rx, ry = [], []
            if self.show_ring24 and dist_m and 0.1 < dist_m <= 8.5:
                for deg in range(-60, 61, 6):
                    rad = math.radians(deg)
                    rx.append(dist_m * math.sin(rad))
                    ry.append(dist_m * math.cos(rad))
            bundle["ring"].setData(rx, ry)
            bundle["cloud"].setData(cx, cy)
            bundle["targets"].setData(tx, ty)
        elif tab == 2:
            cz = [p[2] for p in self.cloud60 if len(p) >= 3]
            tz = [p[2] for p in self.targets60 if len(p) >= 3]
            if self._zones_dirty[2]:
                for i in range(4):
                    self.side_det[i].setData(*_rect(self.det60[i], 0, 1, 4, 5))
                    self.side_noise[i].setData(*_rect(self.noise60[i], 0, 1, 4, 5))
                if self.zrange60 is not None:
                    self.side_zmin.setPos(self.zrange60[0]); self.side_zmin.setVisible(True)
                    self.side_zmax.setPos(self.zrange60[1]); self.side_zmax.setVisible(True)
                self._zones_dirty[2] = False
            self.side_cloud.setData(cx, cz)
            self.side_targets.setData(tx, tz)

    def _redraw_prob(self):
        if not self.prob_hist or not self.pw_prob.isVisible():
            return
        tb = [t for t, pb, _, _ in self.prob_hist if pb is not None]
        vb = [pb for _, pb, _, _ in self.prob_hist if pb is not None]
        t24 = [t for t, _, p24, _ in self.prob_hist if p24 is not None]
        v24 = [p24 for _, _, p24, _ in self.prob_hist if p24 is not None]
        tl = [t for t, _, _, pl in self.prob_hist if pl is not None]
        vl = [pl for _, _, _, pl in self.prob_hist if pl is not None]
        self.curve_pb.setData(tb, vb)
        self.curve_p24.setData(t24, v24)
        self.curve_pl.setData(tl, vl)
        now_s = self.prob_hist[-1][0]
        self.pw_prob.setXRange(now_s - HISTORY_S, now_s + 2.0, padding=0.0)



    def _tick_ui(self):
        # 24G status pill (st 0/1 = 无人, 2/3 = 有人)
        occ24 = None if self.st24 is None else (self.st24 in (2, 3))
        if self.st24 is None:
            self.lbl_24.setText("24G --")
            _set_pill_style(self.pill_24, "#1b232e", "#2a3442")
        else:
            st_s = ST_TEXT.get(self.st24, f"st={self.st24}")
            p_s = f" p={self.p24_val:.2f}" if self.p24_val is not None else ""
            d_s = f" {self.cm24 / 100:.2f}m" if self.cm24 > 0 else ""
            self.lbl_24.setText(f"24G {st_s}{d_s}{p_s}")
            _set_pill_style(self.pill_24, "#3b2314" if occ24 else "#12261e",
                            "#fb923c" if occ24 else "#2ea043")

        # 60G status pill
        occ60 = any(self.area60) if self.has_area60 else None
        if occ60 is None:
            self.lbl_60.setText("60G --")
            _set_pill_style(self.pill_60, "#1b232e", "#2a3442")
        else:
            self.lbl_60.setText(f"60G {'有人' if occ60 else '无人'}")
            _set_pill_style(self.pill_60, "#3b2314" if occ60 else "#12261e",
                            "#fb923c" if occ60 else "#2ea043")

        # Fusion pill & card
        fst, _, detail = self.fusion.evaluate(
            occ24, occ60,
            p_dual=self.p_board_val, p24=self.p24_val, src=self.p_src,
        )
        fmap = {
            "present": ("有人", "#3b2314", "#fb923c", "#fed7aa"),
            "absent": ("无人", "#12261e", "#2ea043", "#aff5b4"),
            "suspect": ("待确认", "#3a2f14", "#d29922", "#fde68a"),
            "unknown": ("--", "#1b232e", "#2a3442", "#9fb0c3"),
        }
        ftxt, fbg, fbd, fcol = fmap[fst]
        pf_s = f" p={self.p_board_val:.2f}" if (self.fusion.mode == "board_dual" and self.p_board_val is not None) else ""
        self.lbl_fus.setText(f"融合 {ftxt}{pf_s}")
        _set_pill_style(self.pill_fus, fbg, fbd)
        self.card_fus.set_value(f"{ftxt}", detail)
        if fcol != self._last_fus_col:
            self._last_fus_col = fcol
            self.card_fus.lbl_val.setStyleSheet(
                f"color:{fcol}; font-size:20px; font-weight:bold; border:none; background:transparent;"
            )

        # Truth label
        lbl = self.session.marks.label_at(self.last_ts) if self.session else None
        if lbl is None:
            self.lbl_truth.setText("标注 --")
            _set_pill_style(self.pill_truth, "#1b232e", "#3b4252")
        elif lbl == 1:
            self.lbl_truth.setText("标注 有人")
            _set_pill_style(self.pill_truth, "#3b1f47", "#a78bfa")
        else:
            self.lbl_truth.setText("标注 无人")
            _set_pill_style(self.pill_truth, "#162938", "#38bdf8")

        # FPS & top chip
        now = time.monotonic()
        while self.fps_times and now - self.fps_times[0] > 3.0:
            self.fps_times.popleft()
        fps = len(self.fps_times) / 3.0
        self.lbl_chip.setText(f"{self.last_pwr_txt} · {self.last_cell_txt} · {fps:.1f} FPS")

        # Overview info summary (only rebuild when Overview tab is active)
        if self.view_tabs.currentIndex() == 3:
            self._refresh_overview_info()

        # Model status
        if self.model is not None:
            warm = "就绪" if self.model.warmed() else f"预热 {self.model.pushed}/{self.model.warm_frames}"
            pl_s = f"p={self.plocal:.3f}" if self.plocal is not None else "p=--"
            st_s = "有人" if self.model.last_state is True else ("无人" if self.model.last_state is False else "--")
            self.lbl_model.setText(f"{self.model.name} [{warm}] · {pl_s} · 判定 {st_s}")

    def _refresh_overview_info(self):
        env = self.last_env
        cell = self.last_cell
        role = self.last_role
        t_s = f"{env['temp']:.2f}°C" if env.get("temp") is not None else "--"
        rh_s = f"{env['rh']:.1f}%" if env.get("rh") is not None else "--"
        tl_s = f"{env['tilt']:.1f}°" if env.get("tilt") is not None else "--"
        devs_s = ", ".join(env.get("devs") or []) or "--"
        c_up = "在线" if cell.get("up") else ("离线" if cell else "--")
        c_net = f"{cell.get('net', '-')} {cell.get('band', '')}".strip() if cell else "--"
        c_stat = f"RSSI {cell.get('rssi', '--')} · 发 {cell.get('sent', 0)} / 队 {cell.get('q', 0)} / 败 {cell.get('fail', 0)}" if cell else "--"
        bm_s = self.board_model_name or ("dual" if self.p_src == "dual" else "24g-nn")
        self.lbl_ov_info.setText(
            f"模式：{role.get('role', '--')} ({role.get('uart_mode', '--')})   I2C：{devs_s}\n"
            f"板端模型：{bm_s}   当前源：{self.p_src or '--'}\n"
            f"环境：温度 {t_s} · 湿度 {rh_s} · 倾角 {tl_s}\n"
            f"电源：{self.last_pwr_txt} · 欠压累计 {self.vlow_total}\n"
            f"4G / 上行：{c_up} · {c_net}\n"
            f"统计：{c_stat}"
        )

    # ---- Controls ----

    def _apply_60_to_board(self):
        cmds = [
            ("sens", SENS_KEYS[self.cmb_sens.currentIndex()]),
            ("speed", SPEED_KEYS[self.cmb_speed60.currentIndex()]),
            ("mount", MOUNT_KEYS[self.cmb_mount.currentIndex()]),
            ("hold", int(self.spn_hold60.value())),
            ("sleep", int(self.spn_sleep60.value())),
            ("lowpower", bool(self.chk_lp60.isChecked())),
            ("zrange", [round(self.spn_zmin.value(), 3), round(self.spn_zmax.value(), 3)]),
        ]
        for cmd, val in cmds:
            self._send({"c": "60", "cmd": cmd, "v": val})

    def _load_zone_editor(self):
        aid = self.cmb_zone.currentIndex()
        box = self.det60[aid - 4] if aid >= 4 else self.noise60[aid]
        for i, sb in enumerate(self.spn_zone):
            sb.blockSignals(True)
            sb.setValue(float(box[i]) if i < len(box) else 0.0)
            sb.blockSignals(False)

    def _send_zone(self):
        aid = self.cmb_zone.currentIndex()
        vals = [round(sb.value(), 3) for sb in self.spn_zone]
        self._send({"c": "60", "cmd": "area", "v": [aid] + vals})

    def _send_raw60(self):
        hx = self.ed_raw60.text().strip()
        if hx:
            self._send({"c": "60", "cmd": "raw", "v": hx})

    def _apply_24_to_board(self):
        mx = int(self.spn_24max.value())
        mn = min(int(self.spn_24min.value()), mx - 1)
        self.spn_24min.setValue(mn)
        params = {
            "max": mx, "min": mn, "delay": int(self.spn_24delay.value()),
            "srate": round(self.spn_24srate.value(), 1),
            "drate": round(self.spn_24drate.value(), 1),
            "speed": int(self.spn_24speed.value()),
        }
        self._send({"c": "24", "cmd": "params", "v": params})
        self._send({"c": "24", "cmd": "mode", "v": self.cmb_24mode.currentText()})
        self._send({"c": "24", "cmd": "feats", "v": bool(self.chk_24feats.isChecked())})

    def _toggle_pwr(self, on):
        self.pwr_on = bool(on)
        self._send({"c": "sys", "cmd": "pwr", "v": self.pwr_on})

    def _on_fusion_change(self):
        key = self.cmb_fusion.currentData()
        if key:
            self.fusion.set_mode(key)
            self._tick_ui()

    def _set_ring24(self, on):
        self.show_ring24 = bool(on)
        for chk in (self.chk_ring60, self.chk_ring_fus):
            if chk.isChecked() != self.show_ring24:
                chk.blockSignals(True); chk.setChecked(self.show_ring24); chk.blockSignals(False)
        self._redraw_60()

    def _set_fov(self, on):
        self.show_fov = bool(on)
        self._zones_dirty = [True, True, True, True]
        self._redraw_60()

    def _send_raw_json(self):
        txt = self.ed_json.text().strip()
        if not txt:
            return
        try:
            obj = json.loads(txt)
        except Exception as exc:
            self._log(f"JSON 语法错误：{exc}")
            return
        self._send(obj)
        self.ed_json.clear()

    # ---- Session / Marks / Notes / Baseline ----

    def _open_session(self, root, record=True):
        new_sess = DualSession(root, record=record)
        with self._session_lock:
            old_sess = self.session
            self.session = new_sess
        if old_sess is not None:
            if self.reader is not None:
                old_sess.update_rx_stats(self.reader.stats)
            old_sess.close()
        self.lbl_sdir.setText(f"目录：{self.session.dir}")
        self.btn_rec.setText("暂停记录 (R)" if record else "继续记录 (R)")
        self._rebuild_mark_lines()
        self._refresh_recent()
        self._log(f"会话目录：{self.session.dir} (record={record})")

    def _new_session(self):
        if self.replay_mode:
            self._log("回放模式下无法新开录制段")
            return
        self.baseline_buf = None
        self.btn_base.setText("采底噪 (B)")
        self.prob_hist.clear()
        self._open_session(self._default_session_dir("sim" if self.sim else "live"), record=True)

    def _toggle_record(self):
        if self.session is None or self.replay_mode:
            return
        self.session.recording = not self.session.recording
        self.btn_rec.setText("暂停记录 (R)" if self.session.recording else "继续记录 (R)")
        self._log("录制：" + ("继续" if self.session.recording else "已暂停"))

    def _mark(self, kind):
        if self.session is None:
            return
        if self.session.marks.add(self.last_ts, kind):
            self._rebuild_mark_lines()
            self._refresh_recent()
            self._tick_ui()
            self._log(f"打点：{'有人' if kind == 'enter' else '无人'} @ {time.strftime('%H:%M:%S', time.localtime(self.last_ts / 1000))}")

    def _toggle_mark(self):
        if self.session is None:
            return
        cur = self.session.marks.label_at(self.last_ts)
        self._mark("leave" if cur == 1 else "enter")

    def _undo_mark(self):
        if self.session is None:
            return
        item = self.session.marks.undo()
        if item:
            self._rebuild_mark_lines()
            self._refresh_recent()
            self._tick_ui()
            self._log(f"已撤销打点：{item[1]}")

    def _focus_note(self):
        self.ctrl_tabs.setCurrentIndex(1)
        self.ed_note.setFocus()

    def _add_note(self):
        if self.session is None:
            return
        txt = self.ed_note.text().strip()
        if txt and self.session.notes.add(self.last_ts, txt):
            self.ed_note.clear()
            self._refresh_recent()
            self._log(f"备注：{txt}")

    def _rebuild_mark_lines(self):
        for ln in self.mark_lines:
            self.pw_prob.removeItem(ln)
        self.mark_lines.clear()
        if self.session is None:
            return
        for ts, kind in self.session.marks.marks[-80:]:
            col = "#fb923c" if kind == "enter" else "#3fb950"
            ln = pg.InfiniteLine(pos=ts / 1000.0, angle=90, pen=pg.mkPen(col, width=1.1, style=DashLine))
            self.pw_prob.addItem(ln)
            self.mark_lines.append(ln)

    def _refresh_recent(self):
        if self.session is None:
            return
        items = [(ts, f"[{'有人' if k == 'enter' else '无人'}]") for ts, k in self.session.marks.marks[-5:]]
        items += [(ts, f"备注: {tx}") for ts, tx in self.session.notes.notes[-5:]]
        items.sort(reverse=True)
        if not items:
            self.lbl_recent.setText("最近打点/备注：无")
            return
        lines = [f"{time.strftime('%H:%M:%S', time.localtime(ts / 1000))} {s}" for ts, s in items[:6]]
        self.lbl_recent.setText("最近打点/备注：\n" + "\n".join(lines))

    def _toggle_baseline(self):
        if self.session is None:
            return
        if self.baseline_buf is None:
            self.baseline_buf = []
            self.btn_base.setText("停止底噪 (0帧)")
            self._log("开始采集空房底噪（建议 ≥60 帧）")
        else:
            buf = self.baseline_buf
            self.baseline_buf = None
            self.btn_base.setText("采底噪 (B)")
            try:
                path, data = self.session.save_baseline(buf)
                self._log(f"底噪已保存：{path} ({data['frames']}帧, {data['seconds']}s)")
            except Exception as exc:
                self._log(f"底噪保存失败：{exc}")

    def _export_train(self):
        if self.session is None:
            return
        self.session.flush()
        try:
            out, pos, neg, drop = feature_export(self.session.raw_path, self.session.marks.path)
            self._log(f"已导出 {out}（有人 {pos} / 无人 {neg} / 丢弃 {drop}）")
        except Exception as exc:
            self._log(f"导出失败：{exc}")

    # ---- Model & Camera ----

    def _refresh_models(self):
        has_torch = modelreg.torch_available()
        self.cmb_model.blockSignals(True)
        self.cmb_model.clear()
        self.cmb_model.addItem("（不使用本地模型）", None)
        for it in modelreg.list_models():
            if not it["ok"]:
                continue
            need_t = it["arch"] != "lr" and not has_torch
            label = it["name"] + (" [需 torch]" if need_t else "")
            self.cmb_model.addItem(label, str(it["path"]))
            if need_t:
                mi = self.cmb_model.model().item(self.cmb_model.count() - 1)
                if mi is not None:
                    mi.setEnabled(False)
        self.cmb_model.blockSignals(False)

    def _on_model_combo(self):
        path = self.cmb_model.currentData()
        if not path:
            self.model = None
            self.plocal = None
            self.lbl_model.setText("未加载模型")
            return
        self._load_model_path(path)

    def _browse_model(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择 radar-model/1 JSON", str(modelreg.MODELS_DIR), "JSON (*.json)")
        if p:
            self._load_model_path(p)

    def _load_model_path(self, path):
        try:
            m = modelreg.load(path)
            m.use_tracker = self.chk_hyst.isChecked()
            self.model = m
            self.lbl_model.setText(f"已加载 {m.name} ({m.feature}/{m.arch})")
            self._log(f"加载本地模型：{m.name} ({modelreg.describe(m.doc)})")
        except Exception as exc:
            self.lbl_model.setText(f"加载失败：{exc}")
            self._log(f"模型加载失败：{exc}")

    def _on_hyst_toggle(self, on):
        if self.model is not None:
            self.model.use_tracker = bool(on)
            self.model.reset_tracker()

    def _refresh_cameras(self):
        self.cmb_cam.clear()
        for src, label in cam_mod.list_cameras():
            self.cmb_cam.addItem(label, src)

    def _toggle_camera(self):
        if self.cam_thread is not None:
            self._stop_camera()
            return
        src = self.cmb_cam.currentData() or self.cmb_cam.currentText().strip()
        if not src:
            self.lbl_cam.setText("未选择摄像头或 URL")
            return
        self._start_camera(src)

    def _start_camera(self, src):
        self._stop_camera()
        self.cam_stop = threading.Event()
        self.cam_thread = cam_mod.CameraSnapper(
            src, self.args.camera_interval,
            lambda: self.session.dir if self.session else None,
            self.q, self.cam_stop, size=self.args.camera_size,
        )
        self.cam_thread.start()
        self.btn_cam.setText("停止抓拍 (V)")
        self.lbl_cam.setText(f"抓拍中：{src}")

    def _stop_camera(self):
        if self.cam_stop is not None:
            self.cam_stop.set()
        if self.cam_thread is not None:
            self.cam_thread.join(timeout=1.0)
        self.cam_thread = None
        self.cam_stop = None
        self.btn_cam.setText("开始抓拍 (V)")

    # ---- Replay ----

    def _browse_replay(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择会话目录", os.path.join(PC_DIR, "sessions"))
        if d:
            self._start_replay(d)

    def _start_replay(self, path):
        try:
            rows, sdir, kind = load_replay(path)
        except Exception as exc:
            self._log(f"打开回放失败：{exc}")
            return
        if not rows:
            self._log("回放数据为空")
            return
        if self.sim is not None:
            self.timer_sim.stop(); self.sim = None
        self._disconnect_serial()
        self._open_session(sdir, record=False)
        self.replay_rows = rows
        self.replay_idx = 0
        self.replay_paused = False
        self.replay_mode = True
        self.replay_anchor_wall = time.monotonic()
        self.replay_anchor_ts = rows[0]["ts"]
        self.prob_hist.clear()
        if self.model is not None:
            self.model.reset()
        self.sld_replay.setRange(0, max(0, len(rows) - 1))
        self.sld_replay.setValue(0)
        self.btn_rplay.setText("暂停 (P)")
        self.replay_bar.setVisible(True)
        self._log(f"开始回放 ({kind})：{sdir} · {len(rows)} 条事件")

    def _step_replay(self):
        elapsed_ms = (time.monotonic() - self.replay_anchor_wall) * 1000.0 * self.replay_speed
        target_ts = self.replay_anchor_ts + elapsed_ms
        n = len(self.replay_rows)
        fed = 0
        while self.replay_idx < n and self.replay_rows[self.replay_idx]["ts"] <= target_ts and fed < 120:
            row = self.replay_rows[self.replay_idx]
            self._on_event(row["ev"], row["ts"], record=False)
            self.replay_idx += 1
            fed += 1
        self.sld_replay.setValue(max(0, self.replay_idx - 1))
        self.lbl_rcur.setText(f"{self.replay_idx}/{n}")
        if self.replay_idx >= n:
            self.replay_paused = True
            self.btn_rplay.setText("播放 (P)")

    def _toggle_replay_pause(self):
        if not self.replay_mode or not self.replay_rows:
            return
        if self.replay_idx >= len(self.replay_rows):
            self.replay_idx = 0
            self.prob_hist.clear()
            if self.model is not None:
                self.model.reset()
        self.replay_paused = not self.replay_paused
        if not self.replay_paused:
            self.replay_anchor_wall = time.monotonic()
            self.replay_anchor_ts = self.replay_rows[min(self.replay_idx, len(self.replay_rows) - 1)]["ts"]
        self.btn_rplay.setText("播放 (P)" if self.replay_paused else "暂停 (P)")

    def _on_replay_seek(self):
        self._slider_drag = False
        if not self.replay_rows:
            return
        idx = self.sld_replay.value()
        if idx < self.replay_idx:
            self.prob_hist.clear()
            if self.model is not None:
                self.model.reset()
        self.replay_idx = idx
        self.replay_anchor_wall = time.monotonic()
        self.replay_anchor_ts = self.replay_rows[idx]["ts"]
        row = self.replay_rows[idx]
        self._on_event(row["ev"], row["ts"], record=False)
        self.lbl_rcur.setText(f"{idx}/{len(self.replay_rows)}")

    def _on_replay_speed(self):
        sp = self.cmb_replay_speed.currentData()
        if sp:
            if self.replay_mode and self.replay_rows and self.replay_idx < len(self.replay_rows):
                self.replay_anchor_wall = time.monotonic()
                self.replay_anchor_ts = self.replay_rows[self.replay_idx]["ts"]
            self.replay_speed = float(sp)

    # ---- Export & Lifecycle ----

    def _save_shot(self):
        dst = os.path.join(self.session.dir if self.session else PC_DIR,
                           f"shot-{time.strftime('%H%M%S')}.png")
        self.grab().save(dst)
        self._log(f"截图已保存：{dst}")

    def _auto_shot(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._sync_gate_rvb()
        self._tick_ui()
        QtWidgets.QApplication.processEvents()
        ok = self.grab().save(path)
        print(f"shot saved={ok} path={path}")
        self.close()

    def _export_log(self):
        dst = os.path.join(self.session.dir if self.session else PC_DIR,
                           f"log-{time.strftime('%H%M%S')}.txt")
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(self.log.toPlainText())
        self._log(f"日志已导出：{dst}")

    def closeEvent(self, event):
        self._stop_camera()
        reader_stats = dict(self.reader.stats) if self.reader is not None else None
        self._disconnect_serial()
        with self._session_lock:
            sess = self.session
            self.session = None
        if sess is not None:
            if reader_stats:
                sess.update_rx_stats(reader_stats)
            sess.close()
        super().closeEvent(event)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RADARHUB_R7 双雷达 PC 上位机")
    ap.add_argument("--port", default=None, help="串口设备路径或 ble://<名称/地址>")
    ap.add_argument("--ble", action="store_true", help="通过 BLE 无线连接 R7-01")
    ap.add_argument("--baud", type=int, default=115200, help="波特率")
    ap.add_argument("--dir", default=None, help="指定会话输出目录")
    ap.add_argument("--sim", action="store_true", help="离线模拟模式")
    ap.add_argument("--replay", default=None, help="回放会话目录或 raw.jsonl/raw.csv")
    ap.add_argument("--shot", default=None, help="延迟截图后自动退出")
    ap.add_argument("--shot-delay", type=float, default=2.5, help="截图延迟秒数")
    ap.add_argument("--size", default="1360x840", help="窗口尺寸 WxH")
    ap.add_argument("--view", choices=("3d", "top", "side", "overview"), default="3d", help="初始主视图")
    ap.add_argument("--tab", type=int, choices=(0, 1, 2, 3), default=0, help="初始右侧控制标签")
    ap.add_argument("--only60", action="store_true", help="仅显示 60G 界面")
    ap.add_argument("--model", default=None, help="启动时加载的 radar-model/1 JSON")
    ap.add_argument("--camera", default=None, help="启动时开启的摄像头源/URL")
    ap.add_argument("--camera-interval", type=float, default=2.0, help="抓拍间隔秒数")
    ap.add_argument("--camera-size", default=None, help="抓拍分辨率 WxH")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    enable_hidpi()
    pg.setConfigOptions(antialias=True)
    app = QtWidgets.QApplication(sys.argv)
    app.setFont(QtGui.QFont("PingFang SC" if sys.platform == "darwin" else "Noto Sans CJK SC", 12))
    app.setStyleSheet(DARK_QSS)
    win = DualStudio(args)
    try:
        w, h = [int(x) for x in args.size.lower().split("x", 1)]
    except Exception:
        w, h = 1360, 840
    win.resize(w, h)
    win.show()
    return exec_app(app)


if __name__ == "__main__":
    raise SystemExit(main())
