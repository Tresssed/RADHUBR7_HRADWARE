"""跨平台 pyserial 串口读写线程（macOS / Linux / Windows）。

关键细节：
  - ESP32-S3 原生 USB-CDC（usbmodem / ttyACM / VID 0x303A）在 macOS 下需要
    DTR=True, RTS=False 才能正常向外吐出 TX 数据且不触发复位。
  - CH340 / CP2102 等 USB-UART 桥接芯片保持 DTR=False, RTS=False，避免接上复位。
"""

import json
import queue
import sys
import threading
import time

import serial
from serial.tools import list_ports


def is_native_usb(device, vid=None):
    if vid == 0x303A:
        return True
    dev = (device or "").lower()
    return ("usbmodem" in dev) or ("ttyacm" in dev)


def list_candidate_ports():
    """返回 [(device, label, priority)]，原生 USB-CDC 优先。"""
    out = []
    for p in list_ports.comports():
        dev = p.device
        dl = dev.lower()
        # macOS 跳过 /dev/tty.* 重复项及蓝牙串口
        if sys.platform == "darwin" and (dl.startswith("/dev/tty.") or "bluetooth" in dl or "debug-console" in dl):
            continue
        desc = (p.description or "").strip()
        if desc.lower() == "n/a":
            desc = ""
        if is_native_usb(dev, p.vid):
            prio = 0
            tag = "USB-CDC"
        elif ("usbserial" in dl) or ("ttyusb" in dl) or ("wch" in dl) or ("slab" in dl) or ("ch340" in desc.lower()) or ("cp210" in desc.lower()):
            prio = 1
            tag = "UART"
        elif sys.platform.startswith("win") and dl.startswith("com"):
            prio = 2
            tag = "COM"
        else:
            prio = 3
            tag = ""
        parts = [dev]
        if tag:
            parts.append("[%s]" % tag)
        if desc and desc not in dev:
            parts.append(desc[:28])
        out.append((dev, " ".join(parts), prio))
    out.sort(key=lambda item: (item[2], item[0]))
    return out


def pick_port():
    cands = list_candidate_ports()
    if cands:
        return cands[0][0]
    if sys.platform == "darwin":
        return "/dev/cu.usbmodem1101"
    if sys.platform.startswith("win"):
        return "COM3"
    return "/dev/ttyACM0"


def _vid_of(port):
    try:
        for p in list_ports.comports():
            if p.device == port:
                return p.vid
    except Exception:
        pass
    return None


class Reader(threading.Thread):
    """非阻塞 JSON-line 串口读写线程，支持断线自动重连、热切换与零丢帧直写回调。"""

    MAX_BUF = 2 * 1024 * 1024

    def __init__(self, port, baud, out_queue, stop_event, on_raw_event=None):
        super().__init__(daemon=True)
        self.port = port
        self.baud = int(baud)
        self.q = out_queue
        self.stop_event = stop_event
        self.on_raw_event = on_raw_event
        self._ser = None
        self._wlock = threading.Lock()
        self.stats = {
            "rx_count": 0,
            "seq_gaps": 0,
            "parse_errors": 0,
            "buf_overflows": 0,
            "ui_drops": 0,
        }
        self._last_seq = None

    def _put(self, obj):
        try:
            self.q.put_nowait(obj)
        except queue.Full:
            self.stats["ui_drops"] += 1

    def _emit_stats(self, alert=False):
        st = dict(self.stats)
        st["t"] = "_rx_stats"
        st["alert"] = bool(alert)
        self._put(st)

    def is_open(self):
        with self._wlock:
            return self._ser is not None and bool(self._ser.is_open)

    def _open(self):
        vid = _vid_of(self.port)
        native = is_native_usb(self.port, vid)
        ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = self.baud
        ser.bytesize = serial.EIGHTBITS
        ser.parity = serial.PARITY_NONE
        ser.stopbits = serial.STOPBITS_ONE
        ser.timeout = 0.01
        ser.write_timeout = 1.0
        ser.rtscts = False
        ser.dsrdtr = False
        if native:
            ser.dtr = True
            ser.rts = False
        else:
            ser.dtr = False
            ser.rts = False
        try:
            if not sys.platform.startswith("win"):
                ser.exclusive = True
        except Exception:
            pass
        ser.open()
        try:
            ser.reset_input_buffer()
        except Exception:
            pass
        return ser

    def send(self, obj):
        payload = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._wlock:
            if self._ser is None or not self._ser.is_open:
                return False
            try:
                self._ser.write(payload)
                self._ser.flush()
                return True
            except Exception:
                return False

    def run(self):
        last_err = None
        while not self.stop_event.is_set():
            ser = None
            try:
                ser = self._open()
                with self._wlock:
                    self._ser = ser
                last_err = None
                self._last_seq = None
                self._put({"t": "_open", "port": self.port, "baud": self.baud})
                buf = bytearray()
                first_line_discarded = False
                last_stats_t = time.monotonic()
                while not self.stop_event.is_set():
                    try:
                        waiting = ser.in_waiting
                        chunk = ser.read(waiting if waiting > 0 else 1)
                    except Exception as exc:
                        raise exc
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > self.MAX_BUF:
                        self.stats["buf_overflows"] += 1
                        buf = bytearray(buf[-131072:])
                        self._emit_stats(alert=True)
                    while True:
                        nl = buf.find(b"\n")
                        if nl < 0:
                            break
                        line = bytes(buf[:nl]).strip()
                        del buf[:nl + 1]
                        if not line:
                            continue
                        if not line.startswith(b"{"):
                            if not first_line_discarded:
                                first_line_discarded = True
                            else:
                                self.stats["parse_errors"] += 1
                                self._emit_stats(alert=True)
                            continue
                        first_line_discarded = True
                        try:
                            obj = json.loads(line.decode("utf-8", "replace"))
                        except Exception:
                            self.stats["parse_errors"] += 1
                            self._emit_stats(alert=True)
                            continue
                        if isinstance(obj, dict) and "t" in obj:
                            rx_ts = int(time.time() * 1000)
                            self.stats["rx_count"] += 1
                            seq = obj.get("seq")
                            if isinstance(seq, int):
                                if self._last_seq is not None and seq > self._last_seq + 1:
                                    self.stats["seq_gaps"] += (seq - self._last_seq - 1)
                                    self._emit_stats(alert=True)
                                self._last_seq = seq
                            recorded = False
                            if self.on_raw_event is not None:
                                try:
                                    self.on_raw_event(rx_ts, obj)
                                    recorded = True
                                except Exception:
                                    recorded = False
                            ui_obj = dict(obj)
                            ui_obj["_rx_ts"] = rx_ts
                            ui_obj["_recorded"] = recorded
                            self._put(ui_obj)
                    now_m = time.monotonic()
                    if now_m - last_stats_t >= 5.0:
                        last_stats_t = now_m
                        self._emit_stats(alert=False)
            except Exception as exc:
                msg = str(exc)
                if msg != last_err:
                    self._put({"t": "_link", "ok": False, "msg": msg})
                    last_err = msg
                if self.stop_event.wait(1.0):
                    break
            finally:
                with self._wlock:
                    self._ser = None
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass
        self._put({"t": "_closed", "port": self.port})
