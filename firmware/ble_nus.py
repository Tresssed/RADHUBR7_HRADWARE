"""ESP32-S3 BLE NUS（Nordic UART Service）无线调试通道。

- 仅当上位机经 BLE 连接时才转发数据，未连接时零额外开销，不影响 USB-CDC 全量采集与 4G 上云。
- 面向高实时性上位机显示做无阻塞轻量化裁剪：
    * d（24G + 双雷达 ML）：全速 8 Hz，剔除 66 维 f 数组（保留 p / p24 / src / cm / 16 门能量 g）
    * p60 / t60：限频 4 Hz，点云截前 20 点（2 位小数），兼顾流畅 3D/2D 与低丢包
    * a60：四区变化即发，稳态 2 Hz
    * pwr（4 Hz）/ env / cell / sys / ctl / cfg / hb：全量即时转发
- 下行 RX 特征支持与 USB 串口完全一致的 JSON 控制指令。
"""

import json
import struct
import time

try:
    import bluetooth
except ImportError:
    bluetooth = None

_IRQ_CENTRAL_CONNECT = 1
_IRQ_CENTRAL_DISCONNECT = 2
_IRQ_GATTS_WRITE = 3
_IRQ_MTU_EXCHANGED = 21

_FLAG_WRITE_NO_RESPONSE = 0x0004
_FLAG_WRITE = 0x0008
_FLAG_NOTIFY = 0x0010

_NUS_UUID = bluetooth.UUID("6E400001-B5A3-F393-E0A9-E50E24DCCA9E") if bluetooth else None
_NUS_RX = (bluetooth.UUID("6E400002-B5A3-F393-E0A9-E50E24DCCA9E"),
           _FLAG_WRITE | _FLAG_WRITE_NO_RESPONSE) if bluetooth else None
_NUS_TX = (bluetooth.UUID("6E400003-B5A3-F393-E0A9-E50E24DCCA9E"),
           _FLAG_NOTIFY) if bluetooth else None
_NUS_SERVICE = (_NUS_UUID, (_NUS_TX, _NUS_RX)) if bluetooth else None


def _adv_payload(name=None, services=None):
    payload = bytearray()

    def _append(adv_type, value):
        payload.append(len(value) + 1)
        payload.append(adv_type)
        payload.extend(value)

    if name:
        _append(0x01, struct.pack("B", 0x06))  # LE General Discoverable + BR/EDR Not Supported
        _append(0x09, name.encode("utf-8")[:20])
    if services:
        for uuid in services:
            b = bytes(uuid)
            if len(b) == 2:
                _append(0x03, b)
            elif len(b) == 16:
                _append(0x07, b)
    return bytes(payload)


class BleNus:
    """非阻塞 BLE NUS 透传服务（供 out.py 旁路推送与 main.py 接收控制命令）。"""

    def __init__(self, name="R7-01", p60_ms=330, t60_ms=330, a60_ms=500, max_pts=10):
        self.ok = False
        self.name = str(name or "R7-01")[:18]
        self.p60_ms = int(p60_ms)
        self.t60_ms = int(t60_ms)
        self.a60_ms = int(a60_ms)
        self.max_pts = int(max_pts)

        self._ble = None
        self._tx_h = None
        self._rx_h = None
        self._conns = set()
        self._mtu = 20
        self._conn_ms = 0
        self._rx_buf = bytearray()
        self._rx_lines = []
        self._last_p60 = 0
        self._last_t60 = 0
        self._last_a60 = 0
        self._last_ar = None
        self.tx_drops = 0

        if bluetooth is None:
            return
        try:
            ble = bluetooth.BLE()
            ble.active(True)
            try:
                ble.config(gap_name=self.name)
            except Exception:
                pass
            try:
                ble.config(mtu=247)
            except Exception:
                pass
            ble.irq(self._irq)
            ((tx_h, rx_h),) = ble.gatts_register_services((_NUS_SERVICE,))
            try:
                ble.gatts_set_buffer(rx_h, 512, False)
            except Exception:
                pass
            self._ble = ble
            self._tx_h = tx_h
            self._rx_h = rx_h
            self._adv_data = _adv_payload(name=self.name)
            self._resp_data = _adv_payload(services=(_NUS_UUID,))
            self._advertise()
            self.ok = True
        except Exception:
            self.ok = False

    @property
    def connected(self):
        return bool(self._conns)

    def _advertise(self, interval_us=250000):
        if self._ble is None:
            return
        try:
            self._ble.gap_advertise(
                interval_us,
                adv_data=self._adv_data,
                resp_data=self._resp_data,
            )
        except Exception:
            pass

    def _irq(self, event, data):
        if event == _IRQ_CENTRAL_CONNECT:
            conn_handle, _, _ = data
            self._conns.add(conn_handle)
            self._mtu = 20
            self._conn_ms = time.ticks_ms()
            try:
                self._ble.gattc_exchange_mtu(conn_handle)
            except Exception:
                pass
        elif event == _IRQ_CENTRAL_DISCONNECT:
            conn_handle, _, _ = data
            self._conns.discard(conn_handle)
            if not self._conns:
                self._advertise()
        elif event == _IRQ_MTU_EXCHANGED:
            _, mtu = data
            if mtu and mtu > 23:
                self._mtu = min(int(mtu) - 3, 240)
        elif event == _IRQ_GATTS_WRITE:
            conn_handle, attr_handle = data
            if attr_handle == self._rx_h:
                try:
                    raw = self._ble.gatts_read(self._rx_h)
                except Exception:
                    return
                if not raw:
                    return
                self._rx_buf.extend(raw)
                if len(self._rx_buf) > 2048:
                    self._rx_buf = bytearray()
                    return
                while True:
                    idx = self._rx_buf.find(b"\n")
                    if idx < 0:
                        break
                    line_b = bytes(self._rx_buf[:idx])
                    self._rx_buf = bytearray(self._rx_buf[idx + 1:])
                    try:
                        line = line_b.decode("utf-8").strip()
                    except Exception:
                        line = ""
                    if line and len(self._rx_lines) < 16:
                        self._rx_lines.append(line)

    def lines(self):
        if not self._rx_lines:
            return []
        out = self._rx_lines
        self._rx_lines = []
        return out

    def _slim_obj(self, obj):
        t = obj.get("t")
        now = time.ticks_ms()
        if t == "d":
            if "f" in obj:
                slim = {}
                for k, v in obj.items():
                    if k != "f":
                        slim[k] = v
                return slim
            return obj
        if t == "p60":
            if time.ticks_diff(now, self._last_p60) < self.p60_ms:
                return None
            self._last_p60 = now
            pc = obj.get("pc") or []
            if len(pc) > self.max_pts:
                pc = pc[:self.max_pts]
            slim_pc = [[round(p[0], 2), round(p[1], 2), round(p[2], 2)]
                       for p in pc if len(p) >= 3]
            return {
                "t": "p60",
                "ms": obj.get("ms"),
                "n": obj.get("n", len(slim_pc)),
                "pc": slim_pc,
                "dev": obj.get("dev"),
                "r": obj.get("r"),
            }
        if t == "t60":
            if time.ticks_diff(now, self._last_t60) < self.t60_ms:
                return None
            self._last_t60 = now
            return obj
        if t == "a60":
            ar = obj.get("ar")
            if ar == self._last_ar and time.ticks_diff(now, self._last_a60) < self.a60_ms:
                return None
            self._last_ar = list(ar) if isinstance(ar, list) else ar
            self._last_a60 = now
            return obj
        return obj

    def send_obj(self, obj, seq):
        if not self.ok or not self._conns:
            return
        # 连接后前 250 ms 等待 MTU 协商完成，避免按 20 B 小包塞满 NimBLE 缓冲
        if self._mtu < 100 and time.ticks_diff(time.ticks_ms(), self._conn_ms) < 250:
            return
        slim = self._slim_obj(obj)
        if slim is None:
            return
        try:
            s = json.dumps(slim)
            if len(s) > 2 and s[0] == "{":
                payload = ('{"seq":%d,%s\n' % (seq, s[1:])).encode("utf-8")
            else:
                payload = (s + "\n").encode("utf-8")
        except Exception:
            return
        step = self._mtu if self._mtu >= 20 else 20
        n = len(payload)
        for conn in list(self._conns):
            pos = 0
            failed = False
            while pos < n:
                end = pos + step
                try:
                    self._ble.gatts_notify(conn, self._tx_h, payload[pos:end])
                except Exception:
                    self.tx_drops += 1
                    failed = True
                    break
                pos = end
            if failed and pos > 0:
                # 补发换行分隔，避免把下一帧拼到半截 JSON 上
                try:
                    self._ble.gatts_notify(conn, self._tx_h, b"\n")
                except Exception:
                    pass
