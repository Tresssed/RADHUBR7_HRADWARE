"""跨平台 BLE NUS（Nordic UART Service）无线读写线程（基于 bleak）。

与 serial_link.Reader 保持完全一致的接口与队列事件格式：
  - 连接目标格式：'ble://<address_or_name>'（例如 'ble://AA:BB:CC:DD:EE:FF' 或 'ble://R7-01'）
  - 支持断线自动重连、MTU 分片下行命令、零阻塞直写录制回调 on_raw_event。
"""

import asyncio
import json
import queue
import threading
import time

NUS_SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
NUS_RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
NUS_TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

try:
    from bleak import BleakClient, BleakScanner
    BLE_AVAILABLE = True
except ImportError:
    BleakClient = None
    BleakScanner = None
    BLE_AVAILABLE = False


def is_ble_target(port):
    return isinstance(port, str) and port.lower().startswith("ble://")


def strip_ble_prefix(port):
    if is_ble_target(port):
        return port[6:].strip()
    return str(port or "").strip()


def scan_ble_devices(timeout=3.5):
    """扫描周边 BLE 设备，返回 [(target_uri, label, prio)]，R7 / NUS 设备排最前。"""
    if not BLE_AVAILABLE:
        raise RuntimeError("未安装 bleak（请执行 pip install bleak）")

    async def _scan():
        found = await BleakScanner.discover(timeout=timeout, return_adv=True)
        items = []
        for addr, pair in found.items():
            dev, adv = pair
            name = (dev.name or adv.local_name or "").strip()
            uuids = [str(u).lower() for u in (adv.service_uuids or ())]
            rssi = getattr(adv, "rssi", None)
            is_nus = NUS_SERVICE_UUID in uuids
            is_r7 = name.upper().startswith("R7") or "RADAR" in name.upper()
            if not (is_nus or is_r7 or name):
                continue
            prio = 0 if (is_nus or is_r7) else 2
            uri = "ble://%s" % dev.address
            tag = "[BLE·R7]" if (is_nus or is_r7) else "[BLE]"
            rssi_txt = (" %ddBm" % rssi) if rssi is not None else ""
            label = "%s %s (%s)%s" % (tag, name or "未命名", dev.address, rssi_txt)
            items.append((uri, label, prio, -(rssi if rssi is not None else -120)))
        items.sort(key=lambda x: (x[2], x[3], x[1]))
        return [(u, l, p) for u, l, p, _ in items]

    return asyncio.run(_scan())


class BleReader(threading.Thread):
    """与 serial_link.Reader 同接口的 BLE NUS 读写线程。"""

    MAX_BUF = 512 * 1024

    def __init__(self, target, out_queue, stop_event, on_raw_event=None):
        super().__init__(daemon=True)
        self.port = target
        self.target = strip_ble_prefix(target)
        self.q = out_queue
        self.stop_event = stop_event
        self.on_raw_event = on_raw_event
        self._tx_q = queue.Queue(maxsize=64)
        self._connected = False
        self.stats = {
            "rx_count": 0,
            "seq_gaps": 0,
            "parse_errors": 0,
            "buf_overflows": 0,
            "ui_drops": 0,
        }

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
        return self._connected

    def send(self, obj):
        if not self._connected:
            return False
        try:
            if isinstance(obj, str):
                data = (obj.strip() + "\n").encode("utf-8")
            else:
                data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
            self._tx_q.put_nowait(data)
            return True
        except Exception:
            return False

    def _resolve_device(self):
        async def _find():
            t_low = self.target.lower()
            # 地址格式直接连接或扫描匹配名称/UUID
            found = await BleakScanner.discover(timeout=3.0, return_adv=True)
            for _, (dev, adv) in found.items():
                name = (dev.name or adv.local_name or "").strip()
                uuids = [str(u).lower() for u in (adv.service_uuids or ())]
                if dev.address.lower() == t_low or (name and name.lower() == t_low):
                    return dev
                if not t_low and (NUS_SERVICE_UUID in uuids or name.upper().startswith("R7")):
                    return dev
            return self.target
        return _find()

    async def _session_loop(self):
        buf = bytearray()
        last_err = None
        last_stats_t = time.monotonic()

        def on_notify(_sender, data):
            nonlocal buf
            if not data:
                return
            buf.extend(data)
            if len(buf) > self.MAX_BUF:
                self.stats["buf_overflows"] += 1
                buf = bytearray(buf[-65536:])
                self._emit_stats(alert=True)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buf[:nl]).strip()
                del buf[:nl + 1]
                if not line or not line.startswith(b"{"):
                    continue
                try:
                    obj = json.loads(line.decode("utf-8", "replace"))
                except Exception:
                    self.stats["parse_errors"] += 1
                    continue
                if isinstance(obj, dict) and "t" in obj:
                    rx_ts = int(time.time() * 1000)
                    self.stats["rx_count"] += 1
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

        while not self.stop_event.is_set():
            try:
                dev = await self._resolve_device()
                disconnected = asyncio.Event()

                def _on_disc(_client):
                    disconnected.set()

                async with BleakClient(dev, disconnected_callback=_on_disc, timeout=10.0) as client:
                    self._connected = True
                    last_err = None
                    buf.clear()
                    # Linux BlueZ 主动触发 MTU 获取（提升到 ~247 B，单帧 1 包送达）
                    try:
                        if hasattr(client, "_backend") and hasattr(client._backend, "_acquire_mtu"):
                            await client._backend._acquire_mtu()
                    except Exception:
                        pass
                    await client.start_notify(NUS_TX_UUID, on_notify)
                    self._put({"t": "_open", "port": self.port, "baud": "BLE"})

                    mtu = getattr(client, "mtu_size", 23) or 23
                    chunk_sz = max(20, min(mtu - 3, 180))

                    while not self.stop_event.is_set() and not disconnected.is_set():
                        # 发送下行控制队列
                        while True:
                            try:
                                payload = self._tx_q.get_nowait()
                            except queue.Empty:
                                break
                            pos = 0
                            while pos < len(payload):
                                part = payload[pos:pos + chunk_sz]
                                await client.write_gatt_char(NUS_RX_UUID, part, response=True)
                                pos += chunk_sz
                                if pos < len(payload):
                                    await asyncio.sleep(0.015)
                        now_m = time.monotonic()
                        if now_m - last_stats_t >= 5.0:
                            last_stats_t = now_m
                            self._emit_stats(alert=False)
                        await asyncio.sleep(0.03)

                    try:
                        await client.stop_notify(NUS_TX_UUID)
                    except Exception:
                        pass
                if not self.stop_event.is_set() and disconnected.is_set():
                    self._put({"t": "_link", "ok": False, "msg": "BLE 链路断开，正在自动重连…"})
                    await asyncio.sleep(0.5)
            except Exception as exc:
                msg = str(exc) or repr(exc)
                if msg != last_err:
                    self._put({"t": "_link", "ok": False, "msg": "BLE: " + msg})
                    last_err = msg
                for _ in range(15):
                    if self.stop_event.is_set():
                        break
                    await asyncio.sleep(0.1)
            finally:
                self._connected = False

        self._put({"t": "_closed", "port": self.port})

    def run(self):
        if not BLE_AVAILABLE:
            self._put({"t": "_link", "ok": False, "msg": "未安装 bleak，无法使用蓝牙连接"})
            self._put({"t": "_closed", "port": self.port})
            return
        try:
            asyncio.run(self._session_loop())
        except Exception as exc:
            self._put({"t": "_link", "ok": False, "msg": "BLE 异常: " + str(exc)})
            self._put({"t": "_closed", "port": self.port})
