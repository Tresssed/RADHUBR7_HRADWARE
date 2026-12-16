#!/usr/bin/env python3
"""firmware/uplink.py 单元测试（模拟 EC200U-CN AT 指令与 MicroPython 运行环境）。"""

import json
import os
import py_compile
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW_DIR = os.path.join(ROOT, "firmware")


class FakeUART:
    """模拟 EC200U-CN AT 命令响应器，记录所有发出的指令与 HTTP/MQTT 载荷。"""

    def __init__(self, http_code=200, http_err=0, mqtt_ok=True):
        self.http_code = http_code
        self.http_err = http_err
        self.mqtt_ok = mqtt_ok
        self.rx = bytearray()
        self.cmds = []
        self.posted_raw = []
        self.published = []
        self._expect_len = 0
        self._expect_kind = None
        self._accum = bytearray()
        self._mqtt_topic = None
        self._mqtt_wait_body = False
        self.last_url = None

    def any(self):
        return len(self.rx)

    def read(self, n=None):
        if n is None or n >= len(self.rx):
            data = bytes(self.rx)
            self.rx.clear()
            return data
        data = bytes(self.rx[:n])
        del self.rx[:n]
        return data

    def write(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8")

        if self._expect_kind is not None:
            self._accum.extend(data)
            if len(self._accum) >= self._expect_len:
                payload = bytes(self._accum[:self._expect_len])
                kind = self._expect_kind
                self._accum.clear()
                self._expect_kind = None
                self._expect_len = 0
                if kind == "url":
                    self.last_url = payload.decode("utf-8")
                    self.rx.extend(b"\r\nOK\r\n")
                elif kind == "post":
                    self.posted_raw.append(payload)
                    if self.http_err != 0:
                        self.rx.extend(
                            ("\r\nOK\r\n\r\n+QHTTPPOST: %d\r\n" % self.http_err).encode()
                        )
                    else:
                        self.rx.extend(
                            ("\r\nOK\r\n\r\n+QHTTPPOST: 0,%d,24\r\n" % self.http_code).encode()
                        )
            return len(data)

        if self._mqtt_wait_body:
            if b"\x1a" in data:
                body = bytes(self._accum) + data.split(b"\x1a", 1)[0]
                self._accum.clear()
                self._mqtt_wait_body = False
                self.published.append((self._mqtt_topic, body.decode("utf-8")))
                code = 0 if self.mqtt_ok else 1
                self.rx.extend(("\r\nOK\r\n+QMTPUB: 0,1,%d\r\n" % code).encode())
            else:
                self._accum.extend(data)
            return len(data)

        line = data.decode("utf-8", "replace").strip()
        self.cmds.append(line)

        if line in ("AT", "ATE0") or line.startswith("AT+QICSGP=") or line == "AT+QIACT=1":
            self.rx.extend(b"\r\nOK\r\n")
        elif line == "AT+CEREG?":
            self.rx.extend(b"\r\n+CEREG: 0,1\r\n\r\nOK\r\n")
        elif line == "AT+CSQ":
            self.rx.extend(b"\r\n+CSQ: 24,99\r\n\r\nOK\r\n")
        elif line == "AT+QNWINFO":
            self.rx.extend(b'\r\n+QNWINFO: "FDD LTE","46000","LTE BAND 3",1650\r\n\r\nOK\r\n')
        elif line == "AT+QLTS=2":
            self.rx.extend(b'\r\n+QLTS: "2026/12/16,20:47:30+32,0"\r\n\r\nOK\r\n')
        elif line == "AT+QIACT?":
            self.rx.extend(b'\r\n+QIACT: 1,1,1,"10.66.12.8"\r\n\r\nOK\r\n')
        elif line.startswith("AT+QHTTPCFG=") or line.startswith("AT+QSSLCFG="):
            self.rx.extend(b"\r\nOK\r\n")
        elif line.startswith("AT+QHTTPURL="):
            self._expect_len = int(line.split("=")[1].split(",")[0])
            self._expect_kind = "url"
            self.rx.extend(b"\r\nCONNECT\r\n")
        elif line.startswith("AT+QHTTPPOST="):
            self._expect_len = int(line.split("=")[1].split(",")[0])
            self._expect_kind = "post"
            self.rx.extend(b"\r\nCONNECT\r\n")
        elif line.startswith("AT+QHTTPREAD="):
            self.rx.extend(b'\r\nCONNECT\r\n{"ok":true}\r\nOK\r\n\r\n+QHTTPREAD: 0\r\n')
        elif line.startswith("AT+QMTOPEN="):
            self.rx.extend(b"\r\nOK\r\n+QMTOPEN: 0,0\r\n")
        elif line.startswith("AT+QMTCONN="):
            self.rx.extend(b"\r\nOK\r\n+QMTCONN: 0,0,0\r\n")
        elif line.startswith("AT+QMTCLOSE="):
            self.rx.extend(b"\r\nOK\r\n")
        elif line.startswith("AT+QMTPUB="):
            self._mqtt_topic = line.split('"')[1]
            self._mqtt_wait_body = True
            self.rx.extend(b"\r\n> ")
        else:
            self.rx.extend(b"\r\nOK\r\n")
        return len(data)


def _install_mp_shims():
    import time as _time

    # 仅在 CPython 环境下注入 MicroPython 兼容函数
    if not hasattr(_time, "ticks_ms"):
        _t0 = _time.monotonic()
        _time.ticks_ms = lambda: int((_time.monotonic() - _t0) * 1000)
        _time.ticks_diff = lambda a, b: a - b
        _time.ticks_add = lambda a, b: a + b
        _time.sleep_ms = lambda ms: None  # 单元测试中跳过等待

    fake_machine = types.ModuleType("machine")
    fake_machine._uart_factory = lambda *a, **kw: FakeUART()
    fake_machine.UART = lambda *a, **kw: fake_machine._uart_factory(*a, **kw)
    sys.modules["machine"] = fake_machine

    fake_out = types.ModuleType("out")
    fake_out.events = []
    fake_out.emit = lambda obj: fake_out.events.append(obj)
    sys.modules["out"] = fake_out

    if FW_DIR not in sys.path:
        sys.path.insert(0, FW_DIR)
    return fake_machine, fake_out


def _make_cfg(**overrides):
    cfg = types.SimpleNamespace(
        BOARD="R7",
        FW_VERSION=6,
        UPLINK_MODE="http",
        NODE_ID="R7-01",
        NODE_NAME="3F-A1 R7 双雷达节点",
        DEVICE_ID="radar-01",
        DEV24="radar-01",
        DEV60="radar-02",
        APN="cmnet",
        HTTP_URL="https://seat.melichem.cn/api/v1/ingest",
        HTTP_SSL_CTX=1,
        HTTP_TIMEOUT_S=20,
        TELEMETRY_MS=10000,
        RADAR_HTTP_TOKEN="test-secret-token-123",
        MQTT_HOST="43.110.22.69",
        MQTT_PORT=1883,
        MQTT_USER="radar-gw",
        MQTT_PASS="mqtt-secret",
        CELL_STATUS_MS=15000,
        HB_MS=60000,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class UplinkProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake_machine, cls.fake_out = _install_mp_shims()
        import uplink
        cls.uplink = uplink

    def setUp(self):
        self.fake_out.events.clear()

    def test_firmware_syntax(self):
        for name in sorted(os.listdir(FW_DIR)):
            if name.endswith(".py"):
                py_compile.compile(os.path.join(FW_DIR, name), doraise=True)

    def test_parse_http_url_and_build_post(self):
        scheme, host, path, is_https = self.uplink.parse_http_url(
            "https://seat.melichem.cn/api/v1/ingest"
        )
        self.assertEqual((scheme, host, path, is_https),
                         ("https", "seat.melichem.cn", "/api/v1/ingest", True))

        scheme2, host2, path2, is_https2 = self.uplink.parse_http_url(
            "http://10.77.190.251:8013/api/v1/ingest"
        )
        self.assertEqual((scheme2, host2, path2, is_https2),
                         ("http", "10.77.190.251:8013", "/api/v1/ingest", False))

        body = json.dumps({"name": "3F-A1 R7 双雷达节点"}).encode("utf-8")
        raw = self.uplink.build_http_post(
            "https://seat.melichem.cn/api/v1/ingest", "tok-xyz", body
        )
        head, raw_body = raw.split(b"\r\n\r\n", 1)
        head_str = head.decode("utf-8")
        self.assertIn("POST /api/v1/ingest HTTP/1.1", head_str)
        self.assertIn("Host: seat.melichem.cn", head_str)
        self.assertIn("Content-Type: application/json", head_str)
        self.assertIn("X-Radar-Token: tok-xyz", head_str)
        self.assertIn("Content-Length: %d" % len(body), head_str)
        self.assertEqual(raw_body, body)

    def test_parse_qhttppost_line(self):
        self.assertEqual(self.uplink.parse_qhttppost_line("+QHTTPPOST: 0,200,32"),
                         (0, 200, 32))
        self.assertEqual(self.uplink.parse_qhttppost_line("+QHTTPPOST: 0,401"),
                         (0, 401, 0))
        self.assertEqual(self.uplink.parse_qhttppost_line("+QHTTPPOST: 716"),
                         (716, 0, 0))

    def test_https_ingest_presence_and_telemetry(self):
        uart = FakeUART(http_code=200)
        self.fake_machine._uart_factory = lambda *a, **kw: uart
        cfg = _make_cfg()
        up = self.uplink.Uplink(cfg)

        # 连接阶段：验证 SSL + SNI + requestheader=1 + URL 设置
        up._connect()
        self.assertTrue(up.connected)
        self.assertEqual(up.rssi, 24)
        self.assertEqual(up.net, "FDD LTE")
        self.assertEqual(up.ip, "10.66.12.8")
        self.assertTrue(up.time_ok)
        self.assertEqual(uart.last_url, "https://seat.melichem.cn/api/v1/ingest")
        self.assertIn('AT+QHTTPCFG="requestheader",1', uart.cmds)
        self.assertIn('AT+QSSLCFG="sni",1,1', uart.cmds)

        # 1) 推送存在事件帧（24G present）
        up.status("radar-01", 0.91, 92, "present")
        up.offer("radar-01", {"ev": "present", "p": 0.91, "cm": 92})
        up._pump()
        self.assertEqual(len(uart.posted_raw), 1)
        head, body = uart.posted_raw[0].split(b"\r\n\r\n", 1)
        self.assertIn(b"X-Radar-Token: test-secret-token-123", head)
        ev_json = json.loads(body.decode("utf-8"))
        self.assertEqual(ev_json["dev"], "radar-01")
        self.assertEqual(ev_json["node"], "R7-01")
        self.assertEqual(ev_json["channel"], "24g")
        self.assertEqual(ev_json["ev"], "present")
        self.assertEqual(ev_json["cm"], 92)
        self.assertEqual(ev_json["seq"], 1)
        # 毫秒时间戳校验（13 位）
        self.assertGreater(ev_json["ts"], 1700000000000)

        # 2) 推送心跳帧（radar-01 hb）
        up._pump()
        self.assertEqual(len(uart.posted_raw), 2)
        hb_json = json.loads(uart.posted_raw[1].split(b"\r\n\r\n", 1)[1].decode("utf-8"))
        self.assertEqual(hb_json["ev"], "hb")
        self.assertEqual(hb_json["state"], "present")
        self.assertEqual(hb_json["channel"], "24g")

        # 3) 推送首次遥测帧（应含 name/fw/board_type/caps/devs + power/radar24/radar60/modem/stats）
        up.update_telemetry({
            "caps": ["radar24", "radar60", "ina219", "4g"],
            "power": {"v60_mv": 3280, "current_ma": 186.2, "power_mw": 610.7},
            "radar24": {"distance_cm": 92, "p": 0.91, "gates": [10] * 16},
            "radar60": {"targets": 1, "zones": [0, 1, 0, 0], "points": [[1.2, 0.4, 1.85]]},
            "stats": {"uptime_ms": 12345, "mem_free": 4000000},
        })
        up._pump()
        self.assertEqual(len(uart.posted_raw), 3)
        tele1 = json.loads(uart.posted_raw[2].split(b"\r\n\r\n", 1)[1].decode("utf-8"))
        self.assertEqual(tele1["type"], "telemetry")
        self.assertEqual(tele1["node"], "R7-01")
        self.assertEqual(tele1["name"], "3F-A1 R7 双雷达节点")
        self.assertEqual(tele1["devs"], {"24g": "radar-01", "60g": "radar-02"})
        self.assertEqual(tele1["power"]["v60_mv"], 3280)
        self.assertEqual(tele1["modem"]["ip"], "10.66.12.8")
        self.assertEqual(tele1["modem"]["csq"], 24)

        # 4) 二次遥测帧（不含重复静态元数据）
        up.last_telemetry = 0
        up._pump()
        self.assertEqual(len(uart.posted_raw), 4)
        tele2 = json.loads(uart.posted_raw[3].split(b"\r\n\r\n", 1)[1].decode("utf-8"))
        self.assertEqual(tele2["type"], "telemetry")
        self.assertNotIn("name", tele2)
        self.assertIn("power", tele2)

    def test_http_401_requeues_and_sets_err(self):
        uart = FakeUART(http_code=401)
        self.fake_machine._uart_factory = lambda *a, **kw: uart
        up = self.uplink.Uplink(_make_cfg())
        up._connect()
        up.offer("radar-02", {"ev": "absent", "p": None, "cm": 0})
        up._pump()
        self.assertEqual(up.last_err, "http_401")
        self.assertEqual(up.last_http_code, 401)
        # 事件应重新入队，不丢数据
        self.assertEqual(len(up.queue), 1)
        self.assertEqual(up.queue[0]["dev"], "radar-02")

    def test_mqtt_backward_compat(self):
        uart = FakeUART(mqtt_ok=True)
        self.fake_machine._uart_factory = lambda *a, **kw: uart
        up = self.uplink.Uplink(_make_cfg(UPLINK_MODE="mqtt"))
        up._connect()
        self.assertTrue(up.connected)
        up.offer("radar-01", {"ev": "present", "p": 0.88, "cm": 85})
        up._pump()
        topics = [t for t, _ in uart.published]
        self.assertEqual(topics, ["radar/01/state", "radar/01/event"])
        body = json.loads(uart.published[0][1])
        self.assertEqual(body["dev"], "radar-01")
        self.assertEqual(body["ev"], "present")
        # MQTT 保持秒级时间戳（10 位）
        self.assertLess(body["ts"], 2000000000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
