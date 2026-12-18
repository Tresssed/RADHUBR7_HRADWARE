"""EC200U-CN Cat.1 4G 上行模块：支持 HTTP /api/v1/ingest（推荐）与 MQTT 双模式。

协议依据：https://seat.melichem.cn/docs/api
- HTTP 模式（UPLINK_MODE = "http"，默认）：
    通过 EC200U AT+QHTTPCFG / AT+QHTTPURL / AT+QHTTPPOST（requestheader=1）
    向 POST /api/v1/ingest 推送两类 JSON 帧，携带 X-Radar-Token 请求头：
      1) 存在事件帧（presence）：24G/60G 有人/无人切换与保活心跳（ts 为毫秒时间戳）
      2) 遥测帧（telemetry）：节点元数据 + INA219 功率 + 24G/60G 状态 + 4G 信号/IP + 环境统计
- MQTT 模式（UPLINK_MODE = "mqtt"，兼容旧固件）：
    沿用 AT+QMTOPEN / AT+QMTCONN / AT+QMTPUB 上报 radar/01|02/state|event。
"""

import json
import time
import _thread
import machine

import out


def _days_from_civil(y, m, d):
    y -= 1 if m <= 2 else 0
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def parse_http_url(url):
    """解析 http(s)://host[:port][/path] -> (scheme, host_header, path, is_https)。"""
    s = str(url).strip()
    if s.startswith("https://"):
        scheme = "https"
        rest = s[8:]
        is_https = True
    elif s.startswith("http://"):
        scheme = "http"
        rest = s[7:]
        is_https = False
    else:
        raise ValueError("invalid url: %s" % s)

    slash = rest.find("/")
    if slash < 0:
        host_header = rest
        path = "/"
    else:
        host_header = rest[:slash]
        path = rest[slash:] or "/"
    if not host_header:
        raise ValueError("empty host in url: %s" % s)
    return scheme, host_header, path, is_https


def build_http_post(url, token, body_bytes):
    """构造 EC200U requestheader=1 所需的完整 HTTP/1.1 POST 原始报文。"""
    _, host_header, path, _ = parse_http_url(url)
    if isinstance(body_bytes, str):
        body_bytes = body_bytes.encode("utf-8")
    lines = [
        "POST %s HTTP/1.1" % path,
        "Host: %s" % host_header,
        "Content-Type: application/json",
        "X-Radar-Token: %s" % token,
        "Content-Length: %d" % len(body_bytes),
        "Connection: close",
        "",
        "",
    ]
    return ("\r\n".join(lines)).encode("utf-8") + body_bytes


def parse_qhttppost_line(line):
    """解析 '+QHTTPPOST: <err>[,<http_code>[,<content_len>]]' -> (err, code, rlen)。"""
    if not line or ":" not in line:
        return -1, 0, 0
    parts = [p.strip() for p in line.split(":", 1)[1].split(",") if p.strip()]
    try:
        err = int(parts[0]) if len(parts) >= 1 else -1
        code = int(parts[1]) if len(parts) >= 2 else 0
        rlen = int(parts[2]) if len(parts) >= 3 else 0
        return err, code, rlen
    except Exception:
        return -1, 0, 0


class Uplink:
    def __init__(self, cfg, uart_id=0, tx=6, rx=7):
        self.cfg = cfg
        self._uart_id = uart_id
        self._tx = tx
        self._rx = rx
        # UART(0) 不传 rxbuf，兼容所有 MicroPython 构建
        self.uart = machine.UART(uart_id, baudrate=115200, bits=8, parity=None,
                                 stop=1, tx=tx, rx=rx)
        self.buf = b""
        self.lock = _thread.allocate_lock()
        self.queue = []
        self.msgid = 0

        self.mode = str(getattr(cfg, "UPLINK_MODE", "http")).lower()
        if self.mode not in ("http", "mqtt"):
            self.mode = "http"
        self.http_url = str(getattr(cfg, "HTTP_URL",
                                    "https://seat.melichem.cn/api/v1/ingest"))
        self.http_token = str(getattr(cfg, "RADAR_HTTP_TOKEN", ""))
        self.http_ssl_ctx = int(getattr(cfg, "HTTP_SSL_CTX", 1))
        self.http_timeout_s = int(getattr(cfg, "HTTP_TIMEOUT_S", 20))
        self.telemetry_ms = int(getattr(cfg, "TELEMETRY_MS", 10000))
        self.node_id = str(getattr(cfg, "NODE_ID", "R7-01"))
        self.node_name = str(getattr(cfg, "NODE_NAME", "R7 双雷达节点"))
        self.apn = str(getattr(cfg, "APN", "cmnet"))
        self.status_ms = int(getattr(cfg, "CELL_STATUS_MS", 15000))

        self.rssi = None
        self.net = None
        self.band = None
        self.ip = None
        self.devs = {}
        self.base_epoch = None
        self.base_ticks = None
        self.time_ok = False
        self.connected = False
        self.sent = 0
        self.tele_sent = 0
        self.fail = 0
        self.last_http_code = None
        self.last_err = None
        self.backoff = 5
        self.started = False
        self.last_status = 0
        self.last_telemetry = 0
        self.open_fail = 0
        self.no_at_streak = 0
        self.http_err_streak = 0
        self._url_set = False
        self._meta_sent = False
        self._telemetry_snap = None
        self._want_reconnect = False
        self._want_query = False
        self._want_telemetry = False

    # ---------- API used by the main loop ----------

    def start(self):
        if not self.started:
            self.started = True
            _thread.start_new_thread(self._run, ())

    def offer(self, dev, ev):
        self.lock.acquire()
        try:
            e = self._entry_unlocked(dev)
            if ev.get("p") is not None:
                e["p"] = ev.get("p")
            if ev.get("cm") is not None:
                e["cm"] = ev.get("cm")
            ev_name = ev["ev"]
            # 同设备的未发送 present/absent 合并为最新状态，防止抖动时积压十几条过期翻变阻塞遥测
            if ev_name in ("present", "absent"):
                self.queue = [
                    q for q in self.queue
                    if not (q["dev"] == dev and q["ev"] in ("present", "absent"))
                ]
            if len(self.queue) >= 128:
                self.queue.pop(0)
            self.queue.append({"dev": dev, "ev": ev_name,
                               "p": ev.get("p"), "cm": ev.get("cm")})
        finally:
            self.lock.release()

    def status(self, dev, p, cm, state):
        self.lock.acquire()
        try:
            e = self._entry_unlocked(dev)
            if p is not None:
                e["p"] = p
            if cm is not None:
                e["cm"] = cm
            if state is not None:
                e["state"] = state
        finally:
            self.lock.release()

    def update_telemetry(self, snap):
        """由主循环定期写入最新节点遥测快照（power/radar24/radar60/stats/caps）。"""
        self.lock.acquire()
        try:
            self._telemetry_snap = snap
        finally:
            self.lock.release()

    def emit_status(self, request_refresh=False):
        self.lock.acquire()
        try:
            qlen = len(self.queue)
            if request_refresh:
                self._want_query = True
        finally:
            self.lock.release()
        out.emit({
            "t": "cell",
            "ms": time.ticks_ms(),
            "msg": "status",
            "mode": self.mode,
            "up": self.connected,
            "rssi": self.rssi,
            "net": self.net,
            "band": self.band,
            "ip": self.ip,
            "q": qlen,
            "sent": self.sent,
            "tele": self.tele_sent,
            "fail": self.fail,
            "http": self.last_http_code,
            "time_ok": self.time_ok,
            "err": self.last_err,
        })

    def force_hb(self):
        self.lock.acquire()
        try:
            for e in self.devs.values():
                e["last_hb"] = 0
        finally:
            self.lock.release()

    def force_telemetry(self, include_meta=False):
        self.lock.acquire()
        try:
            self._want_telemetry = True
            if include_meta:
                self._meta_sent = False
        finally:
            self.lock.release()

    def reconnect(self):
        self.lock.acquire()
        try:
            self._want_reconnect = True
        finally:
            self.lock.release()

    def now(self):
        if not self.time_ok:
            return None
        return self.base_epoch + time.ticks_diff(time.ticks_ms(),
                                                 self.base_ticks) // 1000

    def now_ms(self):
        if not self.time_ok:
            return None
        return self.base_epoch * 1000 + time.ticks_diff(time.ticks_ms(),
                                                        self.base_ticks)

    # ---------- internals ----------

    def _entry_unlocked(self, dev):
        e = self.devs.get(dev)
        if e is None:
            e = {"p": None, "cm": None, "state": None, "seq": 0, "last_hb": 0}
            self.devs[dev] = e
        return e

    @staticmethod
    def _topic(dev):
        return "radar/%s" % dev.rsplit("-", 1)[-1]

    def _channel(self, dev):
        if dev == getattr(self.cfg, "DEV24", "radar-01"):
            return "24g"
        if dev == getattr(self.cfg, "DEV60", "radar-02"):
            return "60g"
        try:
            num = int(dev.rsplit("-", 1)[-1])
            return "24g" if (num % 2 == 1) else "60g"
        except Exception:
            return "24g"

    def _log(self, msg, extra=None):
        obj = {"t": "cell", "ms": time.ticks_ms(), "msg": msg, "mode": self.mode}
        if extra is not None:
            obj["x"] = extra
        out.emit(obj)

    def _read_avail(self):
        n = self.uart.any()
        if n:
            d = self.uart.read(n)
            if d:
                self.buf += d
                if len(self.buf) > 4096:
                    self.buf = self.buf[-1024:]

    def _drain_uart(self):
        """读空清净 UART(0) 残留字节与内部缓冲，防止滞留 URC/残余响应体污染下一次请求。"""
        try:
            for _ in range(4):
                n = self.uart.any()
                if not n:
                    break
                self.uart.read(n)
        except Exception:
            pass
        self.buf = b""

    def _line(self, prefix, timeout_ms):
        t = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t) < timeout_ms:
            i = self.buf.find(prefix)
            if i >= 0:
                j = self.buf.find(b"\r\n", i)
                if j >= 0:
                    line = self.buf[i:j].decode("utf-8", "replace")
                    self.buf = self.buf[j + 2:]
                    return line
            self._read_avail()
            # ESP32 MicroPython FreeRTOS tick 为 10 ms：sleep_ms(<=10) 不会让出 GIL，
            # 而是持锁忙等导致主线程雷达/INA219 被饿死 20x；>=50 ms 才能真正交出 CPU
            time.sleep_ms(50)
        return None

    def _wait_token(self, token, timeout_ms):
        t = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t) < timeout_ms:
            if token in self.buf:
                idx = self.buf.find(token)
                self.buf = self.buf[idx + len(token):]
                return True
            if b"ERROR\r\n" in self.buf or b"+CME ERROR:" in self.buf:
                return False
            self._read_avail()
            time.sleep_ms(50)
        return False

    def _ok(self, text, timeout=3000):
        self._drain_uart()
        self.uart.write(text.encode() + b"\r\n")
        t = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t) < timeout:
            if b"OK\r\n" in self.buf:
                return True
            if b"ERROR\r\n" in self.buf or b"+CME ERROR:" in self.buf:
                return False
            self._read_avail()
            time.sleep_ms(50)
        return False

    def _expect(self, text, prefix, timeout=3000):
        self._drain_uart()
        self.uart.write(text.encode() + b"\r\n")
        return self._line(prefix.encode(), timeout)

    def _write_chunks(self, data, chunk_size=512):
        total = len(data)
        pos = 0
        while pos < total:
            end = pos + chunk_size
            self.uart.write(data[pos:end])
            pos = end
            if pos < total:
                # 512 B @ 115200 bps 传输耗时约 44 ms；30 ms 既让出 GIL 又防 TX 堆积
                time.sleep_ms(30)

    def _sync_time(self):
        line = self._expect("AT+QLTS=2", "+QLTS: ", 3000)
        if not line:
            return
        try:
            s = line.split('"')[1]
            datep, timep, _dst = s.split(",")
            y, mo, d = [int(x) for x in datep.split("/")]
            if "+" in timep:
                hms, tz = timep.split("+")
                q = int(tz)
            elif "-" in timep:
                hms, tz = timep.split("-")
                q = -int(tz)
            else:
                hms, q = timep, 0
            h, mi, se = [int(x) for x in hms.split(":")]
            epoch = (_days_from_civil(y, mo, d) * 86400 +
                     h * 3600 + mi * 60 + se - q * 900)
            self.base_epoch = epoch
            self.base_ticks = time.ticks_ms()
            self.time_ok = True
            self._log("time")
        except Exception as exc:
            self._log("time_err", repr(exc))

    def _query_csq(self):
        line = self._expect("AT+CSQ", "+CSQ: ", 2000)
        if line:
            try:
                self.rssi = int(line.split(":")[1].split(",")[0].strip())
            except Exception:
                pass

    def _query_nwinfo(self):
        line = self._expect("AT+QNWINFO", "+QNWINFO: ", 2000)
        if line:
            try:
                parts = line.split('"')
                if len(parts) >= 6:
                    self.net = parts[1]
                    self.band = parts[5]
            except Exception:
                pass

    def _query_ip(self):
        line = self._expect("AT+QIACT?", "+QIACT: ", 2000)
        if line:
            try:
                parts = line.split('"')
                if len(parts) >= 2 and parts[1]:
                    self.ip = parts[1]
            except Exception:
                pass
        return line

    # ---------- HTTP / HTTPS transport ----------

    def _escape_data_mode(self):
        """标准 +++ 逃逸序列，强行将 EC200U 从 CONNECT 透明数据态退回 AT 命令态。"""
        try:
            time.sleep_ms(1100)
            self.uart.write(b"+++")
            time.sleep_ms(1100)
            self._read_avail()
            self.buf = b""
        except Exception:
            pass

    def _http_stop(self, timeout=2000):
        """清理 EC200U 残留 HTTP 会话，避免后续 QHTTPURL 报 703/705 busy。"""
        try:
            self._ok("AT+QHTTPSTOP", timeout)
        except Exception:
            pass

    def _http_abort(self):
        """719/超时/无 CONNECT 后：停止 HTTP 会话、等待 800 ms 释放 SSL/TCP、读空 UART。"""
        self._url_set = False
        self._http_stop(1500)
        time.sleep_ms(800)
        self._drain_uart()

    def _http_setup(self):
        _, _, _, is_https = parse_http_url(self.http_url)
        self._http_stop(2000)
        self._drain_uart()
        self._ok('AT+QHTTPCFG="contextid",1', 3000)
        self._ok('AT+QHTTPCFG="requestheader",1', 3000)
        self._ok('AT+QHTTPCFG="responseheader",0', 3000)
        if is_https:
            ctx = self.http_ssl_ctx
            self._ok('AT+QHTTPCFG="sslctxid",%d' % ctx, 3000)
            self._ok('AT+QSSLCFG="sslversion",%d,4' % ctx, 3000)
            self._ok('AT+QSSLCFG="ciphersuite",%d,0xFFFF' % ctx, 3000)
            self._ok('AT+QSSLCFG="seclevel",%d,0' % ctx, 3000)
            # Cloudflare / 虚拟主机 HTTPS 必须启用 SNI
            self._ok('AT+QSSLCFG="sni",%d,1' % ctx, 3000)
        self._url_set = False
        if not self._http_set_url(self.http_url):
            raise OSError("http_url failed")

    def _http_set_url(self, url):
        url_bytes = url.encode("utf-8")
        for attempt in range(2):
            if attempt > 0:
                self._escape_data_mode()
                self._http_stop(2000)
                time.sleep_ms(800)
            # 发 AT+QHTTPURL 前先读空 UART 残留 URC/旧响应体，杜绝串包导致 http_400
            self._drain_uart()
            # 输入超时缩至 5 s（38 B 仅需 <5 ms），避免错位时卡死透明数据态 30 s
            self.uart.write(('AT+QHTTPURL=%d,5\r\n' % len(url_bytes)).encode())
            if not self._wait_token(b"CONNECT", 4000):
                self._url_set = False
                continue
            self.buf = b""
            self.uart.write(url_bytes)
            t = time.ticks_ms()
            while time.ticks_diff(time.ticks_ms(), t) < 5000:
                if b"OK\r\n" in self.buf:
                    self._url_set = True
                    return True
                if b"ERROR\r\n" in self.buf or b"+CME ERROR:" in self.buf:
                    self._url_set = False
                    break
                self._read_avail()
                time.sleep_ms(50)
        self._url_set = False
        return False

    def _http_drain_read(self, timeout_s=5):
        """读空响应体防止缓冲残留，返回前 160 字节文本供错误日志使用。"""
        self._drain_uart()
        self.uart.write(('AT+QHTTPREAD=%d\r\n' % timeout_s).encode())
        line = self._line(b"+QHTTPREAD: ", (timeout_s + 2) * 1000)
        self._drain_uart()
        if line is None:
            return ""
        return line[:160]

    def _http_post(self, obj):
        """POST JSON 到 /api/v1/ingest，返回 (ok, status_or_neg_err)。"""
        if not self._url_set:
            if not self._http_set_url(self.http_url):
                self.fail += 1
                return False, -1
        body = json.dumps(obj).encode("utf-8")
        req = build_http_post(self.http_url, self.http_token, body)
        # 发 AT+QHTTPPOST 前先读空 UART 残留 URC/旧响应体，杜绝拼进 HTTP 报文头导致 http_400
        self._drain_uart()
        # 输入超时 5 s（POST 报文 < 2 KB 仅需 <200 ms），响应超时保持 http_timeout_s
        cmd = 'AT+QHTTPPOST=%d,5,%d\r\n' % (
            len(req), self.http_timeout_s
        )
        self.uart.write(cmd.encode())
        if not self._wait_token(b"CONNECT", 6000):
            self._http_abort()
            self.fail += 1
            return False, -2
        self.buf = b""
        self._write_chunks(req)
        line = self._line(b"+QHTTPPOST: ", (self.http_timeout_s + 8) * 1000)
        if not line:
            self._http_abort()
            self.fail += 1
            return False, -3
        err, code, rlen = parse_qhttppost_line(line)
        if err != 0:
            self._http_abort()
            self.fail += 1
            self.last_http_code = -err
            return False, -err
        self.last_http_code = code
        if rlen > 0:
            self._http_drain_read(3)
        if 200 <= code < 300:
            self.http_err_streak = 0
            self.last_err = None
            return True, code
        self._drain_uart()
        self.fail += 1
        self.last_err = "http_%d" % code
        return False, code

    # ---------- Payload builders ----------

    def _presence_payload(self, dev, ev, p, cm, seq, extra=None):
        """构造 /api/v1/ingest 存在事件帧（api.md 2.2）。"""
        obj = {
            "dev": dev,
            "node": self.node_id,
            "channel": self._channel(dev),
            "ev": ev,
            "seq": seq,
            "p": p,
            "cm": cm,
            "rssi": self.rssi,
        }
        ts_ms = self.now_ms()
        if ts_ms is not None:
            obj["ts"] = ts_ms
        if extra:
            obj.update(extra)
        return obj

    def _telemetry_payload(self, snap, include_meta=False):
        """构造 /api/v1/ingest 遥测帧（api.md 2.1）。"""
        obj = {
            "type": "telemetry",
            "node": self.node_id,
        }
        if include_meta:
            obj["name"] = self.node_name
            obj["fw"] = "r7-v%d" % int(getattr(self.cfg, "FW_VERSION", 6))
            obj["board_type"] = str(getattr(self.cfg, "BOARD", "R7"))
            obj["devs"] = {
                "24g": getattr(self.cfg, "DEV24", "radar-01"),
                "60g": getattr(self.cfg, "DEV60", "radar-02"),
            }
            if snap and snap.get("caps"):
                obj["caps"] = snap["caps"]
        if snap:
            for key in ("power", "radar24", "radar60", "stats"):
                val = snap.get(key)
                if val:
                    obj[key] = val
        modem = {"csq": self.rssi, "net": self.net, "band": self.band,
                 "ip": self.ip, "time_ok": self.time_ok}
        obj["modem"] = modem
        stats = dict(obj.get("stats") or {})
        stats["sent"] = self.sent
        stats["tele_sent"] = self.tele_sent
        stats["fail"] = self.fail
        obj["stats"] = stats
        return obj

    def _msg_mqtt(self, dev, ev, p, cm, seq, extra=None):
        """旧固件 MQTT 载荷（ts 为秒）。"""
        obj = {"dev": dev, "ev": ev, "seq": seq,
               "p": p, "cm": cm,
               "rssi": self.rssi if dev == self.cfg.DEVICE_ID else None}
        ts = self.now()
        if ts is not None:
            obj["ts"] = ts
        if extra:
            obj.update(extra)
        return obj

    # ---------- Connect & state machine ----------

    def _reopen_uart(self):
        """重建 ESP32-S3 UART(0) 驱动，清除瞬态干扰/热插拔导致的 RX 死锁。"""
        try:
            if hasattr(self.uart, "deinit"):
                self.uart.deinit()
        except Exception:
            pass
        try:
            self.uart = machine.UART(self._uart_id, baudrate=115200, bits=8,
                                     parity=None, stop=1, tx=self._tx, rx=self._rx)
            self.buf = b""
        except Exception:
            pass

    def _connect(self):
        at_ok = self._ok("AT", 1000)
        if not at_ok:
            # 实测热插拔或瞬态干扰可能让 ESP32-S3 UART(0) 失步：先重建 UART 再发 +++ 逃逸
            self._reopen_uart()
            at_ok = self._ok("AT", 1500)
        if not at_ok:
            # 若 EC200U 误停留在 CONNECT 透明数据态，发 +++ 逃逸再重试
            self._escape_data_mode()
            at_ok = self._ok("AT", 2000) or self._ok("AT", 3000)

        if not at_ok:
            self.no_at_streak += 1
            if self.no_at_streak >= 2:
                self.no_at_streak = 0
                self.backoff = 5
                mp = None
                try:
                    import modem_power
                    mp = modem_power.ModemPower(hold_off=False)
                except Exception as exc:
                    self._log("hw_ctrl_err", repr(exc))

                if mp is not None:
                    # 1 级硬自愈：RESET(350 ms) -> 等 7 s（EC200U 冷启需 6~8 s）-> 重建 UART 连测 3 次 AT
                    self._escape_data_mode()
                    self._log("hw_reset")
                    try:
                        mp.reset()
                    except Exception as exc:
                        self._log("hw_reset_err", repr(exc))
                    time.sleep_ms(7000)
                    self._reopen_uart()
                    self._drain_uart()
                    at_ok = (self._ok("AT", 2000) or self._ok("AT", 2000)
                             or self._ok("AT", 2500))

                    # 2 级硬自愈：仅当 RESET 等满 13 s 仍无 AT（说明模组已关机）时，
                    # 单发 PWRKEY 2.2 s 开机（不动 P_EN，避免超级电容未放空时 PWRKEY 把开机态反向关机）
                    if not at_ok:
                        self.backoff = 5
                        self._log("hw_power_cycle")
                        try:
                            mp.wake()
                        except Exception as exc:
                            self._log("hw_power_err", repr(exc))
                        time.sleep_ms(7000)
                        self._reopen_uart()
                        self._drain_uart()
                        at_ok = (self._ok("AT", 2000) or self._ok("AT", 2000)
                                 or self._ok("AT", 2500))

            if not at_ok:
                raise OSError("no AT")
            self.backoff = 5
        self.no_at_streak = 0
        self._ok("ATE0", 2000)
        for _ in range(90):
            line = self._expect("AT+CEREG?", "+CEREG: ", 2000)
            if line and (line.endswith(",1") or line.endswith(",5")):
                break
            time.sleep_ms(1000)
        else:
            raise OSError("not registered")

        # 先查信号与制式，即使凭据未配也能在上位机看到 4G 在网状态
        self._query_csq()
        self._query_nwinfo()
        self._sync_time()
        self.emit_status()

        if self.mode == "http" and not self.http_token:
            self.last_err = "no_token"
            self._log("no_token")
            self.emit_status()
            for _ in range(30):
                if self._want_reconnect:
                    break
                time.sleep_ms(1000)
            return

        if self.mode == "mqtt" and not self.cfg.MQTT_PASS:
            self.last_err = "no_password"
            self._log("no_password")
            self.emit_status()
            for _ in range(30):
                if self._want_reconnect:
                    break
                time.sleep_ms(1000)
            return

        self._ok('AT+QICSGP=1,1,"%s"' % self.apn, 3000)
        if not self._ok("AT+QIACT=1", 15000):
            if not self._query_ip():
                raise OSError("pdp")
        else:
            self._query_ip()

        if self.mode == "http":
            self._http_setup()
            self.connected = True
            self.last_err = None
            self.backoff = 5
            self.http_err_streak = 0
            self._meta_sent = False
            self._want_telemetry = True
            self._query_csq()
            self._log("up", self.ip)
            now = time.ticks_ms()
            self.last_status = now
            self.last_telemetry = 0
            self.emit_status()
            return

        # MQTT 模式（兼容旧固件）
        line = self._expect('AT+QMTOPEN=0,"%s",%d' %
                            (self.cfg.MQTT_HOST, self.cfg.MQTT_PORT),
                            "+QMTOPEN: ", 30000)
        if line in ("+QMTOPEN: 0,1", "+QMTOPEN: 0,2"):
            self._ok("AT+QMTCLOSE=0", 3000)
            time.sleep_ms(2000)
            line = self._expect('AT+QMTOPEN=0,"%s",%d' %
                                (self.cfg.MQTT_HOST, self.cfg.MQTT_PORT),
                                "+QMTOPEN: ", 30000)
        if line != "+QMTOPEN: 0,0":
            self.open_fail += 1
            if self.open_fail % 3 == 0:
                self._log("cfun_reset")
                self._ok("AT+CFUN=1,1", 5000)
                time.sleep_ms(20000)
            raise OSError("open %s" % line)
        self.open_fail = 0

        line = self._expect('AT+QMTCONN=0,"%s","%s","%s"' %
                            (self.cfg.DEVICE_ID, self.cfg.MQTT_USER,
                             self.cfg.MQTT_PASS),
                            "+QMTCONN: ", 30000)
        if line != "+QMTCONN: 0,0,0":
            raise OSError("conn %s" % line)

        self.connected = True
        self.last_err = None
        self.backoff = 5
        self._query_csq()
        self._log("up")
        now = time.ticks_ms()
        self.last_status = now
        self.emit_status()

        snap = self._devs_snapshot()
        for dev, e in snap:
            self._set_hb(dev, now)
            if e["state"] is not None:
                obj = self._msg_mqtt(dev, e["state"], e["p"], e["cm"], e["seq"])
                if self._publish(obj, self._topic(dev) + "/state", True):
                    self.sent += 1

    def _devs_snapshot(self):
        self.lock.acquire()
        try:
            return [(k, dict(v)) for k, v in self.devs.items()]
        finally:
            self.lock.release()

    def _telemetry_snapshot(self):
        self.lock.acquire()
        try:
            return self._telemetry_snap
        finally:
            self.lock.release()

    def _set_hb(self, dev, now):
        self.lock.acquire()
        try:
            self._entry_unlocked(dev)["last_hb"] = now
        finally:
            self.lock.release()

    def _next_seq(self, dev, new_state=None):
        self.lock.acquire()
        try:
            e = self._entry_unlocked(dev)
            e["seq"] = e["seq"] % 60000 + 1
            if new_state is not None:
                e["state"] = new_state
            return e["seq"]
        finally:
            self.lock.release()

    def _publish(self, obj, topic, retain):
        self.msgid = self.msgid % 60000 + 1
        payload = json.dumps(obj)
        self.buf = b""
        self.uart.write(('AT+QMTPUB=0,%d,1,%d,"%s"\r\n' %
                         (self.msgid, 1 if retain else 0, topic)).encode())
        t = time.ticks_ms()
        prompt = False
        while time.ticks_diff(time.ticks_ms(), t) < 3000:
            self._read_avail()
            if b">" in self.buf:
                prompt = True
                break
            if b"ERROR" in self.buf:
                self.fail += 1
                return False
            time.sleep_ms(50)
        if not prompt:
            self.fail += 1
            return False
        self.buf = b""
        self.uart.write(payload.encode())
        time.sleep_ms(30)
        self.uart.write(b"\x1a")
        line = self._line(b"+QMTPUB: ", 10000)
        ok = line is not None and line.endswith(",0")
        if not ok:
            self.fail += 1
        return ok

    def _take(self):
        self.lock.acquire()
        try:
            if self.queue:
                return self.queue.pop(0)
        finally:
            self.lock.release()
        return None

    def _requeue(self, job):
        self.lock.acquire()
        try:
            # 若队列中已有同一设备的更新状态事件，放弃回退旧事件，避免旧态覆盖新态
            if job.get("ev") in ("present", "absent"):
                dev = job.get("dev")
                for q in self.queue:
                    if q.get("dev") == dev and q.get("ev") in ("present", "absent"):
                        return
            self.queue.insert(0, job)
        finally:
            self.lock.release()

    def _send_telemetry_now(self, now):
        self._want_telemetry = False
        self.last_telemetry = now
        snap = self._telemetry_snapshot()
        obj = self._telemetry_payload(snap, include_meta=not self._meta_sent)
        ok, code = self._http_post(obj)
        if ok:
            self._meta_sent = True
            self.sent += 1
            self.tele_sent += 1
            self.emit_status()
        else:
            self._handle_http_failure(code)

    def _handle_http_failure(self, code, job=None):
        if code in (401, 403, 503):
            self._log("http_auth_err", code)
            self.emit_status()
            if job is not None:
                self._requeue(job)
            # 鉴权或服务端未配置令牌：退避等待而不拆 PDP
            for _ in range(15):
                if self._want_reconnect:
                    break
                time.sleep_ms(1000)
            return
        if job is not None:
            self._requeue(job)
        if code < 0:
            self.http_err_streak += 1
            if self.http_err_streak >= 3:
                raise OSError("http_err %d" % code)
        self.emit_status()

    def _pump(self):
        if self._want_reconnect:
            self._want_reconnect = False
            raise OSError("manual reconnect")

        if self._want_query:
            self._want_query = False
            self._query_csq()
            self._query_nwinfo()
            self.last_status = time.ticks_ms()
            self.emit_status()

        now = time.ticks_ms()

        # 0) 防饿死与加急遥测：仅在运行期（已发过首帧）遇到倾角突变/手动触发，或遥测超期 >= 2*TELEMETRY_MS 时抢占
        if self.mode == "http" and self.last_telemetry != 0 and (
                self._want_telemetry or
                time.ticks_diff(now, self.last_telemetry) >= self.telemetry_ms * 2):
            self._send_telemetry_now(now)
            return

        # 1) 优先处理存在状态事件队列（offer 已按 dev 合并，不会积压过期抖动）
        job = self._take()
        if job is not None:
            dev = job["dev"]
            new_st = job["ev"] if job["ev"] in ("present", "absent") else None
            seq = self._next_seq(dev, new_st)
            if self.mode == "http":
                obj = self._presence_payload(dev, job["ev"], job["p"],
                                             job["cm"], seq)
                ok, code = self._http_post(obj)
                if not ok:
                    self._handle_http_failure(code, job)
                    return
                self.sent += 1
                return
            else:
                obj = self._msg_mqtt(dev, job["ev"], job["p"], job["cm"], seq)
                topic = self._topic(dev)
                if new_st is not None:
                    ok = self._publish(obj, topic + "/state", True)
                    ok = ok and self._publish(obj, topic + "/event", False)
                else:
                    ok = self._publish(obj, topic + "/event", False)
                if not ok:
                    self._requeue(job)
                    raise OSError("publish failed")
                self.sent += 1
                return

        now = time.ticks_ms()

        # 2) 单通道存在心跳（hb）
        for dev, e in self._devs_snapshot():
            if (e["state"] is not None and
                    (e["last_hb"] == 0 or
                     time.ticks_diff(now, e["last_hb"]) >= self.cfg.HB_MS)):
                self._set_hb(dev, now)
                self._query_csq()
                seq = self._next_seq(dev)
                if self.mode == "http":
                    obj = self._presence_payload(dev, "hb", e["p"], e["cm"],
                                                 seq, {"state": e["state"]})
                    ok, code = self._http_post(obj)
                    if not ok:
                        self._handle_http_failure(code)
                        return
                else:
                    obj = self._msg_mqtt(dev, "hb", e["p"], e["cm"], seq,
                                         {"state": e["state"]})
                    if not self._publish(obj, self._topic(dev) + "/event", False):
                        raise OSError("hb failed")
                self.sent += 1
                self.emit_status()
                return

        # 3) HTTP 模式：周期性节点遥测帧（power/radar24/radar60/modem/stats）
        if self.mode == "http" and (
                self._want_telemetry or
                self.last_telemetry == 0 or
                time.ticks_diff(now, self.last_telemetry) >= self.telemetry_ms):
            self._send_telemetry_now(now)
            return

        # 4) 周期刷新 4G 信号快照到 USB-CDC
        if time.ticks_diff(now, self.last_status) >= self.status_ms:
            self.last_status = now
            self._query_csq()
            self.emit_status()

        time.sleep_ms(100)

    def _run(self):
        while True:
            try:
                if not self.connected:
                    self._want_reconnect = False
                    self._connect()
                else:
                    self._pump()
            except Exception as exc:
                self.last_err = str(exc)
                self._log("down", repr(exc))
                self.connected = False
                self._url_set = False
                self.emit_status()
                try:
                    if self.mode == "mqtt":
                        self._ok("AT+QMTCLOSE=0", 3000)
                    else:
                        self._http_stop(2000)
                    self._drain_uart()
                except Exception:
                    pass
                for _ in range(self.backoff * 2):
                    if self._want_reconnect:
                        break
                    time.sleep_ms(500)
                self.backoff = min(30, self.backoff * 2)
