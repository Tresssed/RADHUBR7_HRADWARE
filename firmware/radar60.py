"""One LD6002B 60 GHz channel: TinyFrame UART + config + report decode.

Emits JSON lines on the console (same transport as the LD2410S units):
  p60  点云      t60 目标      a60 四区有人状态
  area60 区域坐标  cfg60 配置快照  ctl60 控制回执  hb60 心跳
"""

import json
import time
from machine import UART

import ld6002b as P


class Radar60:
    CMD_WAIT_MS = 260
    HB_MS = 5000
    CFG_REPEAT_MS = 30000
    SILENCE_MS = 8000
    REINIT_MS = 12000
    WAKE_MS = 200
    READBACK = (
        (P.CMD_GET_SENS, P.IND_SENS),
        (P.CMD_GET_SPEED, P.IND_SPEED),
        (P.CMD_GET_MOUNT, P.IND_MOUNT),
        (P.CMD_GET_DELAY, P.IND_DELAY),
        (P.CMD_GET_Z, P.IND_Z),
        (P.CMD_GET_AREA, P.IND_DET_AREA),
        (P.CMD_GET_LOWPOWER, P.IND_LOWPOWER),
        (P.CMD_GET_SLEEP, P.IND_SLEEP),
    )

    SENS_CMD = {"low": (P.CMD_SENS_LOW, 0), "mid": (P.CMD_SENS_MID, 1),
                "high": (P.CMD_SENS_HIGH, 2)}
    SPEED_CMD = {"slow": (P.CMD_SPEED_SLOW, 0), "mid": (P.CMD_SPEED_MID, 1),
                 "fast": (P.CMD_SPEED_FAST, 2)}

    def __init__(self, port, dev, rid, log=None, cloud=True, target=True,
                 mount=None, on_cloud=None, on_target=None):
        self.uart_id, self.tx, self.rx = port
        self.uart = self._open_uart()
        self.parser = P.Parser()
        self.dev = dev
        self.rid = rid
        self.log = log or (lambda obj: print(json.dumps(obj)))
        self.on_cloud = on_cloud
        self.on_target = on_target
        self.pc_on = bool(cloud)
        self.tg_on = bool(target)
        self.desired_mount = str(mount).lower() if mount else None
        self.lp_on = False
        self.dump_cloud = False
        self.tf_id = 0
        self.cfg = {"sens": None, "speed": None, "mount": None,
                    "hold": None, "zrange": None, "lowpower": None,
                    "sleep_ms": None, "workmode": None,
                    "noise": None, "det": None}
        self.area = [0, 0, 0, 0]
        self.last_cm = None
        self.last_targets = 0
        self.last_points = []
        now = time.ticks_ms()
        self.st = {"frames": 0, "cloud": 0, "target": 0, "pres": 0,
                   "last_frame": now, "last_hb": now, "last_reinit": now,
                   "last_cfg_emit": now, "cfg_ok": 0,
                   "last_cloud": now, "last_cloud_cmd": 0}

    def _emit(self, obj):
        obj["r"] = self.rid
        self.log(obj)

    def _open_uart(self):
        kw = {"baudrate": 115200, "bits": 8, "parity": None,
              "stop": 1, "tx": self.tx, "rx": self.rx}
        if self.uart_id != 0:
            kw["rxbuf"] = 8192
        return UART(self.uart_id, **kw)

    def _wake(self):
        """拉低 RX0 唤醒模组，再重建 UART。

        实测该脉冲会让模组重启并打印启动横幅，需等它就绪后再发命令，
        否则低功耗关闭/点云开启会被吞掉（表现为只有 t60/a60，没有 p60）。
        """
        try:
            from machine import Pin
            self.uart.deinit()
            Pin(self.tx, Pin.OUT, value=0)
            time.sleep_ms(self.WAKE_MS)
            Pin(self.tx, Pin.IN)
            time.sleep_ms(10)
        except Exception:
            pass
        self.uart = self._open_uart()

    def _rearm(self):
        time.sleep_ms(1200)
        n = self.uart.any()
        if n:
            self.uart.read(n)
        self.parser.buf = bytearray()
        self._send_wait(P.cmd(P.CMD_LOWPOWER_OFF, self._next_id()),
                        (P.MSG_CFG, P.IND_LOWPOWER), timeout=400)
        time.sleep_ms(100)
        if self.tg_on:
            self._send_wait(P.cmd(P.CMD_TARGET_ON, self._next_id()),
                            (P.MSG_CFG,), timeout=250)
        if self.pc_on:
            for _ in range(2):
                self._send_wait(P.cmd(P.CMD_CLOUD_ON, self._next_id()),
                                (P.MSG_CFG,), timeout=250)
                time.sleep_ms(120)
        self.lp_on = False
        self.cfg["lowpower"] = 0

    # ---------- stream ----------

    def tick(self):
        self._pump()
        now = time.ticks_ms()
        st = self.st
        if time.ticks_diff(now, st["last_hb"]) >= self.HB_MS:
            st["last_hb"] = now
            self._emit({"t": "hb60", "ms": now, "n": st["frames"],
                        "pc": st["cloud"], "tg": st["target"],
                        "bad": self.parser.bad, "dev": self.dev})
            if (time.ticks_diff(now, st["last_cfg_emit"]) >=
                    self.CFG_REPEAT_MS):
                st["last_cfg_emit"] = now
                self._emit_cfg()
        if (time.ticks_diff(now, st["last_frame"]) >= self.SILENCE_MS and
                time.ticks_diff(now, st["last_reinit"]) >= self.REINIT_MS):
            st["last_reinit"] = now
            self._emit({"t": "warn", "msg": "60g_silent_reinit", "dev": self.dev})
            if not self.lp_on:
                self._wake()
                self._rearm()
        if (self.pc_on and
                time.ticks_diff(now, st["last_cloud"]) >= 5000 and
                time.ticks_diff(now, st["last_cloud_cmd"]) >= 3000):
            st["last_cloud_cmd"] = now
            self._send_wait(P.cmd(P.CMD_CLOUD_ON, self._next_id()),
                            (P.MSG_CFG,), timeout=150)

    def _pump(self, max_bytes=512):
        n = self.uart.any()
        if not n:
            return []
        if max_bytes and n > max_bytes:
            n = max_bytes
        data = self.uart.read(n)
        if not data:
            return []
        frames = self.parser.feed(data)
        for frame in frames:
            self._handle(frame)
        return frames

    def _handle(self, frame):
        now = time.ticks_ms()
        self.st["last_frame"] = now
        kind = frame["type"]
        data = frame["data"]
        if kind == P.IND_CLOUD:
            pts = P.decode_cloud(data)
            if pts is not None:
                self.st["frames"] += 1
                self.st["cloud"] += 1
                self.st["last_cloud"] = now
                self.last_points = [[round(pt[0], 2), round(pt[1], 2),
                                     round(pt[2], 2)] for pt in pts[:24]]
                if self.on_cloud is not None:
                    try:
                        self.on_cloud(pts, now)
                    except Exception:
                        pass
                if self.dump_cloud and len(data) > 4:
                    self.dump_cloud = False
                    self._emit({"t": "raw60", "ty": "0A08",
                                "n": len(data), "x": P.hexs(data[:160])})
                self._emit({"t": "p60", "ms": now, "n": len(pts),
                            "pc": pts, "dev": self.dev})
        elif kind == P.IND_TARGET:
            tgs = P.decode_targets(data)
            if tgs is not None:
                self.st["frames"] += 1
                self.st["target"] += 1
                self.last_targets = len(tgs)
                if tgs:
                    x, y, z = tgs[0][0], tgs[0][1], tgs[0][2]
                    self.last_cm = int((x * x + y * y + z * z) ** 0.5 * 100)
                else:
                    self.last_cm = 0
                if self.on_target is not None:
                    try:
                        self.on_target(tgs, now)
                    except Exception:
                        pass
                self._emit({"t": "t60", "ms": now, "n": len(tgs),
                            "tg": tgs, "dev": self.dev})
        elif kind == P.IND_AREA:
            ar = P.decode_presence(data)
            if ar is not None:
                self.area = (ar + [0, 0, 0, 0])[:4]
                self.st["pres"] += 1
                self._emit({"t": "a60", "ms": now, "ar": self.area,
                            "dev": self.dev})
        elif kind in (P.IND_NOISE_AREA, P.IND_DET_AREA):
            boxes = P.decode_areas(data)
            if boxes is not None:
                key = "noise" if kind == P.IND_NOISE_AREA else "det"
                self.cfg[key] = boxes
                self._emit({"t": "area60", "ms": now, key: boxes,
                            "dev": self.dev})
        elif kind == P.IND_DELAY:
            self.cfg["hold"] = P.decode_u32(data)
            self._emit_cfg()
        elif kind == P.IND_SENS:
            self.cfg["sens"] = P.decode_u8(data)
            self._emit_cfg()
        elif kind == P.IND_SPEED:
            self.cfg["speed"] = P.decode_u8(data)
            self._emit_cfg()
        elif kind == P.IND_Z:
            self.cfg["zrange"] = P.decode_z(data)
            self._emit_cfg()
        elif kind == P.IND_MOUNT:
            self.cfg["mount"] = P.decode_u8(data)
            self._emit_cfg()
        elif kind == P.IND_LOWPOWER:
            val = P.decode_u8(data)
            self.cfg["lowpower"] = val
            if val is not None:
                self.lp_on = bool(val)
            self._emit_cfg()
        elif kind == P.IND_SLEEP:
            val = P.decode_u32(data)
            if val is None and len(data) >= 1:
                val = data[0]
            self.cfg["sleep_ms"] = val
            self._emit_cfg()
        elif kind == P.IND_WORKMODE:
            self.cfg["workmode"] = P.decode_u8(data)
            self._emit_cfg()

    def _emit_cfg(self):
        obj = {"t": "cfg60", "ms": time.ticks_ms(), "dev": self.dev,
               "cloud": self.pc_on, "target": self.tg_on}
        obj.update(self.cfg)
        self.st["last_cfg_emit"] = obj["ms"]
        self._emit(obj)

    # ---------- commands ----------

    def _next_id(self):
        self.tf_id = (self.tf_id + 1) & 0x7FFF
        return self.tf_id

    def _send_wait(self, raw, ack_types=(), timeout=None):
        """发送一帧，最多等待 timeout；收到任一预期上报返回 True。

        本模组多数动作命令不回 0x0201 ACK，而是回 0x0A0D-0x0A14 配置上报，
        超时只表示没抓到回执，命令仍按已发送处理。
        """
        timeout = self.CMD_WAIT_MS if timeout is None else timeout
        if isinstance(ack_types, int):
            ack_types = (ack_types,)
        self.uart.write(raw)
        deadline = time.ticks_add(time.ticks_ms(), timeout)
        while time.ticks_diff(deadline, time.ticks_ms()) > 0:
            for frame in self._pump():
                if frame["type"] in ack_types:
                    self.st["cfg_ok"] = time.ticks_ms()
                    return True
            time.sleep_ms(2)
        return False

    def _query_all(self):
        acked = False
        for command, indicator in self.READBACK:
            if command == P.CMD_GET_AREA:
                # 0x02 会连续回报 0x0A0B（干扰区）与 0x0A0C（检测区）两条帧
                got = self._send_wait(
                    P.cmd(command, self._next_id()),
                    (P.IND_DET_AREA,), timeout=400)
                acked = got or acked
                time.sleep_ms(100)
                self._pump()
            else:
                got = self._send_wait(
                    P.cmd(command, self._next_id()),
                    (P.MSG_CFG, indicator), timeout=300)
                acked = got or acked
                time.sleep_ms(60)
                self._pump()
        return acked

    def boot(self):
        """唤醒、退出低功耗、开上报、读回配置（必要时同步默认安装方式）；返回是否收到任一回执。"""
        self._wake()
        self._rearm()
        acked = self._query_all()
        if self.desired_mount in ("top", "side"):
            want_code = 0 if self.desired_mount == "top" else 1
            if self.cfg.get("mount") != want_code:
                cmd_id = P.CMD_MOUNT_TOP if want_code == 0 else P.CMD_MOUNT_SIDE
                self._send_wait(P.cmd(cmd_id, self._next_id()),
                                (P.MSG_CFG, P.IND_MOUNT), timeout=350)
                time.sleep_ms(120)
                self._query_all()
        self._emit_cfg()
        return acked

    def control(self, name, value=None):
        """PC 下行控制。返回 (ok, 说明)；ok 表示已发送，ack 表示抓到回执。"""
        name = (name or "").lower()
        acked = False
        try:
            if name == "cloud":
                self.pc_on = bool(value)
                acked = self._send_wait(
                    P.cmd(P.CMD_CLOUD_ON if self.pc_on else P.CMD_CLOUD_OFF,
                          self._next_id()), (P.MSG_CFG,), timeout=140)
            elif name == "target":
                self.tg_on = bool(value)
                acked = self._send_wait(
                    P.cmd(P.CMD_TARGET_ON if self.tg_on else P.CMD_TARGET_OFF,
                          self._next_id()), (P.MSG_CFG,), timeout=140)
            elif name == "sens":
                key = str(value).lower()
                if key not in self.SENS_CMD:
                    raise ValueError("sens must be low/mid/high")
                cmd_id, code = self.SENS_CMD[key]
                self.cfg["sens"] = code
                acked = self._send_wait(
                    P.cmd(cmd_id, self._next_id()), (P.MSG_CFG, P.IND_SENS))
            elif name == "speed":
                key = str(value).lower()
                if key not in self.SPEED_CMD:
                    raise ValueError("speed must be slow/mid/fast")
                cmd_id, code = self.SPEED_CMD[key]
                self.cfg["speed"] = code
                acked = self._send_wait(
                    P.cmd(cmd_id, self._next_id()), (P.MSG_CFG, P.IND_SPEED))
            elif name == "mount":
                is_top = str(value).lower() == "top"
                self.cfg["mount"] = 0 if is_top else 1
                acked = self._send_wait(
                    P.cmd(P.CMD_MOUNT_TOP if is_top else P.CMD_MOUNT_SIDE,
                          self._next_id()), (P.MSG_CFG, P.IND_MOUNT))
            elif name == "hold":
                sec = max(0, min(65535, int(value)))
                self.cfg["hold"] = sec
                acked = self._send_wait(
                    P.cmd_delay(sec, self._next_id()),
                    (P.MSG_CFG_DELAY, P.IND_DELAY))
            elif name == "sleep":
                ms = max(10, min(60000, int(value)))
                self.cfg["sleep_ms"] = ms
                acked = self._send_wait(
                    P.cmd_sleep_ms(ms, self._next_id()),
                    (P.MSG_CFG_SLEEP, P.IND_SLEEP))
            elif name == "lowpower":
                self.lp_on = bool(value)
                self.cfg["lowpower"] = 1 if self.lp_on else 0
                acked = self._send_wait(
                    P.cmd(P.CMD_LOWPOWER_ON if self.lp_on
                          else P.CMD_LOWPOWER_OFF, self._next_id()),
                    (P.MSG_CFG, P.IND_LOWPOWER))
            elif name == "zrange":
                pair = value if isinstance(value, (list, tuple)) else []
                if len(pair) != 2:
                    raise ValueError("zrange needs [zmin, zmax]")
                zmin, zmax = round(float(pair[0]), 3), round(float(pair[1]), 3)
                self.cfg["zrange"] = [zmin, zmax]
                acked = self._send_wait(
                    P.cmd_z(zmin, zmax, self._next_id()),
                    (P.MSG_CFG_Z, P.IND_Z))
            elif name == "area":
                box = value if isinstance(value, (list, tuple)) else []
                if len(box) != 7:
                    raise ValueError("area needs [id,xmin,xmax,ymin,ymax,zmin,zmax]")
                aid = int(box[0])
                coords = [round(float(v), 3) for v in box[1:7]]
                acked = self._send_wait(
                    P.cmd_area(aid, coords[0], coords[1], coords[2],
                               coords[3], coords[4], coords[5], self._next_id()),
                    (P.MSG_CFG_AREA, P.IND_NOISE_AREA, P.IND_DET_AREA))
                key = "det" if aid >= 4 else "noise"
                if isinstance(self.cfg.get(key), list) and (aid % 4) < len(self.cfg[key]):
                    self.cfg[key][aid % 4] = coords
            elif name == "query":
                acked = self._query_all()
            elif name == "auto_noise":
                acked = self._send_wait(
                    P.cmd(P.CMD_AUTO_NOISE, self._next_id()),
                    (P.MSG_CFG, P.IND_NOISE_AREA, P.IND_DET_AREA),
                    timeout=600)
            elif name == "clear_noise":
                acked = self._send_wait(
                    P.cmd(P.CMD_CLEAR_NOISE, self._next_id()),
                    (P.MSG_CFG, P.IND_NOISE_AREA), timeout=400)
                time.sleep_ms(80)
                self._send_wait(P.cmd(P.CMD_GET_AREA, self._next_id()),
                                (P.IND_DET_AREA,), timeout=300)
            elif name == "reset_det":
                acked = self._send_wait(
                    P.cmd(P.CMD_RESET_DET, self._next_id()),
                    (P.MSG_CFG, P.IND_DET_AREA), timeout=400)
                time.sleep_ms(80)
                self._send_wait(P.cmd(P.CMD_GET_AREA, self._next_id()),
                                (P.IND_DET_AREA,), timeout=300)
            elif name == "reset_absent":
                acked = self._send_wait(
                    P.cmd(P.CMD_RESET_ABSENT, self._next_id()),
                    (P.MSG_CFG, P.IND_AREA), timeout=400)
            elif name == "wake":
                self._wake()
                self._rearm()
                acked = True
            elif name == "dumpcloud":
                self.dump_cloud = True
                acked = True
            elif name == "raw":
                raw = bytes.fromhex(str(value).replace(" ", ""))
                self.uart.write(raw)
            else:
                return False, "unknown command %s" % name
        except Exception as exc:
            self._emit({"t": "ctl60", "c": name, "ok": False,
                        "msg": repr(exc), "dev": self.dev})
            return False, repr(exc)
        self._emit({"t": "ctl60", "c": name, "v": value, "ok": True,
                    "ack": bool(acked), "dev": self.dev})
        if name != "raw":
            self._emit_cfg()
        return True, "ok" if acked else "sent"
