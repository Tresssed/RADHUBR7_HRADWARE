"""One LD2410S channel: UART + parser + config FSM + energy window + tracker.

Each radar owns a RadarUnit so several radars can share one board without
touching each other's UART, config handshake or hysteresis state.
"""

import time
import json
import math
from machine import UART

import ld2410s as R
from events import Tracker

try:
    import nn_model
except ImportError:
    nn_model = None


class EnergyWindow:
    def __init__(self, n):
        self.n = n
        self.logs = [[0.0] * 16 for _ in range(n)]
        self.sums = [0.0] * 16
        self.sumsq = [0.0] * 16
        self.i = 0
        self.count = 0

    def push(self, gates):
        old = self.logs[self.i]
        for k in range(16):
            v = math.log(gates[k] + 1.0)
            prev = old[k]
            self.sums[k] += v - prev
            self.sumsq[k] += v * v - prev * prev
            old[k] = v
        self.i = (self.i + 1) % self.n
        if self.count < self.n:
            self.count += 1

    def feats(self):
        count = self.count or 1
        mean = [s / count for s in self.sums]
        std = []
        for k in range(16):
            var = self.sumsq[k] / count - mean[k] * mean[k]
            if var < 0.0:
                var = 0.0
            std.append(math.sqrt(var))
        return mean + std


class RadarUnit:
    ACK_TIMEOUT_MS = 350
    CFG_IDLE_MS = 2000
    HB_MS = 5000
    CFG_REPEAT_MS = 15000
    SILENCE_MS = 15000
    RECFG_MIN_MS = 15000
    RECFG_NO_STD_MS = 8000

    RATE_VALUE = 80
    FIRST_VARIANT = "B"
    PARAM_ID_MAX = 0x0005
    PARAM_ID_MIN = 0x000A
    PARAM_ID_DELAY = 0x0006
    PARAM_ID_STATUS_RATE = 0x0002
    PARAM_ID_DIST_RATE = 0x000C
    PARAM_ID_SPEED = 0x000B

    def __init__(self, port, dev, rid, on_event=None, present_on=0.65,
                 present_off=0.35, on_frames=3, off_ms=30000, log=None,
                 dual_score=None):
        uart_id, tx, rx = port
        kw = {"baudrate": 115200, "bits": 8, "parity": None,
              "stop": 1, "tx": tx, "rx": rx}
        if uart_id != 0:
            kw["rxbuf"] = 2048
        self.uart = UART(uart_id, **kw)
        self.parser = R.Parser()
        self.dev = dev
        self.rid = rid
        self.on_event = on_event
        self.dual_score = dual_score
        self.log = log or (lambda obj: print(json.dumps(obj)))
        self.win = (nn_model.Feats() if hasattr(nn_model, "Feats")
                    else EnergyWindow(nn_model.WINDOW)) if nn_model is not None else None
        self.present_on = present_on
        self.present_off = present_off
        self.on_frames = on_frames
        self.off_ms = off_ms
        self.tracker = Tracker(present_on, present_off, on_frames, off_ms)
        self.want_feats = False
        self.desired_mode = None     # None=自动标准帧("B"/"A"), "short"=极简帧
        self.last_p = None
        self.last_cm = None
        self.last_st = None
        self.last_gates = None
        self.ev_seq = 0
        self.summary = None
        now = time.ticks_ms()
        self.st = {
            "frames": 0,
            "last_frame": now,
            "last_hb": now,
            "last_cfg_ok": None,
            "last_cfg_emit": 0,
            "cfg_time": 0,
            "last_recfg": 0,
            "std_seen": False,
            "presence_seen": False,
            "warned": False,
        }

    def _emit(self, obj):
        obj["r"] = self.rid
        self.log(obj)

    # ---------- frame stream ----------

    def tick(self):
        self._pump()
        now = time.ticks_ms()
        st = self.st

        if time.ticks_diff(now, st["last_hb"]) >= self.HB_MS:
            st["last_hb"] = now
            self._emit({"t": "hb", "ms": now, "n": st["frames"],
                        "bad": self.parser.bad, "dev": self.dev})
            if (self.summary is not None and
                    time.ticks_diff(now, st["last_cfg_emit"]) >= self.CFG_REPEAT_MS):
                st["last_cfg_emit"] = now
                self._emit(self.summary)

        want_std = self.desired_mode != "short"
        if (want_std and not st["warned"] and self.summary is not None and
                not st["std_seen"] and st["presence_seen"] and
                time.ticks_diff(now, st["cfg_time"]) >= 8000):
            st["warned"] = True
            self._emit({"t": "warn", "msg": "std_frames_not_seen", "dev": self.dev})

        if time.ticks_diff(now, st["last_frame"]) >= self.SILENCE_MS:
            if time.ticks_diff(now, st["last_recfg"]) >= self.RECFG_MIN_MS:
                st["last_recfg"] = now
                self.configure()
        elif (want_std and not st["std_seen"] and
                time.ticks_diff(now, st["cfg_time"]) >= self.RECFG_NO_STD_MS and
                time.ticks_diff(now, st["last_recfg"]) >= self.RECFG_MIN_MS):
            st["last_recfg"] = now
            self.configure()

    def _pump(self, max_bytes=160):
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
        kind = frame.get("kind")
        if kind == "std":
            self.st["frames"] += 1
            self.st["std_seen"] = True
            self.last_st = frame["st"]
            self.last_cm = frame["cm"]
            self.last_gates = frame["g"]
            obj = {"t": "d", "ms": now, "st": frame["st"], "cm": frame["cm"],
                   "rsv": frame["rsv"], "g": frame["g"], "dev": self.dev}
            p24 = None
            if self.win is not None:
                self.win.push(frame["g"])
                if self.win.count >= self.win.n:
                    feats = self.win.feats()
                    p24 = nn_model.prob(feats)
                    if self.want_feats:
                        obj["f"] = [round(v, 4) for v in feats]
            p_dual = None
            if self.dual_score is not None:
                try:
                    p_dual = self.dual_score(frame["g"], frame["cm"], now)
                except Exception:
                    p_dual = None
            p_use = p_dual if p_dual is not None else p24
            if p_use is not None:
                obj["p"] = round(p_use, 3)
                if p_dual is not None:
                    obj["src"] = "dual"
                    if p24 is not None:
                        obj["p24"] = round(p24, 3)
                else:
                    obj["src"] = "24g"
                self.last_p = p_use
                self.last_cm = frame["cm"]
                ev = self.tracker.update(p_use, frame["cm"], now)
                if ev is not None and self.on_event is not None:
                    self.on_event(self, ev)
            self._emit(obj)
        elif kind == "short":
            self.st["frames"] += 1
            self.last_cm = frame["cm"]
            if frame["st"] in (2, 3):
                self.st["presence_seen"] = True
            self._emit({"t": "s", "ms": now, "st": frame["st"],
                        "cm": frame["cm"], "dev": self.dev})

    # ---------- config handshake ----------

    def send(self, cmd, data=b"", timeout=None, retries=1):
        timeout = self.ACK_TIMEOUT_MS if timeout is None else timeout
        frame = R.cmd_frame(cmd, data)
        for _ in range(retries + 1):
            self.uart.write(frame)
            deadline = time.ticks_add(time.ticks_ms(), timeout)
            while time.ticks_diff(deadline, time.ticks_ms()) > 0:
                for got in self._pump(max_bytes=0):
                    if got.get("kind") == "cmd" and got.get("cmd") == (cmd | 0x0100):
                        return got
                time.sleep_ms(2)
        return None

    @staticmethod
    def status_of(ack):
        payload = ack.get("payload", b"")
        if len(payload) < 2:
            return -1
        return R.le16(payload, 0)

    def ensure_cfg(self, force=False):
        now = time.ticks_ms()
        ok_at = self.st["last_cfg_ok"]
        if not force and ok_at is not None and time.ticks_diff(now, ok_at) <= self.CFG_IDLE_MS:
            return True
        ack = self.send(R.CFG_ENABLE, R.u16(1))
        if ack is None or self.status_of(ack) != 0:
            self._emit({"t": "err", "where": "0x00ff", "msg": "enable failed",
                        "dev": self.dev})
            return False
        self.st["last_cfg_ok"] = time.ticks_ms()
        self._emit({"t": "ack", "c": "00ff", "raw": R.hexs(ack["raw"]),
                    "dev": self.dev})
        return True

    def end_cfg(self):
        self.send(R.CFG_END)
        self.st["last_cfg_ok"] = None

    def cfg_cmd(self, cmd, data, label):
        if not self.ensure_cfg():
            return None
        ack = self.send(cmd, data)
        if ack is None:
            self._emit({"t": "err", "where": label, "msg": "no ack", "dev": self.dev})
            return None
        self.st["last_cfg_ok"] = time.ticks_ms()
        self._emit({"t": "ack", "c": label, "raw": R.hexs(ack["raw"]),
                    "dev": self.dev})
        return ack

    @staticmethod
    def fmt_version(values):
        if not values:
            return None
        if max(values) < 1000:
            return "%d.%d.%d" % values
        return "hex:%04x:%04x:%04x" % values

    def _apply_mode(self, mode):
        if mode not in R.MODE_VALUE:
            raise ValueError("unknown mode %r" % (mode,))
        if not self.ensure_cfg():
            return False, "no_cfg"
        ack = self.send(R.CMD_OUTPUT_MODE, R.MODE_VALUE[mode])
        raw = R.hexs(ack["raw"]) if ack is not None else "no_ack"
        self.end_cfg()
        ok = ack is not None and self.status_of(ack) == 0
        return ok, raw

    def _read_params_now(self):
        ack = self.cfg_cmd(R.CMD_READ_PARAMS, R.params_request_data(), "0071")
        if ack is not None and self.status_of(ack) == 0:
            return R.decode_params(ack["payload"][2:])
        return None

    def configure(self):
        st = self.st
        st["std_seen"] = False
        st["presence_seen"] = False
        st["warned"] = False
        st["cfg_time"] = time.ticks_ms()
        st["last_recfg"] = st["cfg_time"]

        if not self.ensure_cfg(force=True):
            self._emit({"t": "warn", "msg": "cfg_failed", "dev": self.dev})
            return None

        version_raw = ""
        version = None
        ack = self.cfg_cmd(R.CMD_VERSION, b"", "0000")
        if ack is not None:
            version_raw = R.hexs(ack["raw"])
            if len(ack["payload"]) >= 6:
                version = R.decode_version(ack["payload"])

        sn = None
        ack = self.cfg_cmd(R.CMD_SN, b"", "0011")
        if ack is not None and self.status_of(ack) == 0:
            sn = R.decode_sn(ack["payload"])

        params = self._read_params_now()

        def read_thresholds(cmd, label):
            ack = self.cfg_cmd(cmd, R.thresholds_request_data(), label)
            if ack is not None and self.status_of(ack) == 0:
                return R.decode_thresholds(ack["payload"][2:])
            return None

        trig = read_thresholds(R.CMD_READ_TRIG, "0073")
        hold = read_thresholds(R.CMD_READ_HOLD, "0077")

        if params is not None:
            max_gate, min_gate, delay, _srate, _drate, speed = params
            pairs = (
                (self.PARAM_ID_MAX, max_gate),
                (self.PARAM_ID_MIN, min_gate),
                (self.PARAM_ID_DELAY, delay),
                (self.PARAM_ID_STATUS_RATE, self.RATE_VALUE),
                (self.PARAM_ID_DIST_RATE, self.RATE_VALUE),
                (self.PARAM_ID_SPEED, speed),
            )
        else:
            pairs = (
                (self.PARAM_ID_STATUS_RATE, self.RATE_VALUE),
                (self.PARAM_ID_DIST_RATE, self.RATE_VALUE),
            )
        ack = self.cfg_cmd(R.CMD_WRITE_PARAMS, R.params_payload(pairs), "0070")
        wrote_ok = ack is not None and self.status_of(ack) == 0
        if not wrote_ok:
            self._emit({"t": "warn", "msg": "param_write_failed", "dev": self.dev})

        if self.desired_mode in R.MODE_VALUE:
            variants = [self.desired_mode]
        else:
            variants = [self.FIRST_VARIANT]
            for candidate in ("A", "B"):
                if candidate != self.FIRST_VARIANT:
                    variants.append(candidate)

        mode_acks = {}
        chosen = None
        for variant in variants:
            ok, raw = self._apply_mode(variant)
            mode_acks[variant] = raw
            if ok:
                chosen = variant
                break
            self._emit({"t": "warn", "msg": "mode_%s_rejected" % variant,
                        "dev": self.dev})
            time.sleep_ms(100)

        if chosen is None and self.desired_mode != "short":
            self._emit({"t": "warn", "msg": "std_mode_unconfirmed", "dev": self.dev})

        summary = {
            "t": "cfg",
            "dev": self.dev,
            "fw": self.fmt_version(version),
            "fwraw": version_raw,
            "sn": sn,
            "max": params[0] if params else None,
            "min": params[1] if params else None,
            "delay": params[2] if params else None,
            "srate": (self.RATE_VALUE / 10.0) if wrote_ok else (params[3] / 10.0 if params else None),
            "drate": (self.RATE_VALUE / 10.0) if wrote_ok else (params[4] / 10.0 if params else None),
            "speed": params[5] if params else None,
            "trig": list(trig) if trig is not None else None,
            "hold": list(hold) if hold is not None else None,
            "mode": chosen,
            "feats": self.want_feats,
            "acks": mode_acks,
        }
        self.summary = summary
        st["last_cfg_emit"] = time.ticks_ms()
        self._emit(summary)
        return summary

    def control(self, name, value=None):
        """PC 下行控制。返回 (ok, note)。"""
        name = (name or "").lower()
        try:
            if name in ("recfg", "configure", "query"):
                s = self.configure()
                return (s is not None), ("configured" if s is not None else "cfg_failed")
            if name == "params":
                if not isinstance(value, dict):
                    return False, "params must be dict"
                if not self.ensure_cfg(force=True):
                    return False, "enable failed"
                cur = self._read_params_now() or (8, 0, 10, self.RATE_VALUE, self.RATE_VALUE, 10)
                max_g = int(value.get("max", cur[0]))
                min_g = int(value.get("min", cur[1]))
                delay = int(value.get("delay", cur[2]))
                srate = int(round(float(value["srate"]) * 10)) if "srate" in value else cur[3]
                drate = int(round(float(value["drate"]) * 10)) if "drate" in value else cur[4]
                speed = int(value.get("speed", cur[5]))
                max_g = max(1, min(16, max_g))
                min_g = max(0, min(max_g - 1, min_g))
                delay = max(1, min(3600, delay))
                srate = max(5, min(100, srate))
                drate = max(5, min(100, drate))
                speed = max(1, min(100, speed))
                pairs = (
                    (self.PARAM_ID_MAX, max_g),
                    (self.PARAM_ID_MIN, min_g),
                    (self.PARAM_ID_DELAY, delay),
                    (self.PARAM_ID_STATUS_RATE, srate),
                    (self.PARAM_ID_DIST_RATE, drate),
                    (self.PARAM_ID_SPEED, speed),
                )
                ack = self.cfg_cmd(R.CMD_WRITE_PARAMS, R.params_payload(pairs), "0070")
                ok = ack is not None and self.status_of(ack) == 0
                rd = self._read_params_now() if ok else None
                self.end_cfg()
                if ok:
                    vals = rd or (max_g, min_g, delay, srate, drate, speed)
                    self.RATE_VALUE = vals[3]
                    if self.summary is None:
                        self.summary = {"t": "cfg", "dev": self.dev}
                    self.summary.update({
                        "max": vals[0], "min": vals[1], "delay": vals[2],
                        "srate": vals[3] / 10.0, "drate": vals[4] / 10.0,
                        "speed": vals[5], "feats": self.want_feats,
                    })
                    self.st["last_cfg_emit"] = time.ticks_ms()
                    self._emit(self.summary)
                return ok, ("ok" if ok else "write_failed")
            if name == "mode":
                m = str(value).strip()
                m_key = "short" if m.lower() == "short" else m.upper()
                if m_key not in R.MODE_VALUE:
                    return False, "mode must be A/B/short"
                ok, raw = self._apply_mode(m_key)
                if ok:
                    self.desired_mode = m_key
                    self.st["std_seen"] = (m_key == "short")
                    self.st["cfg_time"] = time.ticks_ms()
                    if self.summary is None:
                        self.summary = {"t": "cfg", "dev": self.dev}
                    self.summary["mode"] = m_key
                    self._emit(self.summary)
                return ok, ("mode=%s" % m_key if ok else raw)
            if name == "feats":
                self.want_feats = bool(value)
                if self.summary is not None:
                    self.summary["feats"] = self.want_feats
                    self._emit(self.summary)
                return True, "feats=%s" % self.want_feats
            if name == "reset_tracker":
                self.tracker = Tracker(self.present_on, self.present_off,
                                       self.on_frames, self.off_ms)
                return True, "tracker reset"
            if name == "raw":
                raw = bytes.fromhex(str(value).replace(" ", ""))
                self.uart.write(raw)
                return True, "sent %dB" % len(raw)
            return False, "unknown 24g command %s" % name
        except Exception as exc:
            return False, repr(exc)

    def boot(self):
        """Run the config handshake up to three times; returns summary or None."""
        self._pump()
        for _ in range(3):
            try:
                summary = self.configure()
            except Exception as exc:
                self._emit({"t": "err", "where": "configure",
                            "msg": repr(exc), "dev": self.dev})
                summary = None
            if summary is not None:
                return summary
            time.sleep_ms(1000)
        return None
