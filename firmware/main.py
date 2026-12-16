"""R7 双雷达完整固件：LD2410S(24G) + LD6002B(60G) + EC200U(4G) + 板载遥测。

- 3 路硬件 UART 并行（需刷入关闭 UART0 REPL 的 MicroPython 固件，如 SEEED_XIAO_ESP32S3）：
    UART2 (GPIO15/16) -> 24G LD2410S（radar-01）
    UART1 (GPIO17/18) -> 60G LD6002B（radar-02）
    UART0 (GPIO6/7)   -> 4G  EC200U-CN（若 UART0 被占用则优雅降级为 2-UART 纯 USB 调试）
- I2C0 (GPIO8/9) -> INA219(0x40), AHT20-F(0x38), LIS2DH12TR(0x19)
- MQTT 保持 radar-01 / radar-02 独立上报，与现有 seat 后端 100% 兼容。

下行命令（USB CDC JSON 行）：
  {"c":"60","cmd":"cloud|target|sens|speed|mount|hold|sleep|lowpower|zrange|area|query|auto_noise|clear_noise|reset_det|reset_absent|wake|dumpcloud|raw","v":...}
  {"c":"24","cmd":"recfg|query|params|mode|feats|reset_tracker|raw","v":...}
  {"c":"4g","cmd":"status|hb|telemetry|reconnect"}
  {"c":"sys","cmd":"scan|info|pwr","v":...}
  {"c":"ping"}
"""

import gc
import json
import sys
import time

import config
import modem_power
import out
from radar24 import RadarUnit
from radar60 import Radar60
from sensors import BoardSensors


def emit(obj):
    out.emit(obj)


class Console:
    """按行非阻塞读取 stdin：每行处理完立即返回，避免阻塞主循环。"""

    def __init__(self):
        self.buf = ""
        self.poll = None
        self.sel = None
        try:
            import select
            self.poll = select.poll()
            self.poll.register(sys.stdin, select.POLLIN)
        except Exception:
            try:
                import select
                self.sel = select
            except Exception as exc:
                emit({"t": "warn", "msg": "console_unavailable", "x": repr(exc)})

    def _ready(self):
        if self.poll is not None:
            try:
                return bool(self.poll.poll(0))
            except Exception:
                return False
        if self.sel is not None:
            try:
                return bool(self.sel.select([sys.stdin], [], [], 0)[0])
            except Exception:
                return False
        return False

    def lines(self):
        done = []
        for _ in range(128):
            if not self._ready():
                break
            ch = sys.stdin.read(1)
            if not ch:
                break
            if ch == "\n":
                line = self.buf.strip()
                self.buf = ""
                if line:
                    done.append(line)
                break
            elif ch != "\r":
                self.buf += ch
                if len(self.buf) > 4096:
                    self.buf = ""
        return done


def _board_info(uart_mode, sens, up):
    gc.collect()
    return {
        "board": config.BOARD,
        "v": config.FW_VERSION,
        "node": getattr(config, "NODE_ID", "R7-01"),
        "dev": config.DEVICE_ID,
        "devs": [config.DEV24, config.DEV60],
        "uart_mode": uart_mode,
        "i2c": sens.devs,
        "mem_free": gc.mem_free(),
        "mem_alloc": gc.mem_alloc(),
        "pwr_on": sens.pwr_enabled,
        "uplink": up is not None,
        "uplink_mode": getattr(config, "UPLINK_MODE", "http"),
    }


def _build_telemetry_snapshot(sens, u24, u60, now):
    caps = ["radar24", "radar60", "4g"]
    if sens.ina_ok:
        caps.append("ina219")
    if sens.aht_ok:
        caps.append("aht20")
    if sens.lis_ok:
        caps.append("lis2dh12")

    r24 = {
        "distance_cm": u24.last_cm,
        "p": round(u24.last_p, 3) if u24.last_p is not None else None,
        "state": u24.tracker.state,
        "st": u24.last_st,
        "pres_pin": sens.pres24(),
    }
    if u24.last_gates is not None:
        r24["gates"] = list(u24.last_gates)

    r60 = {
        "targets": u60.last_targets,
        "distance_cm": u60.last_cm,
        "zones": list(u60.area),
        "pres_pin": sens.pres60(),
    }
    if u60.last_points:
        r60["points"] = list(u60.last_points)

    stats = {
        "uptime_ms": now,
        "mem_free": gc.mem_free(),
        "r24_frames": u24.st["frames"],
        "r24_bad": u24.parser.bad,
        "r60_frames": u60.st["frames"],
        "r60_bad": u60.parser.bad,
    }
    if sens.aht_ok and sens.temp is not None:
        stats["temp_c"] = sens.temp
        stats["rh"] = sens.rh
    if sens.lis_ok and sens.last_tilt is not None:
        stats["tilt_deg"] = sens.last_tilt

    snap = {
        "caps": caps,
        "radar24": r24,
        "radar60": r60,
        "stats": stats,
    }
    if sens.last_pwr:
        snap["power"] = dict(sens.last_pwr)
    return snap


def run_command(line, u24, u60, sens, up, uart_mode):
    try:
        msg = json.loads(line)
    except ValueError:
        emit({"t": "err", "where": "console", "msg": "bad_json"})
        return
    if not isinstance(msg, dict):
        emit({"t": "err", "where": "console", "msg": "bad_json"})
        return
    c = str(msg.get("c", ""))
    cmd = msg.get("cmd")
    val = msg.get("v")

    if c == "60":
        ok, note = u60.control(cmd, val)
    elif c == "24":
        ok, note = u24.control(cmd, val)
    elif c == "4g":
        if up is None:
            ok, note = False, "uplink_disabled (%s)" % uart_mode
        elif cmd == "status":
            up.emit_status(request_refresh=True)
            ok, note = True, "status"
        elif cmd == "hb":
            up.force_hb()
            ok, note = True, "hb_queued"
        elif cmd == "telemetry":
            up.update_telemetry(
                _build_telemetry_snapshot(sens, u24, u60, time.ticks_ms())
            )
            up.force_telemetry()
            ok, note = True, "telemetry_queued"
        elif cmd == "reconnect":
            up.reconnect()
            ok, note = True, "reconnecting"
        else:
            ok, note = False, "unknown 4g command"
    elif c == "sys":
        if cmd == "scan":
            devs = sens.scan_and_init()
            emit({"t": "sys", "ms": time.ticks_ms(), "i2c": devs})
            ok, note = True, ",".join(devs)
        elif cmd == "info":
            emit({"t": "sys", "ms": time.ticks_ms(),
                  "info": _board_info(uart_mode, sens, up)})
            ok, note = True, "ok"
        elif cmd == "pwr":
            sens.pwr_enabled = bool(val) if val is not None else (not sens.pwr_enabled)
            ok, note = True, "pwr=%s" % sens.pwr_enabled
        else:
            ok, note = False, "unknown sys command"
    elif c == "ping":
        emit({"t": "pong", "ms": time.ticks_ms()})
        ok, note = True, "pong"
    else:
        ok, note = False, "unknown target"

    emit({"t": "ctl", "c": c, "cmd": cmd, "ok": bool(ok), "note": note})


def main():
    gc.collect()
    mem_free = gc.mem_free()
    psram_mb = round((mem_free + gc.mem_alloc()) / 1048576.0, 2)
    emit({"t": "hi", "v": config.FW_VERSION, "board": config.BOARD,
          "dev": config.DEVICE_ID, "mem": mem_free, "psram_mb": psram_mb})
    time.sleep_ms(200)

    sens = BoardSensors(config)
    up = None

    def on_event24(unit, ev):
        if up is not None:
            up.status(unit.dev, ev.get("p"), ev.get("cm"), unit.tracker.state)
            if ev["ev"] in ("present", "absent"):
                up.offer(unit.dev, ev)

    u24 = RadarUnit(config.RADAR24_PORT, config.DEV24, 0,
                    on_event=on_event24,
                    present_on=config.PRESENT_ON,
                    present_off=config.PRESENT_OFF,
                    on_frames=config.ON_FRAMES,
                    off_ms=config.OFF_MS,
                    log=emit)
    u60 = Radar60(config.RADAR60_PORT, config.DEV60, 1, log=emit,
                  cloud=True, target=True)

    u24.boot()
    u60.boot()

    modem = False
    uart_mode = "3uart"
    modem_note = "off"
    if config.UPLINK != "off":
        try:
            modem, modem_note = modem_power.ensure_on(config.MODEM_PORT, emit)
            if modem_note.startswith("uart_err:"):
                uart_mode = "2uart_no4g"
                emit({"t": "warn", "msg": "uart0_locked", "x": modem_note})
            elif modem or config.UPLINK == "force":
                import uplink
                uart_id, tx, rx = config.MODEM_PORT
                up = uplink.Uplink(config, uart_id=uart_id, tx=tx, rx=rx)
                up.start()
        except Exception as exc:
            uart_mode = "2uart_no4g"
            modem_note = repr(exc)
            emit({"t": "warn", "msg": "uplink_init_failed", "x": modem_note})

    emit({"t": "role",
          "role": "gateway" if up is not None else "debug",
          "modem": modem,
          "modem_note": modem_note,
          "uart_mode": uart_mode,
          "i2c": sens.devs,
          "devs": [config.DEV24, config.DEV60]})

    console = Console()
    last60 = None
    last_tele_feed = 0

    while True:
        try:
            u24.tick()
            u60.tick()
            sens.tick(emit)

            for line in console.lines():
                run_command(line, u24, u60, sens, up, uart_mode)

            # 60G 存在态独立上报到 radar-02（兼容 seat 后端）
            if u60.st["pres"] > 0:
                state60 = "present" if any(u60.area) else "absent"
                if state60 != last60:
                    last60 = state60
                    if up is not None:
                        up.status(config.DEV60, None, u60.last_cm, state60)
                        up.offer(config.DEV60,
                                 {"ev": state60, "p": None,
                                  "cm": u60.last_cm})

            # 定期向 4G 上行线程更新节点遥测快照（仅内存字典，无阻塞）
            if up is not None:
                now_ms = time.ticks_ms()
                if (last_tele_feed == 0 or
                        time.ticks_diff(now_ms, last_tele_feed) >= 2000):
                    last_tele_feed = now_ms
                    up.update_telemetry(
                        _build_telemetry_snapshot(sens, u24, u60, now_ms)
                    )

            time.sleep_ms(5)
        except Exception as exc:
            emit({"t": "err", "where": "loop", "msg": repr(exc)})
            time.sleep_ms(200)


main()
