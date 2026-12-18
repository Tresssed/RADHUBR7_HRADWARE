"""EC200U 电源时序 + AT 探测（J8: GPIO13 PWRKEY / GPIO12 RESET / GPIO11 P_EN）。

P_EN 低有效（拉高关断）；PWRKEY 拉高 >=2 s 开机；RESET 拉高 >=300 ms（实测 350 ms）复位。
注意：先探测 AT 再决定是否拉 PWR_EN / PWRKEY，避免把已开机注册的模组意外重启；
对 UART(0) 不传 rxbuf 参数，并在 UART(0) 被 REPL 占用时返回可读错误而不崩溃。
"""

import time
from machine import Pin, UART

PWR_EN = 11
RESET = 12
PWRKEY = 13
SPARE = 10


class ModemPower:
    def __init__(self, hold_off=False):
        # 默认不主动拉高 PWR_EN，避免把已上电的模组直接断电
        if hold_off:
            self.en = Pin(PWR_EN, Pin.OUT, value=1)
        else:
            self.en = Pin(PWR_EN, Pin.IN)
        self.rst = Pin(RESET, Pin.OUT, value=0)
        self.key = Pin(PWRKEY, Pin.OUT, value=0)

    def _en_out(self, val):
        self.en = Pin(PWR_EN, Pin.OUT, value=val)

    def off(self):
        self.key.value(0)
        self.rst.value(0)
        self._en_out(1)

    def reset(self):
        # EC200U 规格书要求 RESET_N 有效脉宽 >= 300 ms，取 350 ms 保证可靠复位
        self.rst.value(1)
        time.sleep_ms(350)
        self.rst.value(0)
        time.sleep_ms(300)

    def wake(self, log=None):
        # 仅发 PWRKEY 2200 ms 开机脉冲（不动 P_EN，避免超级电容未放空时反向关机）
        self.key.value(1)
        time.sleep_ms(2200)
        self.key.value(0)
        time.sleep_ms(800)
        if log:
            log({"t": "cell", "ms": time.ticks_ms(), "msg": "wake"})

    def power_on(self, log=None):
        # 完整 P_EN 断电 500 ms 充分放电 -> 上电稳压 -> PWRKEY 2200 ms 开机
        self.off()
        time.sleep_ms(500)
        self._en_out(0)
        time.sleep_ms(600)
        self.key.value(1)
        time.sleep_ms(2200)
        self.key.value(0)
        time.sleep_ms(800)
        if log:
            log({"t": "cell", "ms": time.ticks_ms(), "msg": "power_on"})


def probe_safe(port, timeout_ms=1000):
    """安全探测 AT。返回 (ok, note)；UART(0) 被占用时 note 以 'uart_err:' 开头。"""
    uart_id, tx, rx = port
    try:
        u = UART(uart_id, baudrate=115200, bits=8, parity=None, stop=1,
                 tx=tx, rx=rx)
    except Exception as exc:
        return False, "uart_err:%r" % (exc,)
    try:
        # 清掉残留字节
        n = u.any()
        if n:
            u.read(n)
        u.write(b"AT\r\n")
        t = time.ticks_ms()
        buf = b""
        while time.ticks_diff(time.ticks_ms(), t) < timeout_ms:
            n = u.any()
            if n:
                chunk = u.read(n)
                if chunk:
                    buf += chunk
                    if b"OK" in buf or b"ERROR" in buf:
                        return True, "ok"
            time.sleep_ms(15)
        return False, "timeout"
    except Exception as exc:
        return False, "io_err:%r" % (exc,)
    finally:
        try:
            u.deinit()
        except Exception:
            pass


def probe(port, timeout_ms=2000):
    ok, _ = probe_safe(port, timeout_ms)
    return ok


def ensure_on(port, log=None):
    """确保模组响应 AT：若已在线直接跳过开机脉冲；返回 (ok, note)。"""
    ok, note = probe_safe(port, 800)
    if ok:
        if log:
            log({"t": "cell", "ms": time.ticks_ms(), "msg": "already_on"})
        return True, "already_on"
    if note.startswith("uart_err:"):
        return False, note

    mp = ModemPower(hold_off=False)
    mp.power_on(log)
    for _ in range(4):
        ok, note = probe_safe(port, 2500)
        if ok:
            return True, "booted"
        time.sleep_ms(500)
    return False, note
