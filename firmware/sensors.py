"""R7 板载 I2C 与硬件存在引脚遥测（非阻塞，带热恢复）。

硬件清单（I2C0: SDA=GPIO8, SCL=GPIO9, 100 kHz）：
  - INA219AIDR  0x40：测 V60（R13 = 0.02 Ω），配置 0x219F（32 V, PGA /1 ±40 mV, 12-bit 连续）
  - AHT20-F     0x38：温湿度（经 TCA9517A，依赖 UniKnect HOST_3V3）
  - LIS2DH12TR  0x19：三轴加速度 / 倾角（经 TCA9517A，依赖 UniKnect HOST_3V3）
GPIO：
  - PRES24      GPIO4（LD2410S OT2）
  - PRES60      GPIO5（LD6002B TX2）
"""

import gc
import math
import time
from machine import I2C, Pin


class BoardSensors:
    def __init__(self, cfg):
        self.cfg = cfg
        # 显式传参，避免受 SEEED_XIAO_ESP32S3 默认 I2C0 引脚 (6/5) 影响
        self.i2c = I2C(cfg.I2C_ID, scl=Pin(cfg.I2C_SCL), sda=Pin(cfg.I2C_SDA),
                       freq=cfg.I2C_FREQ)
        self.p24 = Pin(cfg.PIN_PRES24, Pin.IN)
        self.p60 = Pin(cfg.PIN_PRES60, Pin.IN)

        self.ina_addr = cfg.INA219_ADDR
        self.aht_addr = cfg.AHT20_ADDR
        self.lis_addr = cfg.LIS2DH12_ADDR
        self.ina_cfg = cfg.INA219_CFG
        self.vlow_mv = cfg.V60_LOW_MV
        # 10 uV / R_shunt -> mA/LSB（R13 = 0.02 Ω 时为 0.5 mA/LSB）
        self.ma_per_lsb = 0.01 / float(cfg.INA219_SHUNT_OHM)

        self.pwr_enabled = bool(cfg.PWR_ENABLED)
        self.pwr_sample_ms = int(cfg.PWR_SAMPLE_MS)
        self.pwr_interval_ms = int(cfg.PWR_INTERVAL_MS)
        self.env_interval_ms = int(cfg.ENV_INTERVAL_MS)

        self.ina_ok = False
        self.aht_ok = False
        self.lis_ok = False
        self.devs = []

        self._buf2 = bytearray(2)
        self._buf6 = bytearray(6)
        self._buf7 = bytearray(7)

        self._aht_pending = False
        self._aht_trig_ms = 0
        self.temp = None
        self.rh = None
        self.last_tilt = None
        self.last_pwr = None

        now = time.ticks_ms()
        self._last_sample = now
        self._last_tilt_sample = now
        self._last_pwr_emit = now
        self._last_env_emit = time.ticks_add(now, -self.env_interval_ms + 400)
        self._last_reprobe = now
        self._reset_acc()

        self.scan_and_init()

    def _reset_acc(self):
        self._vmin = 99999
        self._vmax = 0
        self._vsum = 0
        self._vlow = 0
        self._imin = 99999.0
        self._imax = -99999.0
        self._isum = 0.0
        self._n = 0

    def _init_ina(self):
        try:
            hi = (self.ina_cfg >> 8) & 0xFF
            lo = self.ina_cfg & 0xFF
            self.i2c.writeto_mem(self.ina_addr, 0x00, bytes((hi, lo)))
            self.ina_ok = True
        except Exception:
            self.ina_ok = False

    def _init_aht(self):
        try:
            st = self.i2c.readfrom(self.aht_addr, 1)[0]
            if (st & 0x08) == 0:
                self.i2c.writeto(self.aht_addr, b"\xbe\x08\x00")
                time.sleep_ms(12)
            self.aht_ok = True
            self._aht_pending = False
        except Exception:
            self.aht_ok = False
            self._aht_pending = False

    def _init_lis(self):
        try:
            who = self.i2c.readfrom_mem(self.lis_addr, 0x0F, 1)[0]
            if who != 0x33:
                self.lis_ok = False
                return
            # CTRL_REG1: 50 Hz, 正常/高分辨, XYZ 使能
            self.i2c.writeto_mem(self.lis_addr, 0x20, b"\x47")
            # CTRL_REG4: BDU=1, FS=±2g, HR=1 (12-bit, 1 mg/LSB)
            self.i2c.writeto_mem(self.lis_addr, 0x23, b"\x88")
            self.lis_ok = True
        except Exception:
            self.lis_ok = False

    def scan_and_init(self):
        try:
            found = self.i2c.scan()
        except Exception:
            found = []
        self.devs = ["0x%02x" % a for a in found]
        if self.ina_addr in found:
            if not self.ina_ok:
                self._init_ina()
        else:
            self.ina_ok = False
        if self.aht_addr in found:
            if not self.aht_ok:
                self._init_aht()
        else:
            self.aht_ok = False
            self._aht_pending = False
        if self.lis_addr in found:
            if not self.lis_ok:
                self._init_lis()
        else:
            self.lis_ok = False
        return self.devs

    def pres24(self):
        try:
            return 1 if self.p24.value() else 0
        except Exception:
            return 0

    def pres60(self):
        try:
            return 1 if self.p60.value() else 0
        except Exception:
            return 0

    def sample_pwr(self):
        if not self.ina_ok:
            return
        try:
            self.i2c.readfrom_mem_into(self.ina_addr, 0x02, self._buf2)
            rv = (self._buf2[0] << 8) | self._buf2[1]
            v_mv = (rv >> 3) * 4
            self.i2c.readfrom_mem_into(self.ina_addr, 0x01, self._buf2)
            rs = (self._buf2[0] << 8) | self._buf2[1]
            if rs & 0x8000:
                rs -= 65536
            i_ma = rs * self.ma_per_lsb
        except Exception:
            self.ina_ok = False
            return
        if v_mv < self._vmin:
            self._vmin = v_mv
        if v_mv > self._vmax:
            self._vmax = v_mv
        self._vsum += v_mv
        if v_mv < self.vlow_mv:
            self._vlow += 1
        if i_ma < self._imin:
            self._imin = i_ma
        if i_ma > self._imax:
            self._imax = i_ma
        self._isum += i_ma
        self._n += 1

    def _poll_aht(self, now):
        if not self.aht_ok or not self._aht_pending:
            return
        if time.ticks_diff(now, self._aht_trig_ms) < 85:
            return
        try:
            self.i2c.readfrom_into(self.aht_addr, self._buf7)
            d = self._buf7
            if d[0] & 0x80:
                if time.ticks_diff(now, self._aht_trig_ms) > 250:
                    self._aht_pending = False
                return
            raw_rh = ((d[1] << 16) | (d[2] << 8) | d[3]) >> 4
            raw_t = ((d[3] & 0x0F) << 16) | (d[4] << 8) | d[5]
            self.rh = round(raw_rh * 100.0 / 1048576.0, 1)
            self.temp = round(raw_t * 200.0 / 1048576.0 - 50.0, 2)
            self._aht_pending = False
        except Exception:
            self.aht_ok = False
            self._aht_pending = False
            self.temp = None
            self.rh = None

    def _trigger_aht(self, now):
        if not self.aht_ok or self._aht_pending:
            return
        try:
            self.i2c.writeto(self.aht_addr, b"\xac\x33\x00")
            self._aht_pending = True
            self._aht_trig_ms = now
        except Exception:
            self.aht_ok = False
            self._aht_pending = False

    def _read_lis(self):
        if not self.lis_ok:
            return None
        try:
            self.i2c.readfrom_mem_into(self.lis_addr, 0x28 | 0x80, self._buf6)
            d = self._buf6
            vals = []
            for k in (0, 2, 4):
                v = d[k] | (d[k + 1] << 8)
                if v & 0x8000:
                    v -= 65536
                # HR 12-bit 左对齐，1 mg/LSB
                vals.append(round((v >> 4) * 0.001, 3))
            ax, ay, az = vals
            norm = math.sqrt(ax * ax + ay * ay + az * az)
            if norm > 0.05:
                cos_t = abs(az) / norm
                if cos_t > 1.0:
                    cos_t = 1.0
                tilt = round(math.degrees(math.acos(cos_t)), 1)
            else:
                tilt = None
            return ax, ay, az, tilt
        except Exception:
            self.lis_ok = False
            return None

    def tick(self, emit):
        now = time.ticks_ms()

        if self.pwr_enabled and time.ticks_diff(now, self._last_sample) >= self.pwr_sample_ms:
            self._last_sample = now
            self.sample_pwr()

        if self._aht_pending:
            self._poll_aht(now)

        # 高频刷新倾角（每 500 ms 读一次 LIS2DH12，耗时 <1 ms），用于姿态突变即时上云
        if self.lis_ok and time.ticks_diff(now, self._last_tilt_sample) >= 500:
            self._last_tilt_sample = now
            acc_fast = self._read_lis()
            if acc_fast is not None:
                self.last_tilt = acc_fast[3]

        if self.pwr_enabled and time.ticks_diff(now, self._last_pwr_emit) >= self.pwr_interval_ms:
            self._last_pwr_emit = now
            obj = {
                "t": "pwr",
                "ms": now,
                "n": self._n,
                "p24": self.pres24(),
                "p60": self.pres60(),
            }
            if self._n > 0:
                v_avg = self._vsum // self._n
                i_avg = round(self._isum / self._n, 1)
                obj["v"] = [self._vmin, v_avg, self._vmax, self._vlow]
                obj["i"] = [round(self._imin, 1), i_avg, round(self._imax, 1)]
                self.last_pwr = {
                    "v60_mv": v_avg,
                    "v60_min_mv": self._vmin,
                    "v60_max_mv": self._vmax,
                    "v60_low": self._vlow,
                    "current_ma": i_avg,
                    "current_max_ma": round(self._imax, 1),
                    "power_mw": round(v_avg * i_avg / 1000.0, 1),
                }
            else:
                obj["v"] = None
                obj["i"] = None
                self.last_pwr = None
            self._reset_acc()
            emit(obj)

        if time.ticks_diff(now, self._last_env_emit) >= self.env_interval_ms:
            self._last_env_emit = now
            if (not (self.ina_ok and self.aht_ok and self.lis_ok) and
                    time.ticks_diff(now, self._last_reprobe) >= 3000):
                self._last_reprobe = now
                self.scan_and_init()
            acc = self._read_lis()
            self.last_tilt = acc[3] if acc else None
            obj = {
                "t": "env",
                "ms": now,
                "temp": self.temp if self.aht_ok else None,
                "rh": self.rh if self.aht_ok else None,
                "ax": acc[0] if acc else None,
                "ay": acc[1] if acc else None,
                "az": acc[2] if acc else None,
                "tilt": acc[3] if acc else None,
                "devs": self.devs,
                "mem": gc.mem_free(),
                "p24": self.pres24(),
                "p60": self.pres60(),
            }
            emit(obj)
            # 触发下一次 AHT20 采样（约 85 ms 后由 _poll_aht 非阻塞读回）
            self._trigger_aht(now)
