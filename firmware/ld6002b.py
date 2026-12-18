"""HLK-LD6002B TinyFrame 协议编解码（纯 Python，MicroPython/CPython 通用）。

帧格式见《HLK-LD6002B 模组通信协议 V1.2》：
  SOF 0x01 | ID(2,BE) | LEN(2,BE) | TYPE(2,BE) | HEAD_CKSUM | DATA(LEN,LE) | DATA_CKSUM
  HEAD_CKSUM = ~(SOF..TYPE 逐字节异或) & 0xFF
  DATA_CKSUM = ~(DATA 逐字节异或) & 0xFF
DATA 中多字节数值一律小端；ID/LEN/TYPE 为大端。

本模块不做 I/O，可在电脑上单测。
"""

import struct

SOF = 0x01

MSG_CFG = 0x0201          # 控制指令
MSG_CFG_AREA = 0x0202     # 设置干扰区/检测区
MSG_CFG_DELAY = 0x0203    # 保持延时
MSG_CFG_Z = 0x0204        # Z 轴范围
MSG_CFG_SLEEP = 0x0205    # 无人低功耗睡眠时间

IND_TARGET = 0x0A04       # 目标：x,y,z,dop_idx,cluster_id
IND_CLOUD = 0x0A08        # 点云：cluster_id,x,y,z,speed
IND_AREA = 0x0A0A         # 4 个检测区是否有人
IND_NOISE_AREA = 0x0A0B   # 4 个干扰区坐标
IND_DET_AREA = 0x0A0C     # 4 个检测区坐标
IND_DELAY = 0x0A0D
IND_SENS = 0x0A0E
IND_SPEED = 0x0A0F
IND_Z = 0x0A10
IND_MOUNT = 0x0A11
IND_LOWPOWER = 0x0A12
IND_SLEEP = 0x0A13
IND_WORKMODE = 0x0A14

CMD_AUTO_NOISE = 0x01
CMD_GET_AREA = 0x02
CMD_CLEAR_NOISE = 0x03
CMD_RESET_DET = 0x04
CMD_GET_DELAY = 0x05
CMD_CLOUD_ON = 0x06
CMD_CLOUD_OFF = 0x07
CMD_TARGET_ON = 0x08
CMD_TARGET_OFF = 0x09
CMD_SENS_LOW = 0x0A
CMD_SENS_MID = 0x0B
CMD_SENS_HIGH = 0x0C
CMD_GET_SENS = 0x0D
CMD_SPEED_SLOW = 0x0E
CMD_SPEED_MID = 0x0F
CMD_SPEED_FAST = 0x10
CMD_GET_SPEED = 0x11
CMD_GET_Z = 0x12
CMD_MOUNT_TOP = 0x13
CMD_MOUNT_SIDE = 0x14
CMD_GET_MOUNT = 0x15
CMD_LOWPOWER_ON = 0x16
CMD_LOWPOWER_OFF = 0x17
CMD_GET_LOWPOWER = 0x18
CMD_GET_SLEEP = 0x19
CMD_RESET_ABSENT = 0x1A

TYPE_NAMES = {
    MSG_CFG: "cfg", MSG_CFG_AREA: "area", MSG_CFG_DELAY: "delay",
    MSG_CFG_Z: "z", MSG_CFG_SLEEP: "sleep",
    IND_TARGET: "target", IND_CLOUD: "cloud", IND_AREA: "presence",
    IND_NOISE_AREA: "noise_area", IND_DET_AREA: "det_area",
    IND_DELAY: "hold", IND_SENS: "sens", IND_SPEED: "speed",
    IND_Z: "zrange", IND_MOUNT: "mount", IND_LOWPOWER: "lowpower",
    IND_SLEEP: "sleep_ms", IND_WORKMODE: "workmode",
}


def hexs(data):
    return bytes(data).hex()


try:
    import micropython

    @micropython.viper
    def _cks(data) -> int:
        buf = ptr8(data)
        n = int(len(data))
        x = 0
        for i in range(n):
            x ^= buf[i]
        return (~x) & 0xFF
except Exception:
    def _xor(data):
        x = 0
        for b in data:
            x ^= b
        return x

    def _cks(data):
        return (~_xor(data)) & 0xFF


def u16be(value):
    value = int(value) & 0xFFFF
    return bytes(((value >> 8) & 0xFF, value & 0xFF))


def frame(msg_type, data=b"", tf_id=0):
    data = bytes(data)
    head = (bytes((SOF,)) + u16be(tf_id) + u16be(len(data)) +
            u16be(msg_type))
    return head + bytes((_cks(head),)) + data + bytes((_cks(data),))


def le32(value):
    return struct.pack("<i", int(value))


def leu32(value):
    return struct.pack("<I", int(value))


def lef(value):
    return struct.pack("<f", float(value))


def i32(data, off=0):
    return struct.unpack_from("<i", data, off)[0]


def u32(data, off=0):
    return struct.unpack_from("<I", data, off)[0]


def f32(data, off=0):
    return struct.unpack_from("<f", data, off)[0]


# ---------- 下行命令 ----------

def cmd(command, tf_id=0):
    """0x0201 单命令帧，command 为 int32 小端。"""
    return frame(MSG_CFG, le32(command), tf_id)


def cmd_area(area_id, xmin, xmax, ymin, ymax, zmin, zmax, tf_id=0):
    """0x0202：area_id 0..3 干扰区，4..7 检测区；单位米。"""
    data = (le32(area_id) + lef(xmin) + lef(xmax) + lef(ymin) +
            lef(ymax) + lef(zmin) + lef(zmax))
    return frame(MSG_CFG_AREA, data, tf_id)


def cmd_delay(seconds, tf_id=0):
    return frame(MSG_CFG_DELAY, leu32(seconds), tf_id)


def cmd_z(zmin, zmax, tf_id=0):
    return frame(MSG_CFG_Z, lef(zmin) + lef(zmax), tf_id)


def cmd_sleep_ms(ms, tf_id=0):
    return frame(MSG_CFG_SLEEP, leu32(ms), tf_id)


# ---------- 上报解码 ----------

def decode_targets(data):
    """0x0A04：[[x,y,z,dop,cluster], ...]。"""
    if len(data) < 4:
        return None
    n = i32(data, 0)
    if n < 0 or 4 + 20 * n > len(data):
        return None
    out = []
    for k in range(n):
        off = 4 + 20 * k
        out.append([round(f32(data, off), 3),
                    round(f32(data, off + 4), 3),
                    round(f32(data, off + 8), 3),
                    i32(data, off + 12), i32(data, off + 16)])
    return out


def decode_cloud(data):
    """0x0A08：[[x,y,z,speed,cluster], ...]。

    实测帧内每点 20 字节按 x,y,z,cluster(int32),speed 排列；
    与协议文档写的 cluster 在前不同。
    """
    if len(data) < 4:
        return None
    n = i32(data, 0)
    if n < 0 or 4 + 20 * n > len(data):
        return None
    out = []
    for k in range(n):
        off = 4 + 20 * k
        out.append([round(f32(data, off), 3),
                    round(f32(data, off + 4), 3),
                    round(f32(data, off + 8), 3),
                    round(f32(data, off + 16), 3), i32(data, off + 12)])
    return out


def decode_presence(data):
    """0x0A0A：4 个检测区的 0/1；短帧按实际个数返回。"""
    n = len(data) // 4
    if n <= 0:
        return None
    return [u32(data, 4 * k) for k in range(min(n, 4))]


def decode_areas(data, count=4):
    """0x0A0B/0x0A0C：count 组 [xmin,xmax,ymin,ymax,zmin,zmax]。"""
    if len(data) < 24 * count:
        return None
    out = []
    for k in range(count):
        off = 24 * k
        out.append([round(f32(data, off + 4 * j), 3) for j in range(6)])
    return out


def decode_u32(data):
    return u32(data, 0) if len(data) >= 4 else None


def decode_u8(data):
    return data[0] if len(data) >= 1 else None


def decode_z(data):
    if len(data) < 8:
        return None
    return [round(f32(data, 0), 3), round(f32(data, 4), 3)]


class Parser:
    """增量解析，容忍半帧、垃圾字节与帧间拼接。"""

    MAX_LEN = 4096
    MAX_BUF = 16384

    def __init__(self):
        self.buf = bytearray()
        self.bad = 0

    def feed(self, data):
        if data:
            self.buf.extend(data)
        out = []
        buf = self.buf
        n = len(buf)
        pos = 0
        while pos < n:
            idx = buf.find(b"\x01", pos)
            if idx < 0:
                if n - pos > 7:
                    pos = n - 7
                break
            pos = idx
            if n - pos < 8:
                break
            head = bytes(buf[pos:pos + 7])
            if _cks(head) != buf[pos + 7]:
                self.bad += 1
                pos += 1
                continue
            length = (head[3] << 8) | head[4]
            if length > self.MAX_LEN:
                self.bad += 1
                pos += 1
                continue
            total = 8 + length + 1
            if n - pos < total:
                break
            payload = bytes(buf[pos + 8:pos + 8 + length])
            if _cks(payload) != buf[pos + 8 + length]:
                self.bad += 1
                pos += 1
                continue
            out.append({
                "id": (head[1] << 8) | head[2],
                "type": (head[5] << 8) | head[6],
                "data": payload,
                "raw": bytes(buf[pos:pos + total]),
            })
            pos += total
        if pos > 0:
            self.buf = bytearray(buf[pos:])
        if len(self.buf) > self.MAX_BUF:
            self.bad += 1
            self.buf = bytearray(self.buf[-2048:])
        return out
