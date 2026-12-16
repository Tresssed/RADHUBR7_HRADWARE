"""HLK-LD2410S 串口协议编解码（纯 Python，MicroPython/CPython 通用）。

帧格式见《HLK-LD2410S 串口通信协议 V1.00》：
  命令帧  FD FC FB FA | len(2,LE) | cmd(2,LE) | data | 04 03 02 01
  ACK     命令字 = 原命令 + 0x0100，data 前 2 字节为状态（部分版本命令不同）
  极简帧  6E | 状态 | 距离cm(2,LE) | 62
  标准帧  F4 F3 F2 F1 | 46 00 | 01 | 状态 | 距离cm(2) | 保留(2) | 16门x4B能量 | F8 F7 F6 F5

状态字语义（协议 V1.00 p.4）：0/1 = 无人，2/3 = 有人。
本模块不做任何 I/O，可直接在电脑上单测。
"""

CMD_HEADER = b"\xfd\xfc\xfb\xfa"
CMD_TAIL = b"\x04\x03\x02\x01"
STD_HEADER = b"\xf4\xf3\xf2\xf1"
STD_TAIL = b"\xf8\xf7\xf6\xf5"
STD_LEN = 70
SHORT_HEADER = b"\x6e"
SHORT_TAIL = 0x62

GATE_COUNT = 16
GATE_M = 0.7

CMD_VERSION = 0x0000
CMD_SN = 0x0011
CMD_WRITE_PARAMS = 0x0070
CMD_READ_PARAMS = 0x0071
CMD_READ_TRIG = 0x0073
CMD_READ_HOLD = 0x0077
CMD_OUTPUT_MODE = 0x007A
CFG_ENABLE = 0x00FF
CFG_END = 0x00FE

PARAM_IDS = (0x0005, 0x000A, 0x0006, 0x0002, 0x000C, 0x000B)
PARAM_NAMES = ("max_gate", "min_gate", "delay_s", "status_hz", "dist_hz", "speed")

# 0x007A 的参数值在 PDF 表格与官方文章示例中不一致，两种标准模式与极简模式均保留。
MODE_VALUE = {
    "A": b"\x00\x00\x00\x01\x00\x00",
    "B": b"\x00\x00\x01\x00\x00\x00",
    "short": b"\x00\x00\x00\x00\x00\x00",
}

try:
    import ubinascii as _binascii
except ImportError:  # CPython
    _binascii = None


def hexs(data):
    if _binascii is not None:
        return _binascii.hexlify(data).decode()
    return bytes(data).hex()


def u16(value):
    value = int(value) & 0xFFFF
    return bytes((value & 0xFF, (value >> 8) & 0xFF))


def u32(value):
    value = int(value) & 0xFFFFFFFF
    return bytes((value & 0xFF, (value >> 8) & 0xFF,
                  (value >> 16) & 0xFF, (value >> 24) & 0xFF))


def le16(data, offset=0):
    return data[offset] | (data[offset + 1] << 8)


def le32(data, offset=0):
    return (data[offset] | (data[offset + 1] << 8) |
            (data[offset + 2] << 16) | (data[offset + 3] << 24))


def cmd_frame(cmd, data=b""):
    payload = u16(cmd) + bytes(data)
    return CMD_HEADER + u16(len(payload)) + payload + CMD_TAIL


def params_payload(pairs):
    out = b""
    for pid, value in pairs:
        out += u16(pid) + u32(value)
    return out


def params_request_data():
    return b"".join(u16(i) for i in PARAM_IDS)


def thresholds_request_data():
    return b"".join(u16(i) for i in range(GATE_COUNT))


def thresholds_request(cmd):
    return cmd_frame(cmd, thresholds_request_data())


def read_params_frame():
    return cmd_frame(CMD_READ_PARAMS, params_request_data())


def switch_std_frame(variant):
    return cmd_frame(CMD_OUTPUT_MODE, MODE_VALUE[variant])


def ack_of(frame, cmd):
    """匹配命令的 ACK，返回 {'raw': bytes, 'payload': 命令字之后的数据} 或 None。"""
    if frame.get("kind") != "cmd":
        return None
    if frame.get("cmd") != (cmd | 0x0100):
        return None
    return {"raw": frame.get("raw", b""), "payload": frame.get("payload", b"")}


def decode_version(payload):
    """解码 0x0000 版本 ACK（命令字之后的数据）。

    兼容两种实测格式：
      - 6 字节：主/次/patch（3 个小端 u16）
      - 12+ 字节（如 LD2410S v1.1.1：0000 0080 0000 0100 0100 0100）：
        前 2 字节为状态 0x0000，末尾 6 字节为小端 (major, minor, patch)。
    """
    n = len(payload)
    if n < 6:
        return None
    if n >= 12 and le16(payload, 0) == 0:
        return (le16(payload, n - 6), le16(payload, n - 4), le16(payload, n - 2))
    return (le16(payload, 0), le16(payload, 2), le16(payload, 4))


def decode_sn(payload):
    """SN ACK：状态(2) + 长度(2) + 序列号。"""
    if len(payload) < 4:
        return None
    n = le16(payload, 2)
    if n > len(payload) - 4:
        return None
    raw = bytes(payload[4:4 + n])
    try:
        return raw.decode()
    except Exception:
        return hexs(raw)


def decode_params(data):
    """通用参数（状态字之后）：6 个小端 u32。"""
    if len(data) < 4 * len(PARAM_IDS):
        return None
    return tuple(le32(data, 4 * i) for i in range(len(PARAM_IDS)))


def decode_thresholds(data):
    """门限（状态字之后）：16 个小端 u32。"""
    if len(data) < 4 * GATE_COUNT:
        return None
    return tuple(le32(data, 4 * i) for i in range(GATE_COUNT))


class Parser:
    """增量字节流解析器，容忍半帧、垃圾字节与帧间拼接。"""

    def __init__(self):
        self.buf = bytearray()
        self.bad = 0

    def feed(self, data):
        if data:
            self.buf.extend(data)
        out = []
        while True:
            best = -1
            best_header = None
            for header in (CMD_HEADER, STD_HEADER, SHORT_HEADER):
                idx = self.buf.find(header)
                if idx >= 0 and (best < 0 or idx < best):
                    best = idx
                    best_header = header
            if best < 0:
                if len(self.buf) > 3:
                    self.buf = bytearray(self.buf[-3:])
                break
            if best > 0:
                self.buf = bytearray(self.buf[best:])

            if best_header == SHORT_HEADER:
                if len(self.buf) < 5:
                    break
                if self.buf[4] != SHORT_TAIL:
                    self.bad += 1
                    self.buf = bytearray(self.buf[1:])
                    continue
                out.append({
                    "kind": "short",
                    "st": self.buf[1],
                    "cm": le16(self.buf, 2),
                })
                self.buf = bytearray(self.buf[5:])
                continue

            if len(self.buf) < 6:
                break
            length = le16(self.buf, 4)

            if best_header == STD_HEADER:
                if length != STD_LEN:
                    self.bad += 1
                    self.buf = bytearray(self.buf[1:])
                    continue
                total = 6 + length + 4
                if len(self.buf) < total:
                    break
                if bytes(self.buf[6 + length:total]) != STD_TAIL:
                    self.bad += 1
                    self.buf = bytearray(self.buf[1:])
                    continue
                data = self.buf[6:6 + length]
                out.append({
                    "kind": "std",
                    "raw": bytes(self.buf[:total]),
                    "dtype": data[0],
                    "st": data[1],
                    "cm": le16(data, 2),
                    "rsv": le16(data, 4),
                    "g": [le32(data, 6 + 4 * i) for i in range(GATE_COUNT)],
                })
                self.buf = bytearray(self.buf[total:])
                continue

            if length > 256:
                self.bad += 1
                self.buf = bytearray(self.buf[1:])
                continue
            total = 6 + length + 4
            if len(self.buf) < total:
                break
            if bytes(self.buf[6 + length:total]) != CMD_TAIL:
                self.bad += 1
                self.buf = bytearray(self.buf[1:])
                continue
            payload = bytes(self.buf[6:6 + length])
            out.append({
                "kind": "cmd",
                "raw": bytes(self.buf[:total]),
                "cmd": le16(payload, 0) if len(payload) >= 2 else -1,
                "payload": payload[2:],
            })
            self.buf = bytearray(self.buf[total:])

        if len(self.buf) > 4096:
            self.bad += 1
            self.buf = bytearray(self.buf[-256:])
        return out
