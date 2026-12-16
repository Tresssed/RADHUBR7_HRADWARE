#!/usr/bin/env python3
"""将 firmware/*.py 上传至 ESP32-S3 并逐文件校验 SHA-256。

使用逐文件重入 raw REPL + base64 分块写入 + SHA-256 校验，避免 MicroPython
USB-CDC 在大文件/连续传输时丢失字节。

用法：
    pc/.venv/bin/python firmware/deploy.py --reset
    pc/.venv/bin/python firmware/deploy.py --port /dev/cu.usbmodem1101 --reset
    pc/.venv/bin/python firmware/deploy.py --secrets /tmp/secrets.py --reset
"""

import argparse
import base64
import hashlib
import os
import sys
import time
from pathlib import Path

import serial
from serial.tools import list_ports

FW_DIR = Path(__file__).resolve().parent
EXCLUDE = {"deploy.py"}
CHUNK_BYTES = 192  # 256 base64 chars，稳妥适配 USB-CDC 缓冲


def pick_port():
    ports = list(list_ports.comports())
    for p in ports:
        if "usbmodem" in p.device or "ttyACM" in p.device or p.vid == 0x303A:
            return p.device
    for p in ports:
        if "usbserial" in p.device or "ttyUSB" in p.device:
            return p.device
    return None


def is_native_usb(port):
    return "usbmodem" in port or "ttyACM" in port


class RawRepl:
    def __init__(self, port, baud=115200):
        self.port = port
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.05
        if is_native_usb(port):
            self.ser.dtr = True
            self.ser.rts = False
        else:
            self.ser.dtr = False
            self.ser.rts = False
        self.ser.open()

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    def _read_until(self, marker, timeout=5.0):
        buf = bytearray()
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            chunk = self.ser.read(4096)
            if chunk:
                buf.extend(chunk)
                if marker in buf:
                    return bytes(buf), True
        return bytes(buf), False

    def interrupt(self, timeout=4.0):
        t0 = time.monotonic()
        buf = bytearray()
        while time.monotonic() - t0 < timeout:
            self.ser.write(b"\r\x03\x03")
            time.sleep(0.08)
            chunk = self.ser.read(4096)
            if chunk:
                buf.extend(chunk)
                if b">>>" in buf:
                    return True
        self.ser.write(b"\x02\r\n")
        data, ok = self._read_until(b">>>", 1.5)
        return ok or b">>>" in data

    def enter_raw(self):
        self.ser.reset_input_buffer()
        self.ser.write(b"\x02")
        time.sleep(0.05)
        self.ser.read(4096)
        self.ser.write(b"\x01")
        data, ok = self._read_until(b"exit\r\n>", 3.0)
        if not ok:
            raise RuntimeError("无法进入 raw REPL（收到 %r）" % (data[-120:],))

    def exit_raw(self):
        self.ser.write(b"\x02")
        time.sleep(0.05)

    def exec(self, code, timeout=8.0):
        payload = code.encode("utf-8") if isinstance(code, str) else code
        for i in range(0, len(payload), 128):
            self.ser.write(payload[i:i + 128])
            time.sleep(0.008)
        self.ser.write(b"\x04")
        data, ok = self._read_until(b"\x04>", timeout)
        if not ok:
            raise RuntimeError("执行超时（收到 %r）" % (data[-160:],))
        idx = data.find(b"OK")
        if idx < 0:
            raise RuntimeError("缺少 OK 响应：%r" % (data[-160:],))
        body = data[idx + 2:]
        parts = body.split(b"\x04")
        out = parts[0]
        err = parts[1] if len(parts) > 1 else b""
        if err.strip():
            raise RuntimeError("板端报错：%s" % err.decode("utf-8", "replace").strip())
        return out.decode("utf-8", "replace")

    def upload(self, local_path, remote_name):
        raw = Path(local_path).read_bytes()
        expected = hashlib.sha256(raw).hexdigest()
        self.enter_raw()
        try:
            self.exec(
                "import ubinascii, uhashlib\n"
                "_f = open(%r, 'wb')\n"
                "_h = uhashlib.sha256()\n" % remote_name
            )
            for i in range(0, len(raw), CHUNK_BYTES):
                b64 = base64.b64encode(raw[i:i + CHUNK_BYTES]).decode("ascii")
                self.exec(
                    "_b = ubinascii.a2b_base64(%r)\n"
                    "_f.write(_b)\n"
                    "_h.update(_b)\n" % b64
                )
            got = self.exec(
                "_f.close()\n"
                "del _f\n"
                "print(ubinascii.hexlify(_h.digest()).decode())\n"
            ).strip().splitlines()[-1].strip()
        finally:
            self.exit_raw()
        if got != expected:
            raise RuntimeError("%s SHA-256 不一致：本地 %s != 板端 %s" %
                               (remote_name, expected, got))
        return len(raw), got

    def soft_reset(self):
        self.exit_raw()
        time.sleep(0.05)
        self.ser.write(b"\x04")


def main():
    ap = argparse.ArgumentParser(description="部署 R7 固件并校验 SHA-256")
    ap.add_argument("--port", default=None, help="串口设备（默认自动探测）")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--secrets", default=None, help="可选：作为 secrets.py 上传的文件路径")
    ap.add_argument("--only", nargs="*", default=None, help="仅上传指定文件名（如 main.py）")
    ap.add_argument("--reset", action="store_true", help="上传完成后软复位运行")
    args = ap.parse_args()

    port = args.port or pick_port()
    if not port:
        sys.exit("未找到可用串口，请用 --port 指定")

    files = sorted(p for p in FW_DIR.glob("*.py") if p.name not in EXCLUDE)
    if args.only:
        want = set(args.only)
        files = [p for p in files if p.name in want]
        if not files:
            sys.exit("未匹配到任何文件：%s" % ", ".join(args.only))

    # boot.py 先传，main.py 最后传，降低中途断电风险
    files.sort(key=lambda p: (0 if p.name == "boot.py" else (2 if p.name == "main.py" else 1), p.name))

    print("连接 %s ..." % port)
    repl = RawRepl(port, args.baud)
    try:
        if not repl.interrupt():
            sys.exit("无法中断 ESP32 进入 REPL（请确认未处于下载模式且串口未被占用）")
        total = 0
        for p in files:
            size, digest = repl.upload(p, p.name)
            total += size
            print("  [OK] %-18s %6d B  sha256=%s" % (p.name, size, digest[:12]))
        if args.secrets:
            sp = Path(args.secrets)
            if not sp.is_file():
                sys.exit("secrets 文件不存在：%s" % sp)
            size, digest = repl.upload(sp, "secrets.py")
            total += size
            print("  [OK] %-18s %6d B  sha256=%s (from --secrets)" %
                  ("secrets.py", size, digest[:12]))
        print("完成：%d 个文件，共 %d 字节。" %
              (len(files) + (1 if args.secrets else 0), total))
        if args.reset:
            print("发送软复位 (Ctrl-D) ...")
            repl.soft_reset()
    finally:
        repl.close()


if __name__ == "__main__":
    main()
