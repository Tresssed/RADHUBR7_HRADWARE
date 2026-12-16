"""可选跨平台摄像头抓拍线程（macOS avfoundation / Linux v4l2 / HTTP JPEG）。

缺少 ffmpeg 或无摄像头时静默回报不可用，绝不阻塞主界面。
"""

import csv
import glob
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request


def list_cameras():
    """返回 [(source, label)]。"""
    out = []
    if sys.platform.startswith("linux"):
        for dev in sorted(glob.glob("/dev/video*")):
            out.append((dev, dev))
    elif sys.platform == "darwin" and shutil.which("ffmpeg"):
        out.append(("0", "默认摄像头 (avfoundation:0)"))
    return out


class CameraSnapper(threading.Thread):
    def __init__(self, source, interval, get_dir, out_queue, stop_event, size=None):
        super().__init__(daemon=True)
        self.source = str(source)
        self.interval = max(0.5, float(interval))
        self.get_dir = get_dir
        self.q = out_queue
        self.stop_event = stop_event
        self.size = size
        self.mode = None
        self.ext = ".jpg"

    def _emit(self, ok, **kw):
        try:
            self.q.put_nowait(dict(t="cam", ok=ok, **kw))
        except queue.Full:
            pass

    def _probe(self):
        if self.source.startswith(("http://", "https://")):
            try:
                with urllib.request.urlopen(self.source, timeout=4) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if ctype.startswith("image/"):
                        self.mode = "snapshot"
                        self.ext = ".png" if "png" in ctype else ".jpg"
                        return True
            except Exception:
                pass
        if not shutil.which("ffmpeg"):
            self._emit(False, msg="未找到 ffmpeg，无法开启摄像头抓拍")
            return False
        self.mode = "ffmpeg"
        return True

    def _grab_one(self, dst):
        if self.mode == "snapshot":
            with urllib.request.urlopen(self.source, timeout=5) as resp:
                with open(dst, "wb") as fh:
                    fh.write(resp.read())
            return True

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        if sys.platform == "darwin" and not self.source.startswith(("http://", "https://", "rtsp://")):
            cmd += ["-f", "avfoundation", "-framerate", "30", "-i", self.source + ":none"]
        elif sys.platform.startswith("linux") and self.source.startswith("/dev/video"):
            cmd += ["-f", "v4l2", "-i", self.source]
        else:
            cmd += ["-i", self.source]
        if self.size:
            cmd += ["-s", self.size]
        cmd += ["-frames:v", "1", "-q:v", "4", dst]
        res = subprocess.run(cmd, timeout=10, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE)
        return res.returncode == 0 and os.path.isfile(dst)

    def run(self):
        if not self._probe():
            return
        fail_streak = 0
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            sdir = self.get_dir()
            if sdir:
                fdir = os.path.join(sdir, "frames")
                os.makedirs(fdir, exist_ok=True)
                ts = int(time.time() * 1000)
                rel = os.path.join("frames", "%d%s" % (ts, self.ext))
                dst = os.path.join(sdir, rel)
                try:
                    ok = self._grab_one(dst)
                except Exception as exc:
                    ok = False
                    err = str(exc)
                else:
                    err = "抓拍失败"
                if ok:
                    fail_streak = 0
                    idx_path = os.path.join(sdir, "frames.csv")
                    need_head = not os.path.exists(idx_path)
                    try:
                        with open(idx_path, "a", newline="", encoding="utf-8") as fh:
                            w = csv.writer(fh)
                            if need_head:
                                w.writerow(["epoch_ms", "iso", "file"])
                            iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts / 1000.0))
                            w.writerow([ts, iso, rel])
                    except Exception:
                        pass
                    self._emit(True, ts=ts, path=dst)
                else:
                    fail_streak += 1
                    if fail_streak in (1, 5):
                        self._emit(False, msg=err)
                    if fail_streak >= 10:
                        self._emit(False, msg="连续失败 10 次，已停止抓拍")
                        break
            wait = max(0.1, self.interval - (time.monotonic() - t0))
            self.stop_event.wait(wait)
