"""Presence hysteresis over the NN probability stream."""


class Tracker:
    def __init__(self, on_p=0.65, off_p=0.35, on_frames=3, off_ms=30000,
                 low_ratio=0.8):
        self.on_p = on_p
        self.off_p = off_p
        self.on_frames = on_frames
        self.off_ms = off_ms
        self.low_ratio = low_ratio
        self.state = None
        self.on_count = 0
        # 用滑窗比例而不是"连续低"：模型偶发 0.2~0.6 s 的尖峰会把连续计时清零，
        # 空房间因此永远发不出 absent。
        self.hist = []

    def update(self, p, cm, now_ms):
        self.hist.append((now_ms, 1 if p < self.off_p else 0))
        # 留 0.5 s 余量，保证窗口跨度能真正跨过 off_ms
        while (self.hist and
               (now_ms - self.hist[0][0]) & 0x3FFFFFFF > self.off_ms + 500):
            self.hist.pop(0)

        if p >= self.on_p:
            self.on_count += 1
        else:
            self.on_count = 0

        if self.state != "present" and self.on_count >= self.on_frames:
            self.state = "present"
            self.hist = []  # 离场窗口从到达时刻重新计时，避免拿旧低帧立刻反判
            return {"ev": "present", "p": round(p, 3), "cm": cm}

        if self.state != "absent":
            span = (now_ms - self.hist[0][0]) & 0x3FFFFFFF
            if span >= self.off_ms:
                low = 0
                for _, flag in self.hist:
                    low += flag
                if low >= self.low_ratio * len(self.hist):
                    self.state = "absent"
                    return {"ev": "absent", "p": round(p, 3), "cm": cm}
        return None
