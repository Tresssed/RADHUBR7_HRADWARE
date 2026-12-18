"""Presence hysteresis over the NN probability stream.

Anti-glitch dual-path design:
- Entry (absent/None -> present): 5-frame causal median filter + sustained
  duration gate (`on_ms`, default 1500 ms) & `on_frames` consecutive check.
  Blocks transient 0.3~1.5 s passerby / laptop-reflection spikes while keeping
  real sit-down latency < 2 s (~1.8 s on a clean step at ~6.8 Hz) and
  tolerating 1~2 frame dropouts during entry.
- Exit (present/None -> absent): 30 s sliding-window low-probability ratio
  (`low_ratio`, default 0.8) on raw `p < off_p` with O(1) running count,
  preserving micro-motion pulses during quiet sitting / laptop occlusion.
"""


def _median(vals):
    s = sorted(vals)
    n = len(s)
    m = n // 2
    if n & 1:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


class Tracker:
    def __init__(self, on_p=0.65, off_p=0.35, on_frames=3, off_ms=30000,
                 low_ratio=0.8, med_n=5, on_ms=1500):
        self.on_p = on_p
        self.off_p = off_p
        self.on_frames = on_frames
        self.off_ms = off_ms
        self.low_ratio = low_ratio
        self.med_n = med_n if med_n >= 1 else 1
        self.on_ms = on_ms if on_ms >= 0 else 0
        self.state = None
        self.on_count = 0
        self.on_start_ms = None
        self.raw_win = []
        # 用滑窗比例而不是"连续低"：模型偶发 0.2~0.6 s 的尖峰会把连续计时清零，
        # 空房间因此永远发不出 absent。O(1) 增量维护低帧计数。
        self.hist = []
        self._low_cnt = 0

    def update(self, p, cm, now_ms):
        # 1) 入座路径：短窗因果中值滤波，抑制 1~2 帧偶发尖刺并容忍入座期短跌落
        if self.med_n > 1:
            self.raw_win.append(p)
            if len(self.raw_win) > self.med_n:
                self.raw_win.pop(0)
            pf = _median(self.raw_win)
        else:
            pf = p

        # 2) 离座滑窗：保留原始 p 判定低概率，避免中值抹掉静坐期微动高概率脉冲
        flag = 1 if p < self.off_p else 0
        self.hist.append((now_ms, flag))
        self._low_cnt += flag
        # 留 0.5 s 余量，保证窗口跨度能真正跨过 off_ms
        while (self.hist and
               (now_ms - self.hist[0][0]) & 0x3FFFFFFF > self.off_ms + 500):
            _, old_flag = self.hist.pop(0)
            self._low_cnt -= old_flag

        # 3) 入座门控：要求中值概率连续满足 on_frames 且持续至少 on_ms
        if pf >= self.on_p:
            if self.on_count == 0:
                self.on_start_ms = now_ms
            self.on_count += 1
        else:
            self.on_count = 0
            self.on_start_ms = None

        if self.state != "present" and self.on_count >= self.on_frames:
            span_on = ((now_ms - self.on_start_ms) & 0x3FFFFFFF
                       if self.on_start_ms is not None else 0)
            if self.on_ms <= 0 or span_on >= self.on_ms:
                self.state = "present"
                # 仅在真正切入 present 时重置离场窗口，已处 present 不清空 hist
                self.hist = []
                self._low_cnt = 0
                return {"ev": "present", "p": round(pf, 3), "cm": cm}

        # 4) 离座判定：30 s 滑窗内低概率占比 >= low_ratio
        if self.state != "absent" and self.hist:
            span = (now_ms - self.hist[0][0]) & 0x3FFFFFFF
            if span >= self.off_ms:
                if self._low_cnt >= self.low_ratio * len(self.hist):
                    self.state = "absent"
                    self.on_count = 0
                    self.on_start_ms = None
                    return {"ev": "absent", "p": round(pf, 3), "cm": cm}
        return None
