"""会话存储、双格式录制（raw.jsonl + raw.csv）、打点/备注、回放与 train.csv 导出。

兼容：
  - 新双雷达会话：`raw.jsonl`（全量事件）+ `raw.csv`（24G `d` 帧，直接喂 `pc/train.py`）
  - 旧 24G 单雷达会话：仅 `raw.csv`（如 `reference/ESP32雷达/pc/sessions/`）
  - `marks.csv`（enter/leave）、`notes.csv`（备注）、`baseline.json`（空房底噪）
"""

import csv
import json
import math
import os
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

GATES = 16
GATE_M = 0.7
WINDOW = 10
GUARD_MS = 5000

RAW_HEADER = (["epoch_ms", "state", "dist_cm"] +
              ["g%d" % i for i in range(GATES)] + ["p"] +
              ["f%d" % i for i in range(2 * GATES)])


def nice_ceiling(value):
    value = max(float(value), 100.0)
    exp = math.floor(math.log10(value))
    base = 10.0 ** exp
    for mult in (1, 2, 5, 10):
        if value <= mult * base:
            return mult * base
    return 10.0 * base


def _iso_ms(ts):
    ts = int(ts)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts / 1000.0)) + ".%03d" % (ts % 1000)


class MarkStore:
    """打点事件唯一真源；每次变更整表原子重写。"""

    def __init__(self, path):
        self.path = path
        self.marks = []      # [(epoch_ms, kind)]，按时间排序
        self.added = []      # 追加顺序，供撤销
        self._load()
        if not os.path.exists(path):
            self._write()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, newline="", encoding="utf-8") as fh:
                for row in list(csv.reader(fh))[1:]:
                    if len(row) >= 3 and row[2] in ("enter", "leave"):
                        self.marks.append((int(row[0]), row[2]))
            self.marks.sort()
        except Exception:
            self.marks = []

    def _write(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch_ms", "iso", "event"])
            for ts, kind in sorted(self.marks):
                w.writerow([ts, _iso_ms(ts), kind])
        os.replace(tmp, self.path)

    def add(self, ts, kind):
        if kind not in ("enter", "leave"):
            raise ValueError(kind)
        ts = int(ts)
        # 在该时刻之前（含）的最近一条标注相同则去重（支持回放中间补标）
        prev = self.label_at(ts)
        want = 1 if kind == "enter" else 0
        if prev == want and (not self.marks or ts >= self.marks[-1][0]):
            return False
        self.marks.append((ts, kind))
        self.marks.sort()
        self.added.append((ts, kind))
        self._write()
        return True

    def undo(self):
        if not self.added:
            return None
        item = self.added.pop()
        try:
            self.marks.remove(item)
        except ValueError:
            return None
        self._write()
        return item

    def label_at(self, ts):
        ts = int(ts)
        value = None
        for mts, kind in self.marks:
            if mts <= ts:
                value = 1 if kind == "enter" else 0
            else:
                break
        return value

    def segments(self, guard_ms=GUARD_MS):
        ordered = sorted(self.marks)
        out = []
        for idx, (ts, kind) in enumerate(ordered):
            start = ts + guard_ms
            end = ordered[idx + 1][0] - guard_ms if idx + 1 < len(ordered) else None
            out.append((start, end, 1 if kind == "enter" else 0, kind))
        return out


class NoteStore:
    """备注：时间戳 + 文本；每次变更原子重写。"""

    def __init__(self, path):
        self.path = path
        self.notes = []      # [(epoch_ms, text)]，按时间排序
        self.added = []
        self._load()
        if not os.path.exists(path):
            self._write()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, newline="", encoding="utf-8") as fh:
                for row in list(csv.reader(fh))[1:]:
                    if len(row) >= 3:
                        self.notes.append((int(row[0]), row[2]))
            self.notes.sort()
        except Exception:
            self.notes = []

    def _write(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch_ms", "iso", "note"])
            for ts, text in sorted(self.notes):
                w.writerow([ts, _iso_ms(ts), text])
        os.replace(tmp, self.path)

    def add(self, ts, text):
        text = (text or "").strip()
        if not text:
            return False
        ts = int(ts)
        self.notes.append((ts, text))
        self.notes.sort()
        self.added.append((ts, text))
        self._write()
        return True

    def undo(self):
        if not self.added:
            return None
        item = self.added.pop()
        try:
            self.notes.remove(item)
        except ValueError:
            return None
        self._write()
        return item


class DualSession:
    """同时写 raw.jsonl（双雷达+传感器全量）与 raw.csv（24G 训练兼容），线程安全。"""

    def __init__(self, root, record=True, marks_path=None, notes_path=None):
        self.dir = root
        os.makedirs(root, exist_ok=True)
        self.jsonl_path = os.path.join(root, "raw.jsonl")
        self.raw_path = os.path.join(root, "raw.csv")
        self.marks = MarkStore(marks_path or os.path.join(root, "marks.csv"))
        self.notes = NoteStore(notes_path or os.path.join(root, "notes.csv"))
        self.recording = bool(record)
        self.count = 0
        self.frames24 = 0
        self.counts_by_type = {}
        self.rx_stats = {}
        self.opened_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._lock = threading.Lock()
        self._jfh = None
        self._cfh = None
        self._cw = None
        if self.recording:
            self._jfh = open(self.jsonl_path, "w", encoding="utf-8")
            self._cfh = open(self.raw_path, "w", newline="", encoding="utf-8")
            self._cw = csv.writer(self._cfh)
            self._cw.writerow(RAW_HEADER)
            self._cfh.flush()

    def update_rx_stats(self, stats):
        with self._lock:
            self.rx_stats = {
                k: stats[k] for k in ("rx_count", "seq_gaps", "parse_errors", "buf_overflows", "ui_drops")
                if k in stats
            }

    def write(self, ts, ev):
        if not self.recording:
            return
        ts = int(ts)
        with self._lock:
            if not self.recording:
                return
            if self._jfh is not None:
                self._jfh.write(json.dumps({"ts": ts, "ev": ev},
                                           ensure_ascii=False, separators=(",", ":")) + "\n")
                self.count += 1
                et = str(ev.get("t", "?"))
                self.counts_by_type[et] = self.counts_by_type.get(et, 0) + 1
                if self.count % 100 == 0:
                    self._jfh.flush()
            if ev.get("t") == "d" and self._cw is not None:
                gates = ev.get("g") or []
                if len(gates) >= GATES:
                    p = ev.get("p")
                    feats = ev.get("f")
                    row = [ts, int(ev.get("st", 0)), int(ev.get("cm", 0))]
                    row += [int(gates[i]) for i in range(GATES)]
                    row.append("" if p is None else "%.4f" % float(p))
                    # raw.csv 固定 32 列特征槽（与 RAW_HEADER 对齐）；完整 66 维 f 保存在 raw.jsonl
                    if feats:
                        f_vals = ["%.4f" % float(v) for v in feats[:2 * GATES]]
                        if len(f_vals) < 2 * GATES:
                            f_vals += [""] * (2 * GATES - len(f_vals))
                        row += f_vals
                    else:
                        row += [""] * (2 * GATES)
                    self._cw.writerow(row)
                    self.frames24 += 1
                    if self.frames24 % 50 == 0:
                        self._cfh.flush()

    def save_baseline(self, buf):
        """buf: list of 16-gate raw energy lists."""
        if np is None:
            raise RuntimeError("缺少 numpy，无法计算底噪")
        if len(buf) < 30:
            raise RuntimeError("底噪样本太少（%d 帧，建议 ≥60 帧）" % len(buf))
        arr = np.log1p(np.array(buf, dtype=float))[:, :GATES]
        mu = arr.mean(axis=0)
        sd = np.maximum(arr.std(axis=0), 1e-3)
        sec = round(len(buf) / 6.7, 1)
        now_ms = int(time.time() * 1000)
        path = os.path.join(self.dir, "baseline.json")
        data = {
            "gates": GATES,
            "frames": int(len(buf)),
            "seconds": sec,
            "mu": [round(float(v), 5) for v in mu],
            "sd": [round(float(v), 5) for v in sd],
            "ts_start": now_ms - int(sec * 1000),
            "ts_end": now_ms,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        return path, data

    def flush(self):
        with self._lock:
            for fh in (self._jfh, self._cfh):
                try:
                    if fh is not None:
                        fh.flush()
                except Exception:
                    pass

    def close(self):
        with self._lock:
            for fh in (self._jfh, self._cfh):
                try:
                    if fh is not None:
                        fh.flush()
                        fh.close()
                except Exception:
                    pass
            self._jfh = None
            self._cfh = None
            self._cw = None
            counts = dict(self.counts_by_type)
            rx_stats = dict(self.rx_stats)
        if self.count > 0 or self.frames24 > 0 or self.marks.marks or self.notes.notes:
            try:
                with open(os.path.join(self.dir, "meta.json"), "w",
                          encoding="utf-8") as fh:
                    json.dump({
                        "board": "R7",
                        "opened": self.opened_at,
                        "closed": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "events": self.count,
                        "frames24": self.frames24,
                        "counts_by_type": counts,
                        "rx_stats": rx_stats,
                        "marks": len(self.marks.marks),
                        "notes": len(self.notes.notes),
                    }, fh, ensure_ascii=False, indent=2)
            except Exception:
                pass


def load_raw(path):
    """读取 raw.csv（兼容旧格式），返回 [{ts, st, cm, g, p, f}, ...]。"""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        data = list(csv.reader(fh))
    if not data:
        return rows
    head = data[0]
    col = {name: i for i, name in enumerate(head)}
    gate_idx = [col["g%d" % i] for i in range(GATES) if "g%d" % i in col]
    p_idx = col.get("p")
    f_idx = [col["f%d" % i] for i in range(2 * GATES) if "f%d" % i in col]
    for row in data[1:]:
        try:
            gates = [int(float(row[i])) for i in gate_idx]
            if len(gates) != GATES:
                continue
            p = float(row[p_idx]) if (p_idx is not None and p_idx < len(row) and row[p_idx] != "") else None
            feats = None
            if f_idx and f_idx[0] < len(row) and row[f_idx[0]] != "":
                feats = [float(row[i]) for i in f_idx if i < len(row)]
            rows.append({
                "ts": int(row[0]),
                "st": int(row[col["state"]]),
                "cm": int(row[col["dist_cm"]]),
                "g": gates,
                "p": p,
                "f": feats,
            })
        except (ValueError, IndexError, KeyError):
            continue
    rows.sort(key=lambda r: r["ts"])
    return rows


def load_jsonl(path):
    """读取 raw.jsonl 或会话目录，返回 [{'ts': int, 'ev': dict}, ...]。"""
    if os.path.isdir(path):
        path = os.path.join(path, "raw.jsonl")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict) and isinstance(row.get("ev"), dict):
                rows.append({"ts": int(row.get("ts", 0)), "ev": row["ev"]})
    rows.sort(key=lambda r: r["ts"])
    return rows


def load_replay(path):
    """自动识别 raw.jsonl（双雷达）或 raw.csv（旧 24G 会话）。

    返回 (rows, session_dir, kind)，rows 统一为 [{'ts': int, 'ev': dict}, ...]。
    """
    path = os.path.abspath(path)
    if os.path.isdir(path):
        sdir = path
        jp = os.path.join(path, "raw.jsonl")
        cp = os.path.join(path, "raw.csv")
        if os.path.isfile(jp):
            return load_jsonl(jp), sdir, "jsonl"
        if os.path.isfile(cp):
            raw = load_raw(cp)
            return [{"ts": r["ts"], "ev": {"t": "d", "st": r["st"], "cm": r["cm"],
                                            "g": r["g"], "p": r["p"], "f": r["f"]}}
                    for r in raw], sdir, "csv"
        raise FileNotFoundError("目录中未找到 raw.jsonl 或 raw.csv：%s" % path)

    sdir = os.path.dirname(path)
    if path.lower().endswith(".csv"):
        raw = load_raw(path)
        return [{"ts": r["ts"], "ev": {"t": "d", "st": r["st"], "cm": r["cm"],
                                        "g": r["g"], "p": r["p"], "f": r["f"]}}
                for r in raw], sdir, "csv"
    return load_jsonl(path), sdir, "jsonl"


def feature_export(raw_path, marks_path, guard_ms=GUARD_MS, window=WINDOW):
    """按 train.py 口径生成 train.csv：过去 10 帧 log1p 均值+标准差，打点前后 5 s 丢弃。

    返回 (out_path, present_count, absent_count, dropped_count)。
    """
    if np is None:
        raise RuntimeError("需要 numpy 才能导出训练集")
    marks = MarkStore(marks_path)
    rows = load_raw(raw_path)
    if not rows or not marks.marks:
        raise RuntimeError("数据或打点为空（raw=%d 帧，marks=%d 条）" %
                           (len(rows), len(marks.marks)))
    times = np.array([r["ts"] for r in rows], dtype=np.int64)
    energies = np.array([r["g"] for r in rows], dtype=np.float64)

    segs = []
    ordered = sorted(marks.marks)
    for idx, (ts, kind) in enumerate(ordered):
        start = ts + guard_ms
        end = ordered[idx + 1][0] - guard_ms if idx + 1 < len(ordered) else int(times[-1])
        if end > start:
            segs.append((start, end, 1 if kind == "enter" else 0))
    ys = np.full(len(times), -1, dtype=np.int64)
    for start, end, value in segs:
        ys[(times >= start) & (times < end)] = value

    logs = np.log1p(energies)
    mean = np.empty_like(logs)
    std = np.empty_like(logs)
    for i in range(logs.shape[0]):
        lo = max(0, i - window + 1)
        chunk = logs[lo:i + 1]
        mean[i] = chunk.mean(axis=0)
        std[i] = chunk.std(axis=0)
    feats = np.concatenate([mean, std], axis=1)

    keep = ys >= 0
    keep[:max(0, window - 1)] = False
    out_path = os.path.join(os.path.dirname(os.path.abspath(raw_path)), "train.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["f%d" % i for i in range(2 * GATES)] + ["y"])
        for i in np.nonzero(keep)[0]:
            w.writerow(["%.6f" % v for v in feats[i]] + [int(ys[i])])
    present = int(((ys == 1) & keep).sum())
    absent = int(((ys == 0) & keep).sum())
    return out_path, present, absent, int((~keep).sum())
