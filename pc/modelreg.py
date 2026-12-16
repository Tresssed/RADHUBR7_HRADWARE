#!/usr/bin/env python3
"""radar-model/1 —— 本地模型协议：加载、校验、流式特征、打分、滞回。

一个模型 = 一个 JSON 文件，文件名去掉 .json 就是模型名：

    pc/models/<YYYYMMDD>-<feature>-<arch>-<tag>.json
    pc/models/20261208-ema20s66-lr-src.json
    pc/models/20261209-both32-gatenet-newpos4m.json

字段（全部自描述，加载器不猜）：

    protocol        固定 "radar-model/1"，不符直接拒载
    name / created  名称与导出时间
    arch            lr | cnn | tcn | mlp | gru | transformer | gatenet
    arch_kwargs     传给网络构造函数的额外参数
    feature         ema20s66 | log32 | gate20 | inv14 | both32 | both64 | raw32
    feature_kwargs  window / tau_s / rate / alpha / base

    inv14 是门无关特征：L=log1p(门)，取 7 个与"具体哪扇门"无关的凸起量
    （Lmax−中位数、Σ(L−中位数)⁺、L2、计数、以及 L−medfilt5(L) 的 max/Σ/计数），
    再做 10 帧窗 mean/std。不用 EMA，因此没有 60 s 预热；幅度仍随距离衰减。
    dims            特征维度；窗口张量则是通道数，配合 shape=[C, T]
    threshold       概率阈值
    hysteresis      on/off/on_frames/off_ms/low_ratio，缺省与板端一致
    params          lr: mu/sd/w/b；torch: mu/sd/weights_b64（np.savez 后 base64）
    train / metrics / board   溯源信息，不参与计算

本地模型只吃 g0..g15 原始门能量，自己算特征再打分，所以与板端 p 同源同帧，
两条曲线可以直接叠在一张图上比。特征提取只有这一份实现，训练（export_model.py）
和实时打分走同一个 Extractor，不会出现"训练一套、上线另一套"。

命令行自检：
    python3 pc/modelreg.py --list
    python3 pc/modelreg.py --check pc/models/xxx.json --session pc/sessions/<时间戳>
"""
import base64
import importlib.util
import io
import json
import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PROTOCOL = "radar-model/1"
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "pc" / "models"
GATES = 16
GUARD_MS = 5000

FEATURES = ("ema20s66", "log32", "gate20", "inv14", "both32", "both64",
            "raw32")
WINDOW_FEATURES = {"both32": ("both", 32), "both64": ("both", 64),
                   "raw32": ("raw", 32)}
ARCHS = ("lr", "cnn", "tcn", "mlp", "gru", "transformer", "gatenet")
DEFAULT_HYSTERESIS = {"on": 0.65, "off": 0.35, "on_frames": 3,
                      "off_ms": 30000, "low_ratio": 0.8}

_TRACKER = None


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def board_tracker():
    """板端 firmware/events.py 里的 Tracker（兼容旧 esp32/events.py），PC 侧直接复用。"""
    global _TRACKER
    if _TRACKER is None:
        cand = ROOT / "firmware" / "events.py"
        if not cand.is_file():
            cand = ROOT / "esp32" / "events.py"
        spec = importlib.util.spec_from_file_location("board_events", cand)
        mod = importlib.util.module_from_spec(spec)
        import sys
        sys.modules["board_events"] = mod
        spec.loader.exec_module(mod)
        _TRACKER = mod.Tracker
    return _TRACKER


# ------------------------------------------------------------------ 特征

class Extractor:
    """流式特征提取器：push(gates) 累积状态，feats() 给出当前特征。

    ema20s66 与板端 nn_model.Feats 逐帧一致（含预热期的部分窗口），所以拿它
    打分应当与板端 p 数值相同；其余特征与训练时的批量口径一致，要求窗口填满
    才出值（对应 window_stats 的 NaN 前缀）。
    """

    def __init__(self, feature, kwargs=None):
        kwargs = dict(kwargs or {})
        if feature not in FEATURES:
            raise ValueError("unknown feature %r" % feature)
        self.feature = feature
        if feature in WINDOW_FEATURES:
            self.channels, self.window = WINDOW_FEATURES[feature]
        else:
            self.channels, self.window = None, int(kwargs.get("window", 10))
        self.rate = float(kwargs.get("rate", 6.666666666666667))
        tau = float(kwargs.get("tau_s", 20.0))
        alpha = kwargs.get("alpha")
        self.alpha = float(alpha) if alpha is not None else \
            1.0 - math.exp(-1.0 / (tau * self.rate))
        self.base = kwargs.get("base")
        # 这几种特征的数值依赖 EMA 基线，需要 3τ 的预热；log32/raw32/inv14 不需要
        self.uses_ema = feature in ("ema20s66", "gate20", "both32", "both64")
        self.reset()

    def reset(self):
        self.b = None
        self.L = []
        self.R = []
        self.agg = []

    def push(self, gates):
        g = np.asarray(gates, dtype=np.float64)[:GATES]
        L = np.log1p(g)
        if self.base is not None:
            L = (L - np.asarray(self.base["mu"], dtype=np.float64)) / \
                np.asarray(self.base["sd"], dtype=np.float64)
        if self.b is None:
            self.b = L.copy()
        else:
            self.b = self.b + self.alpha * (L - self.b)
        R = L - self.b
        self.L.append(L)
        self.R.append(R)
        if len(self.L) > self.window:
            self.L.pop(0)
            self.R.pop(0)
        if self.feature == "gate20":
            self.agg.append(self._aggregates(L, R))
            if len(self.agg) > self.window:
                self.agg.pop(0)
        elif self.feature == "inv14":
            self.agg.append(self._prominence(L))
            if len(self.agg) > self.window:
                self.agg.pop(0)

    @staticmethod
    def _prominence(L):
        """inv14 的 7 个帧级标量：门无关的"局部凸起"量，不用 EMA。"""
        dev = L - np.median(L)
        devp = np.clip(dev, 0.0, None)
        pad = np.pad(L, 2, mode="edge")
        e = L - np.median(sliding_window_view(pad, 5), axis=-1)
        ep = np.clip(e, 0.0, None)
        return np.array([L.max() - np.median(L), devp.sum(),
                         math.sqrt(float((devp * devp).sum())),
                         float((dev > 1.0).sum()), e.max(), ep.sum(),
                         float((e > 1.0).sum())], dtype=np.float64)

    @staticmethod
    def _aggregates(L, R):
        Rp = np.clip(R, 0.0, None)
        Rn = np.clip(-R, 0.0, None)
        g = np.arange(GATES, dtype=np.float64)
        cen = float((Rp * g).sum() / max(float(Rp.sum()), 1e-6))
        top = np.sort(L)
        return np.array([Rp.sum(), Rn.sum(), R.max(), R.min(), R.std(), cen,
                         L.sum(), top[-1], top[-2], L.std()], dtype=np.float64)

    def ready(self):
        return len(self.L) >= self.window

    def shape(self):
        if self.channels == "both":
            return [2 * GATES, self.window]
        if self.channels == "raw":
            return [GATES, self.window]
        return {"ema20s66": [4 * GATES + 2], "log32": [2 * GATES],
                "gate20": [20], "inv14": [14]}[self.feature]

    def feats(self):
        f = self.feature
        if f == "ema20s66":
            aL, aR = np.array(self.L), np.array(self.R)
            cur = self.R[-1]
            return np.concatenate([
                aL.mean(axis=0), aL.std(axis=0), aR.mean(axis=0), aR.std(axis=0),
                [np.clip(cur, 0.0, None).sum(), np.clip(-cur, 0.0, None).sum()]])
        if not self.ready():
            return None
        if f == "log32":
            aL = np.array(self.L)
            return np.concatenate([aL.mean(axis=0), aL.std(axis=0)])
        if f in ("gate20", "inv14"):
            a = np.array(self.agg)
            return np.concatenate([a.mean(axis=0), a.std(axis=0)])
        L = np.array(self.L).T
        if self.channels == "raw":
            return L
        return np.concatenate([L, np.array(self.R).T], axis=0)


def batch_features(feature, gates, kwargs=None, rate=None):
    """整段跑一遍 Extractor，返回 (n, ...) 数组；预热期用 NaN 占位。

    训练和离线评测都走这里，保证与实时打分同一份特征实现。
    """
    kwargs = dict(kwargs or {})
    if rate is not None:
        kwargs["rate"] = float(rate)
        kwargs.pop("alpha", None)
    ex = Extractor(feature, kwargs)
    n = len(gates)
    out = np.full((n,) + tuple(ex.shape()), np.nan, dtype=np.float64)
    for i in range(n):
        ex.push(gates[i])
        x = ex.feats()
        if x is not None:
            out[i] = x
    return out


# ------------------------------------------------------------------ 权重

def pack_state(state_dict):
    buf = io.BytesIO()
    np.savez(buf, **{k: v.detach().cpu().numpy() for k, v in state_dict.items()})
    return base64.b64encode(buf.getvalue()).decode()


def unpack_state(blob):
    with np.load(io.BytesIO(base64.b64decode(blob))) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ 校验

def validate(doc):
    if doc.get("protocol") != PROTOCOL:
        raise ValueError("protocol %r != %r" % (doc.get("protocol"), PROTOCOL))
    for key in ("arch", "feature", "dims", "params"):
        if key not in doc:
            raise ValueError("missing field %r" % key)
    arch, feature = doc["arch"], doc["feature"]
    if arch not in ARCHS:
        raise ValueError("unknown arch %r" % arch)
    if feature not in FEATURES:
        raise ValueError("unknown feature %r" % feature)
    if (arch == "lr") != (feature not in WINDOW_FEATURES):
        raise ValueError("arch %r cannot consume feature %r" % (arch, feature))
    if arch == "gatenet" and WINDOW_FEATURES[feature][0] != "both":
        raise ValueError("gatenet needs a both32/both64 feature")
    params = doc["params"]
    if arch == "lr":
        for key in ("mu", "sd", "w", "b"):
            if key not in params:
                raise ValueError("params missing %r" % key)
        n = int(doc["dims"])
        if not len(params["mu"]) == len(params["sd"]) == len(params["w"]) == n:
            raise ValueError("params length does not match dims=%d" % n)
    else:
        for key in ("mu", "sd", "weights_b64"):
            if key not in params:
                raise ValueError("params missing %r" % key)
    return doc


def describe(doc):
    bits = ["%s/%s" % (doc["feature"], doc["arch"]), "dims=%s" % doc["dims"]]
    if doc.get("shape"):
        bits.append("shape=%s" % doc["shape"])
    bits.append("thr=%.2f" % float(doc.get("threshold", 0.5)))
    m = doc.get("metrics") or {}
    if m.get("acc") is not None:
        bits.append("acc=%.3f recall=%.3f far=%.3f" % (
            m.get("acc", float("nan")), m.get("recall", float("nan")),
            m.get("far", float("nan"))))
    tr = doc.get("train") or {}
    if tr.get("rows"):
        bits.append("rows=%s" % tr["rows"])
    return " · ".join(bits)


def save(doc, path):
    doc = dict(doc)
    doc.setdefault("protocol", PROTOCOL)
    validate(doc)
    Path(path).write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    return Path(path)


def load(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    validate(doc)
    doc.setdefault("name", path.stem)
    return Model(doc, path)


def list_models(directory=None):
    """扫目录，返回 [{path, name, ok, error, doc}]，按文件名排序。"""
    out = []
    d = Path(directory or MODELS_DIR)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        item = dict(path=p, name=p.stem, ok=True, error=None, doc=None,
                    arch=None)
        try:
            item["doc"] = validate(json.loads(p.read_text()))
            item["arch"] = item["doc"].get("arch")
        except Exception as exc:
            item["ok"], item["error"] = False, str(exc)
        out.append(item)
    return out


# ------------------------------------------------------------------ 打分

class Model:
    """一个已加载的本地模型：push 门能量，拿到概率与判定。"""

    def __init__(self, doc, path=None):
        validate(doc)
        self.doc = doc
        self.path = Path(path) if path else None
        self.name = doc.get("name") or (self.path.stem if self.path else "model")
        self.arch = doc["arch"]
        if self.arch != "lr" and not torch_available():
            raise RuntimeError(
                "模型 %s 属于 %s，打分需要 torch，但当前 Python 没装 torch。"
                "请用带 torch 的解释器启动（项目内是 .venv-ds/bin/python），"
                "或改用不需要 torch 的 LR 模型。" % (self.name, self.arch))
        self.feature = doc["feature"]
        self.dims = int(doc["dims"])
        self.threshold = float(doc.get("threshold", 0.5))
        self.hysteresis = dict(DEFAULT_HYSTERESIS, **(doc.get("hysteresis") or {}))
        self.extractor = Extractor(self.feature, doc.get("feature_kwargs"))
        fk = doc.get("feature_kwargs") or {}
        tau = float(fk.get("tau_s", 20.0))
        rate = float(fk.get("rate", self.extractor.rate))
        # 依赖 EMA 的特征要 3 个时间常数才与板端对齐；其余只需填满窗口
        if self.extractor.uses_ema:
            self.warm_frames = max(self.extractor.window,
                                   int(round(3.0 * tau * rate)))
        else:
            self.warm_frames = self.extractor.window
        self.pushed = 0
        self.use_tracker = True
        self.last_p = None
        self.last_state = None
        self._tracker = None
        self._net = None
        p = doc["params"]
        if self.arch == "lr":
            self._mu = np.asarray(p["mu"], dtype=np.float64)
            self._sd = np.asarray(p["sd"], dtype=np.float64)
            self._w = np.asarray(p["w"], dtype=np.float64)
            self._b = float(p["b"])
        else:
            self._mu = np.asarray(p["mu"], dtype=np.float32)
            self._sd = np.asarray(p["sd"], dtype=np.float32)

    def reset(self):
        self.extractor.reset()
        self._tracker = None
        self.last_p = None
        self.last_state = None
        self.pushed = 0

    def reset_tracker(self):
        self._tracker = None
        self.last_state = None

    def warmed(self):
        return self.pushed >= self.warm_frames

    def _net_once(self):
        if self._net is None:
            import torch
            from nets import build_arch
            kw = dict(self.doc.get("arch_kwargs") or {})
            width = self.extractor.window
            net = build_arch(self.arch, cin=self.dims, width=width, **kw)
            net.load_state_dict({k: torch.from_numpy(v)
                                 for k, v in unpack_state(
                                     self.doc["params"]["weights_b64"]).items()})
            net.eval()
            self._net = net
        return self._net

    def score(self, x):
        if self.arch == "lr":
            z = float(((x - self._mu) / self._sd) @ self._w + self._b)
        else:
            import torch
            net = self._net_once()
            with torch.no_grad():
                xb = torch.from_numpy(
                    ((x[None] - self._mu) / self._sd).astype(np.float32))
                z = float(net(xb))
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def decide(self, p, ts_ms):
        if not self.use_tracker:
            return p >= self.threshold
        if self._tracker is None:
            h = self.hysteresis
            self._tracker = board_tracker()(h["on"], h["off"], h["on_frames"],
                                            h["off_ms"], h["low_ratio"])
        self._tracker.update(p, 0, int(ts_ms))
        st = self._tracker.state
        return None if st is None else st == "present"

    def push(self, gates, ts_ms=None):
        self.extractor.push(gates)
        self.pushed += 1
        x = self.extractor.feats()
        if x is None:
            return None
        self.last_p = self.score(x)
        if ts_ms is not None:
            self.last_state = self.decide(self.last_p, ts_ms)
        return self.last_p


# ------------------------------------------------------------------ 会话

def read_session(path):
    """容错读 raw.csv（部分会话尾部带多余特征列），返回 ts, gates, events, rate。"""
    d = Path(path)
    raw = d if d.is_file() else d / "raw.csv"
    ts, gates = [], []
    with open(raw) as fh:
        next(fh)
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 3 + GATES:
                continue
            ts.append(int(parts[0]))
            gates.append([float(parts[3 + k]) for k in range(GATES)])
    ts = np.array(ts, dtype=np.int64)
    gates = np.array(gates, dtype=np.float64)
    order = np.argsort(ts, kind="stable")
    ts, gates = ts[order], gates[order]
    events = []
    marks = d / "marks.csv" if d.is_dir() else raw.parent / "marks.csv"
    if marks.exists():
        with open(marks) as fh:
            next(fh)
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    events.append((int(parts[0]), parts[2]))
    events.sort()
    rate = 1000.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else 6.6667
    return ts, gates, events, rate


def labels(ts, events, guard_ms=GUARD_MS):
    y = np.zeros(len(ts), dtype=np.int64)
    segs, cur = [], None
    for t, kind in events:
        if kind == "enter" and cur is None:
            cur = t
        elif kind == "leave" and cur is not None:
            segs.append((cur, t))
            cur = None
    if cur is not None:
        segs.append((cur, int(ts[-1]) + 1))
    for a, b in segs:
        y[(ts >= a) & (ts < b)] = 1
    for t, _ in events:
        y[(ts >= t) & (ts < t + guard_ms)] = -1
    return y


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="radar-model/1 模型目录与自检")
    ap.add_argument("--list", action="store_true", help="列出 pc/models 下的模型")
    ap.add_argument("--dir", default=None, help="模型目录，默认 pc/models")
    ap.add_argument("--check", metavar="MODEL.json")
    ap.add_argument("--session", help="与 --check 一起用：回放一段会话说分")
    args = ap.parse_args(argv)

    if args.list or not args.check:
        items = list_models(args.dir)
        if not items:
            print("no models in %s" % (args.dir or MODELS_DIR))
        for it in items:
            print("%-44s %s" % (it["name"], describe(it["doc"]) if it["ok"]
                                 else "INVALID: %s" % it["error"]))
        if not args.check:
            return 0

    model = load(args.check)
    print("%s: %s" % (model.name, describe(model.doc)))
    if not args.session:
        return 0
    ts, gates, events, rate = read_session(args.session)
    y = labels(ts, events)
    p = np.full(len(ts), np.nan, dtype=np.float64)
    for i in range(len(ts)):
        v = model.push(gates[i], int(ts[i]))
        if v is not None:
            p[i] = v
    ok = (y >= 0) & np.isfinite(p)
    pred = p[ok] >= model.threshold
    yy = y[ok]
    tp = int((pred & (yy == 1)).sum())
    fn = int((~pred & (yy == 1)).sum())
    fp = int((pred & (yy == 0)).sum())
    tn = int((~pred & (yy == 0)).sum())
    print("frames=%d rows=%d rate=%.3f Hz" % (len(ts), int(ok.sum()), rate))
    print("acc=%.4f recall=%.4f far=%.4f" % (
        (tp + tn) / max(len(yy), 1), tp / max(tp + fn, 1), fp / max(fp + tn, 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
