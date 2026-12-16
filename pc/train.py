#!/usr/bin/env python3
"""训练 ESP32 可运行的人体存在分类小模型并导出 firmware/nn_model.py。

输入：数据 CSV（epoch_ms,state,dist_cm,g0..g15）+ 打点 CSV（epoch_ms,iso,event）。
标签以打点为准：enter=有人，leave=无人；每次打点前后 GUARD_MS 丢弃。

用法：
    python3 pc/train.py --csv data_1206.csv --labels labels_1206.csv
"""

import argparse
import csv
import os
import sys

import numpy as np
from scipy.optimize import minimize

GATES = 16
GUARD_MS = 5000
WINDOW = 10          # 约 1.5 秒 @ 6.8 Hz
L2 = 1.0


def load_data(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    values = rows[1:]
    times = np.array([int(r[0]) for r in values], dtype=np.int64)
    energies = np.array([[int(v) for v in r[3:3 + GATES]] for r in values],
                        dtype=np.float64)
    if energies.shape[1] != GATES:
        raise SystemExit("CSV 缺少 %d 个门能量列：%s" % (GATES, path))
    return times, energies


def load_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    events = [(int(r[0]), r[2]) for r in rows if r[2] in ("enter", "leave")]
    if not events:
        raise SystemExit("打点 CSV 为空：%s" % path)
    return sorted(events)


def build_segments(times, events, guard_ms):
    t0, t1 = int(times[0]), int(times[-1])
    segs = []
    for idx, (t, kind) in enumerate(events):
        start = t + guard_ms
        end = events[idx + 1][0] - guard_ms if idx + 1 < len(events) else t1
        start = min(max(start, t0), t1)
        end = min(max(end, t0), t1)
        if end > start:
            segs.append({
                "start": start, "end": end,
                "y": 1 if kind == "enter" else 0,
                "name": "%s#%d" % ("present" if kind == "enter" else "empty", idx),
            })
    return segs


def label_frames(times, segs):
    ys = np.full(len(times), -1, dtype=np.int64)
    for seg in segs:
        mask = (times >= seg["start"]) & (times < seg["end"])
        ys[mask] = seg["y"]
    return ys


def window_feats(energies, window):
    """返回 32 维特征：过去 window 帧 log1p 门能量的均值 + 标准差。"""
    logs = np.log1p(energies)
    sq = logs * logs
    cs = np.zeros((logs.shape[0] + 1, GATES))
    cq = np.zeros((logs.shape[0] + 1, GATES))
    np.cumsum(logs, axis=0, out=cs[1:])
    np.cumsum(sq, axis=0, out=cq[1:])
    mean = np.empty_like(logs)
    std = np.empty_like(logs)
    for i in range(logs.shape[0]):
        count = min(window, i + 1)
        s = cs[i + 1] - cs[i + 1 - count]
        q = cq[i + 1] - cq[i + 1 - count]
        m = s / count
        mean[i] = m
        std[i] = np.sqrt(np.maximum(0.0, q / count - m * m))
    return np.hstack([mean, std])


def fit_logreg(feats, ys, l2=L2):
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0)
    sd[sd < 1e-6] = 1.0
    z = (feats - mu) / sd
    n = len(ys)
    pos = int(ys.sum())
    neg = n - pos
    wpos = n / (2.0 * max(pos, 1))
    wneg = n / (2.0 * max(neg, 1))
    sw = np.where(ys == 1, wpos, wneg)

    def objective(theta):
        w = theta[:-1]
        b = theta[-1]
        logits = z @ w + b
        loss = (sw * (np.logaddexp(0.0, logits) - ys * logits)).sum() / n
        loss += 0.5 * l2 * (w @ w) / n
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = z.T @ (sw * (p - ys)) / n + l2 * w / n
        return loss, np.append(grad, (sw * (p - ys)).sum() / n)

    res = minimize(objective, np.zeros(feats.shape[1] + 1), jac=True, method="L-BFGS-B")
    return mu, sd, res.x[:-1], float(res.x[-1])


def proba(feats, mu, sd, w, b):
    return 1.0 / (1.0 + np.exp(-(((feats - mu) / sd) @ w + b)))


def main(argv=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="训练人体存在小模型")
    parser.add_argument("--csv", default=os.path.join(root, "data_1206.csv"))
    parser.add_argument("--labels", default=os.path.join(root, "labels_1206.csv"))
    parser.add_argument("--out", default=os.path.join(root, "firmware", "nn_model.py"))
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--guard", type=int, default=GUARD_MS,
                        help="打点前后丢弃的毫秒数，默认 5000")
    parser.add_argument("--split", type=float, default=0.65,
                        help="时间切分：前段训练、后段测试的比例，默认 0.65")
    args = parser.parse_args(argv)

    times, energies = load_data(args.csv)
    events = load_labels(args.labels)
    segs = build_segments(times, events, args.guard)
    ys = label_frames(times, segs)
    feats = window_feats(energies, args.window)

    t_start = times[0] / 1000.0
    minutes = (times[-1] - times[0]) / 60000.0
    print("数据：%d 帧 / %.1f 分钟；可用标注 %d 帧（有人 %d / 无人 %d）"
          % (len(times), minutes, int((ys >= 0).sum()),
             int((ys == 1).sum()), int((ys == 0).sum())))
    for seg in segs:
        print("  %-9s %8.1f s" % (seg["name"], (seg["end"] - seg["start"]) / 1000.0))

    labeled = ys >= 0
    print("\n块级留一验证（用其余块训练，测该块）：")
    print("%-10s %6s %8s %8s %8s" % ("块", "帧数", "准确率", "召回", "误报"))
    pooled_p = []
    pooled_y = []
    for seg in segs:
        test = (times >= seg["start"]) & (times < seg["end"])
        train = labeled & ~test
        mu, sd, w, b = fit_logreg(feats[train], ys[train])
        p = proba(feats[test], mu, sd, w, b)
        pred = p >= 0.5
        y = ys[test]
        acc = (pred == (y == 1)).mean()
        if seg["y"] == 1:
            recall = pred.mean()
            far = float("nan")
        else:
            recall = float("nan")
            far = pred.mean()
        pooled_p.append(p)
        pooled_y.append(y)
        print("%-10s %6d %7.1f%% %7s %7s" % (
            seg["name"], test.sum(), 100 * acc,
            "-" if np.isnan(recall) else "%.1f%%" % (100 * recall),
            "-" if np.isnan(far) else "%.1f%%" % (100 * far)))

    p_all = np.concatenate(pooled_p)
    y_all = np.concatenate(pooled_y)
    print("\n汇总（阈值 0.5）：准确率 %.1f%%，有人召回 %.1f%%，无人误报 %.1f%%" % (
        100 * ((p_all >= 0.5) == (y_all == 1)).mean(),
        100 * (p_all[y_all == 1] >= 0.5).mean(),
        100 * (p_all[y_all == 0] >= 0.5).mean()))
    print("阈值扫描：")
    for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        pred = p_all >= th
        rec = pred[y_all == 1].mean()
        far = pred[y_all == 0].mean()
        print("  th=%.1f  召回 %.1f%%  误报 %.1f%%" % (th, 100 * rec, 100 * far))

    cut = int(times[0] + args.split * (times[-1] - times[0]))
    train_m = labeled & (times < cut)
    test_m = labeled & (times >= cut)
    import time as _time
    print("\n时间切分验证：训练 < %s，测试 >= %s（测试集不参与训练）" % (
        _time.strftime("%H:%M:%S", _time.localtime(cut / 1000.0)),
        _time.strftime("%H:%M:%S", _time.localtime(cut / 1000.0))))
    print("  训练 %d 帧（有人 %d / 无人 %d），测试 %d 帧（有人 %d / 无人 %d）" % (
        train_m.sum(), (ys[train_m] == 1).sum(), (ys[train_m] == 0).sum(),
        test_m.sum(), (ys[test_m] == 1).sum(), (ys[test_m] == 0).sum()))
    if train_m.sum() and test_m.sum():
        mu, sd, w, b = fit_logreg(feats[train_m], ys[train_m])
        pred = proba(feats[test_m], mu, sd, w, b) >= 0.5
        y_te = ys[test_m]
        print("  测试集准确率 %.1f%%" % (100 * (pred == (y_te == 1)).mean()))
        if (y_te == 1).any():
            print("  有人召回 %.1f%%" % (100 * pred[y_te == 1].mean()))
        if (y_te == 0).any():
            print("  无人误报 %.1f%%" % (100 * pred[y_te == 0].mean()))

    mu, sd, w, b = fit_logreg(feats[labeled], ys[labeled])
    train_acc = ((proba(feats[labeled], mu, sd, w, b) >= 0.5) == (ys[labeled] == 1)).mean()
    print("\n全量训练（仅供导出）：训练集准确率 %.1f%%" % (100 * train_acc))

    def fmt(arr):
        return "(\n    " + ",\n    ".join("%.6f" % v for v in arr) + ",\n)"

    src = '''"""自动生成：pc/train.py（%s），勿手改。

输入：过去 %d 帧 log1p(门能量) 的均值与标准差，共 32 维。
输出：有人概率（sigmoid 线性判别）。
"""

import math

WINDOW = %d
THRESHOLD = 0.5
MU = %s
SD = %s
WEIGHTS = %s
BIAS = %.6f


def prob(feats):
    z = BIAS
    for i in range(len(WEIGHTS)):
        z += WEIGHTS[i] * (feats[i] - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)
''' % (os.path.basename(args.csv), args.window, args.window,
       fmt(mu), fmt(sd), fmt(w), b)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print("已导出 %s" % args.out)


if __name__ == "__main__":
    sys.exit(main())
