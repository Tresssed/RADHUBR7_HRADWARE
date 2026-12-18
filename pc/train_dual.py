#!/usr/bin/env python3
"""训练 R7 跨场景 V2 双雷达（24G LD2410S + 60G LD6002B）轻量 GBDT 存在检测模型并导出 firmware/dual_model.py。

V2 跨场景特征（56 维，零绝对底噪依赖，无旧桌面幽灵区硬编码，双时间尺度快速入座 + 趴睡/静坐持续微动保持）：
  - 24G 快速窗 W24_S=10 帧 (~1.5 s, 12 维)：全门相对底噪局部凸起、近/中门比、近门能量占比、门间熵（均值+标准差）
  - 24G 中时窗 W24_L=64 帧 (~9.5 s, 14 维)：近/中门遮挡特征、时序波动 std、5 帧平滑低频呼吸漂移比 sr10
  - 60G 3 s 快速窗（12 维）：去绝对 X 坐标，基于环境无关物理分区 Front(y<0.50)/Seat(y∈[0.50,1.05])/Far(y>1.05) 的
    Laplace 正则化占比、3D 点云体积展宽、目标分区占比与主目标径向距离 y
  - 60G 10 s 持续微动窗（14 维）：桥接趴睡/静坐稀疏呼吸脉冲 + 目标 3D 时序抖动 jitter + 多普勒微动
  - 跨模态交互（4 维）：24G 相对能量 × 60G 正则化座位置信度 / 目标座位占比

用法：
    OMP_NUM_THREADS=1 ESP32雷达/.venv-ds/bin/python pc/train_dual.py \
        --out firmware/dual_model.py
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

GATES = 16
W24_S = 10        # ~1.5 s 快速响应窗
W24_L = 64        # ~9.5 s 呼吸/微动持续窗
W60_S_MS = 3000   # 3 s 快速 60G 窗
W60_L_MS = 10000  # 10 s 持续 60G 窗
PRIOR_S = 12.0    # 3 s 点云占比 Laplace 先验（抑制极稀疏噪点虚高）
PRIOR_L = 30.0    # 10 s 点云占比 Laplace 先验
EVAL_GUARD_MS = 5000
TRAIN_LEAVE_GUARD_MS = 10000

# 环境无关物理座位 ROI（无旧桌面 x-Ghost 硬编码）：
#   x ∈ [-0.82, 0.55]：兼容正常就座与笔记本遮挡时被拉偏的躯干质心
#   y ∈ [0.50, 1.05]：y < 0.50 归为桌沿静态前景（旧桌面幽灵/纯笔记本），y > 1.05 归为背景行人
#   z ∈ [-0.50, 0.55]：向下覆盖趴着休息头部/肩部高度（z 低至 -0.45 m）
DEFAULT_SEAT_ROI = (-0.82, 0.55, 0.50, 1.05, -0.50, 0.55)

DEFAULT_SESSIONS = [
    "20261217-171152-live",
    "20261218-173816-live",
    "20261218-180953-live",
]

# 已知会话标注清洗规则（epoch_ms）：
# - 20261218-173816-live: 18:03:31 备注“刚刚人离开了一段，掐掉”，实测离座返座区间 18:02:25..18:03:20
# - 20261218-180953-live: 18:30:00 后未打 leave 离座（raw.jsonl 仍在后台持续录制），截断至 18:29:55
SESSION_CLEAN = {
    "20261217-171152-live": {"exclude": [], "cap_ms": None},
    "20261218-173816-live": {"exclude": [(1797588145000, 1797588200000)], "cap_ms": None},
    "20261218-180953-live": {"exclude": [], "cap_ms": 1797589795000},
}

FEATURE_NAMES = [
    # 24G fast window (12)
    "24_inv_peak_ms", "24_inv_l2_ms", "24_inv_loc_ms",
    "24_r12_ms", "24_r3_ms", "24_g23_ms", "24_nfrac_ms", "24_ent7_ms",
    "24_inv_peak_ss", "24_r12_ss", "24_g23_ss", "24_nfrac_ss",
    # 24G medium window (14)
    "24_inv_peak_ml", "24_r12_ml", "24_r3_ml", "24_r4_ml", "24_g23_ml", "24_nfrac_ml", "24_ent7_ml",
    "24_r12_sl", "24_g23_sl", "24_nfrac_sl", "24_ent7_sl",
    "24_r12_ma5_s10", "24_r12_sr10", "24_g23_sr10",
    # 60G 3s fast window (12)
    "60_ne_3s", "60_seat_ne_3s", "60_log_spts_3s",
    "60_seat_c_3s", "60_front_c_3s", "60_far_c_3s",
    "60_seat_spr_3s", "60_all_spr_3s",
    "60_tg_seat_3s", "60_tg_front_3s", "60_tg_far_3s", "60_tg_ty_3s",
    # 60G 10s sustained window (14)
    "60_ne_10s", "60_seat_ne_10s", "60_log_spts_10s",
    "60_seat_c_10s", "60_front_c_10s", "60_far_c_10s",
    "60_seat_spr_10s", "60_seat_py_10s",
    "60_tg_seat_10s", "60_tg_front_10s", "60_tg_far_10s",
    "60_tg_ty_10s", "60_tg_jit_10s", "60_tg_dop_10s",
    # Cross-modal fusion (4)
    "cross_r12_seatc3", "cross_r12_tgseat3", "cross_g23_seatc10", "cross_r12_tgseat10",
]


def load_session(sess_dir, seat_roi=DEFAULT_SEAT_ROI,
                 eval_guard_ms=EVAL_GUARD_MS,
                 train_leave_guard_ms=TRAIN_LEAVE_GUARD_MS):
    sess_name = os.path.basename(os.path.abspath(sess_dir))
    marks_path = os.path.join(sess_dir, "marks.csv")
    jsonl_path = os.path.join(sess_dir, "raw.jsonl")
    marks = []
    with open(marks_path, newline="", encoding="utf-8") as fh:
        for r in list(csv.reader(fh))[1:]:
            if len(r) >= 3 and r[2] in ("enter", "leave"):
                marks.append((int(r[0]), r[1], r[2]))
    marks.sort()
    if not marks:
        raise SystemExit("marks.csv 为空：%s" % marks_path)

    sx0, sx1, sy0, sy1, sz0, sz1 = seat_roi
    d_ts, d_ms, d_cm, d_g = [], [], [], []
    p60_ms_l, p60_rows = [], []
    t60_ms_l, t60_rows = [], []
    d_p60_hi, d_t60_hi = [], []

    clean_cfg = SESSION_CLEAN.get(sess_name, {})
    cap_ms = clean_cfg.get("cap_ms")

    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            ts = int(row["ts"])
            if cap_ms is not None and ts > cap_ms:
                break
            ev = row.get("ev") or {}
            t = ev.get("t")
            bms = int(ev.get("ms", ts))
            if t == "d":
                g = ev.get("g")
                if g and len(g) >= GATES:
                    d_ts.append(ts)
                    d_ms.append(bms)
                    d_cm.append(int(ev.get("cm", 0)))
                    d_g.append(g[:GATES])
                    d_p60_hi.append(len(p60_rows))
                    d_t60_hi.append(len(t60_rows))
            elif t == "p60":
                pc = ev.get("pc") or []
                k = len(pc)
                p60_ms_l.append(bms)
                if k == 0:
                    p60_rows.append((0.0,) * 18)
                else:
                    ax = ay = az = ax2 = ay2 = az2 = 0.0
                    sx = sy = sz = sx2 = sy2 = sz2 = 0.0
                    n_seat = n_front = n_far = 0.0
                    for pt in pc:
                        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
                        ax += x; ay += y; az += z
                        ax2 += x * x; ay2 += y * y; az2 += z * z
                        if sx0 <= x <= sx1 and sy0 <= y <= sy1 and sz0 <= z <= sz1:
                            n_seat += 1.0
                            sx += x; sy += y; sz += z
                            sx2 += x * x; sy2 += y * y; sz2 += z * z
                        elif y < sy0:
                            n_front += 1.0
                        elif y > sy1:
                            n_far += 1.0
                    seat_ne = 1.0 if n_seat > 0.0 else 0.0
                    p60_rows.append((1.0, float(k), seat_ne, n_seat, n_front, n_far,
                                     ax, ay, az, ax2, ay2, az2,
                                     sx, sy, sz, sx2, sy2, sz2))
            elif t == "t60":
                tg = ev.get("tg") or []
                t60_ms_l.append(bms)
                if not tg:
                    t60_rows.append((0.0,) * 11)
                else:
                    any_seat = any_front = any_far = max_dop = 0.0
                    bx, by, bz = float(tg[0][0]), float(tg[0][1]), float(tg[0][2])
                    for g in tg:
                        gx, gy, gz = float(g[0]), float(g[1]), float(g[2])
                        if sx0 <= gx <= sx1 and sy0 <= gy <= sy1 and sz0 <= gz <= sz1:
                            if any_seat == 0.0:
                                bx, by, bz = gx, gy, gz
                            any_seat = 1.0
                        elif gy < sy0:
                            any_front = 1.0
                        elif gy > sy1:
                            any_far = 1.0
                        d = abs(float(g[3]))
                        if d > max_dop:
                            max_dop = d
                    only_front = 1.0 if (any_seat == 0.0 and any_front > 0.0) else 0.0
                    only_far = 1.0 if (any_seat == 0.0 and any_far > 0.0) else 0.0
                    t60_rows.append((1.0, any_seat, only_front, only_far,
                                     bx, by, bz, bx * bx, by * by, bz * bz, max_dop))

    d_ts = np.array(d_ts, dtype=np.int64)
    d_ms = np.array(d_ms, dtype=np.int64)
    d_cm = np.array(d_cm, dtype=np.float64)
    d_g = np.array(d_g, dtype=np.float64)
    p_hi = np.array(d_p60_hi, dtype=np.int64)
    t_hi = np.array(d_t60_hi, dtype=np.int64)
    N = len(d_ts)

    # ---- 24G 无绝对底噪依赖特征（9 标量 × 快速 1.5s + 中时 9.5s + 低频呼吸平滑比）----
    L = np.log1p(d_g)
    med16 = np.median(L, axis=1)
    bg = np.median(L[:, 6:], axis=1)
    dev = np.maximum(0.0, L - med16[:, None])
    pad = np.pad(L, ((0, 0), (2, 2)), mode="edge")
    mf5 = np.median(sliding_window_view(pad, 5, axis=1), axis=-1)
    e_pos = np.maximum(0.0, L - mf5)

    g12 = np.maximum(L[:, 1], L[:, 2])
    inv_peak = L.max(axis=1) - med16
    inv_l2 = np.sqrt((dev * dev).sum(axis=1))
    inv_loc = e_pos.max(axis=1)
    r12 = g12 - bg
    r3 = L[:, 3] - bg
    r4 = L[:, 4] - bg
    g23 = g12 - L[:, 3]

    ex5 = np.maximum(0.0, L[:, 1:6] - bg[:, None])
    nfrac = (ex5[:, 0] + ex5[:, 1]) / np.maximum(1e-6, ex5.sum(axis=1))
    ex7 = np.maximum(0.0, L[:, 1:8] - bg[:, None])
    p7 = ex7 / np.maximum(1e-6, ex7.sum(axis=1, keepdims=True))
    ent7 = -(p7 * np.log(np.maximum(1e-9, p7))).sum(axis=1)

    raw9 = np.column_stack([inv_peak, inv_l2, inv_loc, r12, r3, r4, g23, nfrac, ent7])

    def roll_ms_mat(mat, W):
        cs = np.vstack([np.zeros((1, mat.shape[1])), np.cumsum(mat, axis=0)])
        cq = np.vstack([np.zeros((1, mat.shape[1])), np.cumsum(mat * mat, axis=0)])
        hi = np.arange(1, N + 1)
        lo = np.maximum(0, hi - W)
        cnt = (hi - lo)[:, None]
        m = (cs[hi] - cs[lo]) / cnt
        s = np.sqrt(np.maximum(0.0, (cq[hi] - cq[lo]) / cnt - m * m))
        return m, s

    m_s, s_s = roll_ms_mat(raw9, W24_S)
    m_l, s_l = roll_ms_mat(raw9, W24_L)

    def smooth_stats(vec):
        cs5 = np.concatenate([[0.0], np.cumsum(vec)])
        hi = np.arange(1, N + 1)
        lo5 = np.maximum(0, hi - 5)
        ma5 = (cs5[hi] - cs5[lo5]) / (hi - lo5)
        _, sm_ma5 = roll_ms_mat(ma5[:, None], W24_L)
        _, sm_raw = roll_ms_mat(vec[:, None], W24_L)
        sr = (sm_ma5[:, 0] ** 2) / np.maximum(1e-4, sm_raw[:, 0] ** 2)
        return sm_ma5[:, 0], sr

    r12_ma5_s10, r12_sr10 = smooth_stats(r12)
    _, g23_sr10 = smooth_stats(g23)

    # ---- 60G 双尺度（3 s 快速窗 + 10 s 持续微动窗）----
    p60_ms = np.array(p60_ms_l, dtype=np.int64)
    p60_arr = np.array(p60_rows, dtype=np.float64) if p60_rows else np.zeros((0, 18))
    cs_p = np.vstack([np.zeros((1, 18)), np.cumsum(p60_arr, axis=0)])

    t60_ms = np.array(t60_ms_l, dtype=np.int64)
    t60_arr = np.array(t60_rows, dtype=np.float64) if t60_rows else np.zeros((0, 11))
    cs_t = np.vstack([np.zeros((1, 11)), np.cumsum(t60_arr, axis=0)])

    def win60(W_ms, prior_k):
        plo = np.minimum(p_hi, np.searchsorted(p60_ms, d_ms - W_ms, side="left"))
        tlo = np.minimum(t_hi, np.searchsorted(t60_ms, d_ms - W_ms, side="left"))
        pw = cs_p[p_hi] - cs_p[plo]
        pcnt = np.maximum(1.0, (p_hi - plo).astype(np.float64))
        ptot = np.maximum(1.0, pw[:, 1])
        ptot_reg = pw[:, 1] + prior_k
        sptot = np.maximum(1.0, pw[:, 3])

        axm = pw[:, 6] / ptot; aym = pw[:, 7] / ptot; azm = pw[:, 8] / ptot
        aspr = np.sqrt(
            np.maximum(0.0, pw[:, 9] / ptot - axm * axm) +
            np.maximum(0.0, pw[:, 10] / ptot - aym * aym) +
            np.maximum(0.0, pw[:, 11] / ptot - azm * azm)
        )
        sxm = pw[:, 12] / sptot; sym = pw[:, 13] / sptot; szm = pw[:, 14] / sptot
        sspr = np.sqrt(
            np.maximum(0.0, pw[:, 15] / sptot - sxm * sxm) +
            np.maximum(0.0, pw[:, 16] / sptot - sym * sym) +
            np.maximum(0.0, pw[:, 17] / sptot - szm * szm)
        )

        tw = cs_t[t_hi] - cs_t[tlo]
        tcnt = np.maximum(1.0, (t_hi - tlo).astype(np.float64))
        tfr = np.maximum(1.0, tw[:, 0])
        txm = tw[:, 4] / tfr; tym = tw[:, 5] / tfr; tzm = tw[:, 6] / tfr
        tjit = np.sqrt(
            np.maximum(0.0, tw[:, 7] / tfr - txm * txm) +
            np.maximum(0.0, tw[:, 8] / tfr - tym * tym) +
            np.maximum(0.0, tw[:, 9] / tfr - tzm * tzm)
        )

        return {
            "ne": pw[:, 0] / pcnt,
            "seat_ne": pw[:, 2] / pcnt,
            "log_spts": np.log1p(pw[:, 3] / pcnt),
            "seat_c": pw[:, 3] / ptot_reg,
            "front_c": pw[:, 4] / ptot_reg,
            "far_c": pw[:, 5] / ptot_reg,
            "seat_spr": sspr,
            "all_spr": aspr,
            "seat_py": sym,
            "tg_seat": tw[:, 1] / tcnt,
            "tg_front": tw[:, 2] / tcnt,
            "tg_far": tw[:, 3] / tcnt,
            "tg_ty": tym,
            "tg_jit": tjit,
            "tg_dop": tw[:, 10] / tfr,
            "seat_pts_sum": pw[:, 3],
        }

    w3 = win60(W60_S_MS, PRIOR_S)
    w10 = win60(W60_L_MS, PRIOR_L)

    X = np.column_stack([
        m_s[:, 0], m_s[:, 1], m_s[:, 2], m_s[:, 3], m_s[:, 4], m_s[:, 6], m_s[:, 7], m_s[:, 8],
        s_s[:, 0], s_s[:, 3], s_s[:, 6], s_s[:, 7],
        m_l[:, 0], m_l[:, 3], m_l[:, 4], m_l[:, 5], m_l[:, 6], m_l[:, 7], m_l[:, 8],
        s_l[:, 3], s_l[:, 6], s_l[:, 7], s_l[:, 8],
        r12_ma5_s10, r12_sr10, g23_sr10,
        w3["ne"], w3["seat_ne"], w3["log_spts"],
        w3["seat_c"], w3["front_c"], w3["far_c"],
        w3["seat_spr"], w3["all_spr"],
        w3["tg_seat"], w3["tg_front"], w3["tg_far"], w3["tg_ty"],
        w10["ne"], w10["seat_ne"], w10["log_spts"],
        w10["seat_c"], w10["front_c"], w10["far_c"],
        w10["seat_spr"], w10["seat_py"],
        w10["tg_seat"], w10["tg_front"], w10["tg_far"],
        w10["tg_ty"], w10["tg_jit"], w10["tg_dop"],
        m_s[:, 3] * w3["seat_c"],
        m_s[:, 3] * w3["tg_seat"],
        m_l[:, 6] * w10["seat_c"],
        m_l[:, 3] * w10["tg_seat"],
    ])
    assert X.shape[1] == len(FEATURE_NAMES)

    ys_eval = np.full(N, -1, dtype=np.int64)
    ys_train = np.full(N, -1, dtype=np.int64)
    seg_ids = np.full(N, -1, dtype=np.int64)
    for idx, (mts, _iso, kind) in enumerate(marks):
        end = marks[idx + 1][0] - eval_guard_ms if idx + 1 < len(marks) else int(d_ts[-1]) + 1
        m_ev = (d_ts >= mts + eval_guard_ms) & (d_ts < end)
        ys_eval[m_ev] = 1 if kind == "enter" else 0
        seg_ids[m_ev] = idx
        tr_start = mts + (eval_guard_ms if kind == "enter" else train_leave_guard_ms)
        m_tr = (d_ts >= tr_start) & (d_ts < end)
        ys_train[m_tr] = 1 if kind == "enter" else 0

    for ex0, ex1 in clean_cfg.get("exclude", []):
        ex_m = (d_ts >= ex0) & (d_ts < ex1)
        ys_eval[ex_m] = -1
        ys_train[ex_m] = -1
        seg_ids[ex_m] = -1

    ys_eval[:W24_S] = -1
    ys_train[:W24_S] = -1

    return {
        "name": sess_name, "dir": sess_dir, "d_ts": d_ts, "d_ms": d_ms, "d_cm": d_cm,
        "X": X, "ys_eval": ys_eval, "ys_train": ys_train, "seg_ids": seg_ids,
        "marks": marks, "w3": w3, "w10": w10,
    }


def balanced_weights(y, sess_ids, neg_mult=2.5):
    """按会话均衡 + 负类加权，避免单一大时长会话淹没新场景并压低空座误报。"""
    w = np.zeros(len(y), dtype=np.float64)
    uniq_s = sorted(set(sess_ids))
    for s in uniq_s:
        for c in (0, 1):
            m = (sess_ids == s) & (y == c)
            cnt = int(m.sum())
            if cnt > 0:
                mult = neg_mult if c == 0 else 1.0
                w[m] = mult / (len(uniq_s) * 2.0 * cnt)
    w *= len(y) / max(1e-9, float(w.sum()))
    return w


def _render_tree_node(tree, node_id, indent):
    sp = "  " * indent
    feat = int(tree.feature[node_id])
    if feat < 0:
        val = float(tree.value[node_id][0][0])
        return "%ss+=%.8f\n" % (sp, val)
    thr = float(tree.threshold[node_id])
    left = _render_tree_node(tree, int(tree.children_left[node_id]), indent + 1)
    right = _render_tree_node(tree, int(tree.children_right[node_id]), indent + 1)
    return (
        "%sif f[%d]<=%.8f:\n"
        "%s"
        "%selse:\n"
        "%s" % (sp, feat, thr, left, sp, right)
    )


def render_firmware_module(clf, session_names, seat_roi, metrics):
    init_score = float(np.asarray(clf._raw_predict_init(np.zeros((1, len(FEATURE_NAMES))))).ravel()[0])
    lr = float(clf.learning_rate)
    trees_src = []
    for est in clf.estimators_:
        tree = est[0].tree_
        trees_src.append(_render_tree_node(tree, 0, 1))
    trees_body = "".join(trees_src)

    created = time.strftime("%Y-%m-%d %H:%M:%S")
    sess_label = "+".join(session_names)
    model_name = "dual-v2-gbdt-d%d-n%d-%s" % (
        clf.max_depth, clf.n_estimators, time.strftime("%Y%m%d")
    )

    return '''"""自动生成：pc/train_dual.py（跨场景 V2，会话 %s，%s）。勿手改。

56 维跨场景双雷达无 EMA 特征（24G 无底噪双窗 1.5s/9.5s + 60G 无幽灵硬编码 3s/10s + 跨模态交互）
+ %d 棵 depth=%d GBDT（零依赖纯 MicroPython 推理，< 1 ms）。
评测摘要：%s
"""

import math
import time

MODEL_NAME = %r
CREATED = %r
SESSION = %r
DIMS = 56
W24_S = %d
W24_L = %d
W60_S_MS = %d
W60_L_MS = %d
PRIOR_S = %.1f
PRIOR_L = %.1f
THRESHOLD = 0.5
SEAT_ROI = %r

_INIT = %.8f
_LR = %.8f


def _med5(a, b, c, d, e):
    v = [a, b, c, d, e]
    v.sort()
    return v[2]


def _med16(L):
    v = sorted(L)
    return 0.5 * (v[7] + v[8])


def _med10(L):
    v = sorted(L)
    return 0.5 * (v[4] + v[5])


class DualFeats:
    """板端实时跨场景双雷达特征提取器：24G 1.5s/9.5s 双窗 + 60G 3s/10s 双窗。"""

    def __init__(self, w24_s=W24_S, w24_l=W24_L, w60_s_ms=W60_S_MS, w60_l_ms=W60_L_MS,
                 seat_roi=SEAT_ROI):
        self.w24_s = int(w24_s)
        self.w24_l = int(w24_l)
        self.w60_s_ms = int(w60_s_ms)
        self.w60_l_ms = int(w60_l_ms)
        self.sx0, self.sx1, self.sy0, self.sy1, self.sz0, self.sz1 = seat_roi

        # 24G 快速窗 (10 帧) 与 中时窗 (64 帧) 环形缓存
        self._r24_s = [[0.0] * 9 for _ in range(self.w24_s)]
        self._s24_s = [0.0] * 9
        self._q24_s = [0.0] * 9
        self._i24_s = 0

        self._r24_l = [[0.0] * 9 for _ in range(self.w24_l)]
        self._s24_l = [0.0] * 9
        self._q24_l = [0.0] * 9
        self._i24_l = 0

        # 5 帧因果平滑（提取 24G 低频呼吸漂移）
        self._ma5_r12 = [0.0] * 5
        self._ma5_g23 = [0.0] * 5
        self._ma5_r12_sum = 0.0
        self._ma5_g23_sum = 0.0
        self._i5 = 0

        self._ml_r12 = [0.0] * self.w24_l
        self._ml_g23 = [0.0] * self.w24_l
        self._ml_r12_s = 0.0
        self._ml_r12_q = 0.0
        self._ml_g23_s = 0.0
        self._ml_g23_q = 0.0

        self.count24 = 0
        self.last_cm = 0.0

        # 60G 3s & 10s 因果队列（共享同一紧凑标量元组，无拷贝）
        # p60: (ms, ne, k, seat_ne, n_seat, n_front, n_far, ax, ay, az, ax2, ay2, az2, sx, sy, sz, sx2, sy2, sz2)
        self._p60_s = []
        self._p60_s_sum = [0.0] * 18
        self._p60_l = []
        self._p60_l_sum = [0.0] * 18

        # t60: (ms, has_tg, any_seat, only_front, only_far, bx, by, bz, bx2, by2, bz2, max_dop)
        self._t60_s = []
        self._t60_s_sum = [0.0] * 11
        self._t60_l = []
        self._t60_l_sum = [0.0] * 11

        self.last_p60_ms = None
        self.last_t60_ms = None

    def ready(self):
        return self.count24 >= self.w24_s

    def has_60g(self, now_ms, max_age_ms=5000):
        if self.last_p60_ms is None and self.last_t60_ms is None:
            return False
        if self.last_p60_ms is not None and time.ticks_diff(now_ms, self.last_p60_ms) <= max_age_ms:
            return True
        if self.last_t60_ms is not None and time.ticks_diff(now_ms, self.last_t60_ms) <= max_age_ms:
            return True
        return False

    def push24(self, gates, cm, now_ms=None):
        L = [math.log(gates[k] + 1.0) for k in range(16)]
        med16 = _med16(L)
        bg = _med10(L[6:16])

        lmax = L[0]
        l2_sq = 0.0
        for k in range(16):
            v = L[k]
            if v > lmax:
                lmax = v
            d = v - med16
            if d > 0.0:
                l2_sq += d * d

        inv_loc = 0.0
        for k in range(16):
            a = L[0 if k < 2 else k - 2]
            b = L[0 if k < 1 else k - 1]
            c = L[k]
            d = L[15 if k + 1 > 15 else k + 1]
            e = L[15 if k + 2 > 15 else k + 2]
            ep = c - _med5(a, b, c, d, e)
            if ep > inv_loc:
                inv_loc = ep

        g12 = L[1] if L[1] > L[2] else L[2]
        r12 = g12 - bg
        r3 = L[3] - bg
        r4 = L[4] - bg
        g23 = g12 - L[3]

        ex0 = L[1] - bg if L[1] > bg else 0.0
        ex1 = L[2] - bg if L[2] > bg else 0.0
        ex2 = L[3] - bg if L[3] > bg else 0.0
        ex3 = L[4] - bg if L[4] > bg else 0.0
        ex4 = L[5] - bg if L[5] > bg else 0.0
        ex5 = L[6] - bg if L[6] > bg else 0.0
        ex6 = L[7] - bg if L[7] > bg else 0.0

        sum5 = ex0 + ex1 + ex2 + ex3 + ex4
        nfrac = (ex0 + ex1) / (sum5 if sum5 > 1e-6 else 1e-6)
        sum7 = sum5 + ex5 + ex6
        denom7 = sum7 if sum7 > 1e-6 else 1e-6
        ent7 = 0.0
        for ek in (ex0, ex1, ex2, ex3, ex4, ex5, ex6):
            pk = ek / denom7
            lp = pk if pk > 1e-9 else 1e-9
            ent7 -= pk * math.log(lp)

        cur = (lmax - med16, math.sqrt(l2_sq), inv_loc, r12, r3, r4, g23, nfrac, ent7)

        # 更新快速窗 (W24_S)
        old_s = self._r24_s[self._i24_s]
        ss = self._s24_s
        qs = self._q24_s
        for j in range(9):
            v = cur[j]
            ov = old_s[j]
            ss[j] += v - ov
            qs[j] += v * v - ov * ov
            old_s[j] = v
        self._i24_s = (self._i24_s + 1) %% self.w24_s

        # 更新中时窗 (W24_L)
        il = self._i24_l
        old_l = self._r24_l[il]
        sl = self._s24_l
        ql = self._q24_l
        for j in range(9):
            v = cur[j]
            ov = old_l[j]
            sl[j] += v - ov
            ql[j] += v * v - ov * ov
            old_l[j] = v

        # 更新 5 帧因果平滑及其 64 帧滑窗统计
        self.count24 += 1
        i5 = self._i5
        self._ma5_r12_sum += r12 - self._ma5_r12[i5]
        self._ma5_r12[i5] = r12
        self._ma5_g23_sum += g23 - self._ma5_g23[i5]
        self._ma5_g23[i5] = g23
        self._i5 = (i5 + 1) %% 5

        c5 = float(self.count24 if self.count24 < 5 else 5)
        m5_r12 = self._ma5_r12_sum / c5
        m5_g23 = self._ma5_g23_sum / c5

        om_r12 = self._ml_r12[il]
        self._ml_r12_s += m5_r12 - om_r12
        self._ml_r12_q += m5_r12 * m5_r12 - om_r12 * om_r12
        self._ml_r12[il] = m5_r12

        om_g23 = self._ml_g23[il]
        self._ml_g23_s += m5_g23 - om_g23
        self._ml_g23_q += m5_g23 * m5_g23 - om_g23 * om_g23
        self._ml_g23[il] = m5_g23

        self._i24_l = (il + 1) %% self.w24_l
        self.last_cm = float(cm)

    def _prune_q(self, q, s, n_dims, now_ms, w_ms):
        while q and time.ticks_diff(now_ms, q[0][0]) > w_ms:
            old = q.pop(0)
            for j in range(n_dims):
                s[j] -= old[j + 1]
        if not q:
            for j in range(n_dims):
                s[j] = 0.0

    def _prune_all(self, now_ms):
        self._prune_q(self._p60_s, self._p60_s_sum, 18, now_ms, self.w60_s_ms)
        self._prune_q(self._p60_l, self._p60_l_sum, 18, now_ms, self.w60_l_ms)
        self._prune_q(self._t60_s, self._t60_s_sum, 11, now_ms, self.w60_s_ms)
        self._prune_q(self._t60_l, self._t60_l_sum, 11, now_ms, self.w60_l_ms)

    def push60_cloud(self, pts, now_ms):
        self.last_p60_ms = now_ms
        k = len(pts) if pts else 0
        if k == 0:
            item = (now_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            ax = ay = az = ax2 = ay2 = az2 = 0.0
            sx = sy = sz = sx2 = sy2 = sz2 = 0.0
            n_seat = n_front = n_far = 0.0
            sx0, sx1, sy0, sy1, sz0, sz1 = self.sx0, self.sx1, self.sy0, self.sy1, self.sz0, self.sz1
            for pt in pts:
                x = float(pt[0])
                y = float(pt[1])
                z = float(pt[2])
                ax += x
                ay += y
                az += z
                ax2 += x * x
                ay2 += y * y
                az2 += z * z
                if sx0 <= x <= sx1 and sy0 <= y <= sy1 and sz0 <= z <= sz1:
                    n_seat += 1.0
                    sx += x
                    sy += y
                    sz += z
                    sx2 += x * x
                    sy2 += y * y
                    sz2 += z * z
                elif y < sy0:
                    n_front += 1.0
                elif y > sy1:
                    n_far += 1.0
            seat_ne = 1.0 if n_seat > 0.0 else 0.0
            item = (now_ms, 1.0, float(k), seat_ne, n_seat, n_front, n_far,
                    ax, ay, az, ax2, ay2, az2,
                    sx, sy, sz, sx2, sy2, sz2)
        self._p60_s.append(item)
        self._p60_l.append(item)
        ss = self._p60_s_sum
        sl = self._p60_l_sum
        for j in range(18):
            v = item[j + 1]
            ss[j] += v
            sl[j] += v
        self._prune_q(self._p60_s, ss, 18, now_ms, self.w60_s_ms)
        self._prune_q(self._p60_l, sl, 18, now_ms, self.w60_l_ms)

    def push60_target(self, tgs, now_ms):
        self.last_t60_ms = now_ms
        if not tgs:
            item = (now_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            sx0, sx1, sy0, sy1, sz0, sz1 = self.sx0, self.sx1, self.sy0, self.sy1, self.sz0, self.sz1
            any_seat = 0.0
            any_front = 0.0
            any_far = 0.0
            max_dop = 0.0
            bx = float(tgs[0][0])
            by = float(tgs[0][1])
            bz = float(tgs[0][2])
            for g in tgs:
                gx, gy, gz = float(g[0]), float(g[1]), float(g[2])
                if sx0 <= gx <= sx1 and sy0 <= gy <= sy1 and sz0 <= gz <= sz1:
                    if any_seat == 0.0:
                        bx, by, bz = gx, gy, gz
                    any_seat = 1.0
                elif gy < sy0:
                    any_front = 1.0
                elif gy > sy1:
                    any_far = 1.0
                d = abs(float(g[3]))
                if d > max_dop:
                    max_dop = d
            only_front = 1.0 if (any_seat == 0.0 and any_front > 0.0) else 0.0
            only_far = 1.0 if (any_seat == 0.0 and any_far > 0.0) else 0.0
            item = (now_ms, 1.0, any_seat, only_front, only_far,
                    bx, by, bz, bx * bx, by * by, bz * bz, max_dop)
        self._t60_s.append(item)
        self._t60_l.append(item)
        ss = self._t60_s_sum
        sl = self._t60_l_sum
        for j in range(11):
            v = item[j + 1]
            ss[j] += v
            sl[j] += v
        self._prune_q(self._t60_s, ss, 11, now_ms, self.w60_s_ms)
        self._prune_q(self._t60_l, sl, 11, now_ms, self.w60_l_ms)

    def seat_present(self, now_ms):
        """60G 环境无关座位存在判定（radar-02 上报用，结合 Seat-ROI + 体积展宽/抖动抑制静态干扰）。"""
        self._prune_all(now_ms)
        t_cnt = len(self._t60_s)
        p_cnt = len(self._p60_s)
        if t_cnt == 0 and p_cnt == 0:
            return None
        tg_seat_3 = (self._t60_s_sum[1] / t_cnt) if t_cnt > 0 else 0.0
        ps = self._p60_s_sum
        seat_c_3 = ps[3] / (ps[1] + PRIOR_S)

        # 10s 空间展宽与目标微动抖动（过滤旧桌面静态幽灵与纯静态笔记本）
        pl = self._p60_l_sum
        spt = pl[3] if pl[3] > 1.0 else 1.0
        sxm = pl[12] / spt
        sym = pl[13] / spt
        szm = pl[14] / spt
        vx = pl[15] / spt - sxm * sxm
        vy = pl[16] / spt - sym * sym
        vz = pl[17] / spt - szm * szm
        spr_10 = math.sqrt((vx if vx > 0.0 else 0.0) + (vy if vy > 0.0 else 0.0) + (vz if vz > 0.0 else 0.0))

        tl = self._t60_l_sum
        tfr = tl[0] if tl[0] > 1.0 else 1.0
        txm = tl[4] / tfr
        tym = tl[5] / tfr
        tzm = tl[6] / tfr
        tvx = tl[7] / tfr - txm * txm
        tvy = tl[8] / tfr - tym * tym
        tvz = tl[9] / tfr - tzm * tzm
        jit_10 = math.sqrt((tvx if tvx > 0.0 else 0.0) + (tvy if tvy > 0.0 else 0.0) + (tvz if tvz > 0.0 else 0.0))

        alive = (spr_10 >= 0.20) or (jit_10 >= 0.08)
        return (tg_seat_3 >= 0.45 and alive) or (seat_c_3 >= 0.35 and ps[3] >= 8.0 and spr_10 >= 0.20)

    def _win60_stats(self, ps, p_cnt_raw, ts, t_cnt_raw, prior_k):
        pcnt = float(p_cnt_raw or 1)
        ptot = ps[1] if ps[1] > 1.0 else 1.0
        ptot_reg = ps[1] + prior_k
        sptot = ps[3] if ps[3] > 1.0 else 1.0

        axm = ps[6] / ptot
        aym = ps[7] / ptot
        azm = ps[8] / ptot
        avx = ps[9] / ptot - axm * axm
        avy = ps[10] / ptot - aym * aym
        avz = ps[11] / ptot - azm * azm
        aspr = math.sqrt((avx if avx > 0.0 else 0.0) + (avy if avy > 0.0 else 0.0) + (avz if avz > 0.0 else 0.0))

        sxm = ps[12] / sptot
        sym = ps[13] / sptot
        szm = ps[14] / sptot
        svx = ps[15] / sptot - sxm * sxm
        svy = ps[16] / sptot - sym * sym
        svz = ps[17] / sptot - szm * szm
        sspr = math.sqrt((svx if svx > 0.0 else 0.0) + (svy if svy > 0.0 else 0.0) + (svz if svz > 0.0 else 0.0))

        tcnt = float(t_cnt_raw or 1)
        tfr = ts[0] if ts[0] > 1.0 else 1.0
        txm = ts[4] / tfr
        tym = ts[5] / tfr
        tzm = ts[6] / tfr
        tvx = ts[7] / tfr - txm * txm
        tvy = ts[8] / tfr - tym * tym
        tvz = ts[9] / tfr - tzm * tzm
        tjit = math.sqrt((tvx if tvx > 0.0 else 0.0) + (tvy if tvy > 0.0 else 0.0) + (tvz if tvz > 0.0 else 0.0))

        return (
            ps[0] / pcnt,
            ps[2] / pcnt,
            math.log(ps[3] / pcnt + 1.0),
            ps[3] / ptot_reg,
            ps[4] / ptot_reg,
            ps[5] / ptot_reg,
            sspr,
            aspr,
            sym,
            ts[1] / tcnt,
            ts[2] / tcnt,
            ts[3] / tcnt,
            tym,
            tjit,
            ts[10] / tfr,
        )

    def feats(self, now_ms):
        self._prune_all(now_ms)
        out = [0.0] * 56

        # 24G fast window (12)
        cs = float(self.count24 if self.count24 < self.w24_s else self.w24_s)
        if cs < 1.0:
            cs = 1.0
        ss = self._s24_s
        qs = self._q24_s
        ms = [ss[j] / cs for j in range(9)]
        out[0] = ms[0]
        out[1] = ms[1]
        out[2] = ms[2]
        out[3] = ms[3]
        out[4] = ms[4]
        out[5] = ms[6]
        out[6] = ms[7]
        out[7] = ms[8]
        for k, j in ((8, 0), (9, 3), (10, 6), (11, 7)):
            v = qs[j] / cs - ms[j] * ms[j]
            out[k] = math.sqrt(v) if v > 0.0 else 0.0

        # 24G medium window (14)
        cl = float(self.count24 if self.count24 < self.w24_l else self.w24_l)
        if cl < 1.0:
            cl = 1.0
        sl = self._s24_l
        ql = self._q24_l
        ml = [sl[j] / cl for j in range(9)]
        out[12] = ml[0]
        out[13] = ml[3]
        out[14] = ml[4]
        out[15] = ml[5]
        out[16] = ml[6]
        out[17] = ml[7]
        out[18] = ml[8]

        vr12 = ql[3] / cl - ml[3] * ml[3]
        vr12 = vr12 if vr12 > 0.0 else 0.0
        vg23 = ql[6] / cl - ml[6] * ml[6]
        vg23 = vg23 if vg23 > 0.0 else 0.0
        vnfr = ql[7] / cl - ml[7] * ml[7]
        vent = ql[8] / cl - ml[8] * ml[8]
        out[19] = math.sqrt(vr12)
        out[20] = math.sqrt(vg23)
        out[21] = math.sqrt(vnfr) if vnfr > 0.0 else 0.0
        out[22] = math.sqrt(vent) if vent > 0.0 else 0.0

        mr12_5 = self._ml_r12_s / cl
        v5_r12 = self._ml_r12_q / cl - mr12_5 * mr12_5
        v5_r12 = v5_r12 if v5_r12 > 0.0 else 0.0
        mg23_5 = self._ml_g23_s / cl
        v5_g23 = self._ml_g23_q / cl - mg23_5 * mg23_5
        v5_g23 = v5_g23 if v5_g23 > 0.0 else 0.0

        out[23] = math.sqrt(v5_r12)
        out[24] = v5_r12 / (vr12 if vr12 > 1e-4 else 1e-4)
        out[25] = v5_g23 / (vg23 if vg23 > 1e-4 else 1e-4)

        # 60G 3s fast window (12)
        w3 = self._win60_stats(self._p60_s_sum, len(self._p60_s),
                               self._t60_s_sum, len(self._t60_s), PRIOR_S)
        out[26] = w3[0]
        out[27] = w3[1]
        out[28] = w3[2]
        out[29] = w3[3]
        out[30] = w3[4]
        out[31] = w3[5]
        out[32] = w3[6]
        out[33] = w3[7]
        out[34] = w3[9]
        out[35] = w3[10]
        out[36] = w3[11]
        out[37] = w3[12]

        # 60G 10s sustained window (14)
        w10 = self._win60_stats(self._p60_l_sum, len(self._p60_l),
                                self._t60_l_sum, len(self._t60_l), PRIOR_L)
        out[38] = w10[0]
        out[39] = w10[1]
        out[40] = w10[2]
        out[41] = w10[3]
        out[42] = w10[4]
        out[43] = w10[5]
        out[44] = w10[6]
        out[45] = w10[8]
        out[46] = w10[9]
        out[47] = w10[10]
        out[48] = w10[11]
        out[49] = w10[12]
        out[50] = w10[13]
        out[51] = w10[14]

        # Cross-modal fusion (4)
        out[52] = ms[3] * w3[3]
        out[53] = ms[3] * w3[9]
        out[54] = ml[6] * w10[3]
        out[55] = ml[3] * w10[9]
        return out


def prob(f):
  s = 0.0
%s  z = _INIT + _LR * s
  if z >= 0.0:
    return 1.0 / (1.0 + math.exp(-z))
  ez = math.exp(z)
  return ez / (1.0 + ez)
''' % (
        sess_label, created, clf.n_estimators, clf.max_depth, metrics,
        model_name, created, sess_label, W24_S, W24_L, W60_S_MS, W60_L_MS,
        PRIOR_S, PRIOR_L, seat_roi,
        init_score, lr, trees_body,
    )


def verify_parity(module_path, sess_list, clf, max_check_per_sess=1000):
    """用 CPython 导入生成的 firmware/dual_model.py 逐帧重放各会话 raw.jsonl，校验与训练特征及 sklearn 概率严格一致。"""
    if not hasattr(time, "ticks_diff"):
        time.ticks_diff = lambda a, b: a - b  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("dual_model_chk", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    total_checked = 0
    max_f_diff = 0.0
    max_p_diff = 0.0
    t_infer_sum = 0.0
    seat_stats = {}

    for s in sess_list:
        df = mod.DualFeats()
        jsonl_path = os.path.join(s["dir"], "raw.jsonl")
        cap_ms = SESSION_CLEAN.get(s["name"], {}).get("cap_ms")
        X_batch = s["X"]
        ys_eval = s["ys_eval"]
        d_idx = 0
        checked = 0
        sp_pos_hit = sp_pos_tot = sp_neg_hit = sp_neg_tot = 0

        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                ts = int(row["ts"])
                if cap_ms is not None and ts > cap_ms:
                    break
                ev = row.get("ev") or {}
                t = ev.get("t")
                bms = int(ev.get("ms", ts))
                if t == "p60":
                    df.push60_cloud(ev.get("pc") or [], bms)
                elif t == "t60":
                    df.push60_target(ev.get("tg") or [], bms)
                elif t == "d":
                    g = ev.get("g")
                    if g and len(g) >= GATES:
                        df.push24(g[:GATES], int(ev.get("cm", 0)), bms)
                        if df.ready() and d_idx < len(X_batch):
                            if checked < max_check_per_sess:
                                t0 = time.perf_counter()
                                f_fw_l = df.feats(bms)
                                p_fw = float(mod.prob(f_fw_l))
                                t_infer_sum += (time.perf_counter() - t0)
                                f_fw = np.array(f_fw_l, dtype=np.float64)
                                f_sk = X_batch[d_idx]
                                fd = float(np.max(np.abs(f_fw - f_sk)))
                                if fd > max_f_diff:
                                    max_f_diff = fd
                                p_sk = float(clf.predict_proba(f_sk.reshape(1, -1))[0, 1])
                                pd = abs(p_fw - p_sk)
                                if pd > max_p_diff:
                                    max_p_diff = pd
                                checked += 1
                                total_checked += 1
                            if ys_eval[d_idx] >= 0:
                                sp = df.seat_present(bms)
                                if sp is not None:
                                    if ys_eval[d_idx] == 1:
                                        sp_pos_tot += 1
                                        if sp:
                                            sp_pos_hit += 1
                                    else:
                                        sp_neg_tot += 1
                                        if sp:
                                            sp_neg_hit += 1
                        d_idx += 1
        seat_stats[s["name"]] = (
            100.0 * sp_pos_hit / max(1, sp_pos_tot),
            100.0 * sp_neg_hit / max(1, sp_neg_tot),
        )
    avg_infer_ms = (t_infer_sum / max(1, total_checked)) * 1000.0
    return total_checked, max_f_diff, max_p_diff, avg_infer_ms, seat_stats


def _load_fw_tracker(root):
    ev_path = os.path.join(root, "firmware", "events.py")
    spec = importlib.util.spec_from_file_location("fw_events_sim", ev_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Tracker


def simulate_tracker(TrackerCls, probs, d_ms, d_cm):
    trk = TrackerCls()
    states = np.full(len(probs), -1, dtype=np.int64)
    events = []
    for i, (p, ms, cm) in enumerate(zip(probs, d_ms, d_cm)):
        ev = trk.update(float(p), int(cm), int(ms))
        if ev is not None:
            events.append((i, int(ms), ev["ev"], ev["p"]))
        states[i] = 1 if trk.state == "present" else (0 if trk.state == "absent" else -1)
    return states, events


def report_subscenarios(sess_map, prob_map, TrackerCls, title):
    print("\n--- %s ---" % title)
    subdefs = [
        ("旧桌面-正常就座1",    "20261217-171152-live", 1797498960438, 1797500087422, 1),
        ("旧桌面-无人+背景",    "20261217-171152-live", 1797500097422, 1797501288868, 0),
        ("旧桌面-静坐/就座2",   "20261217-171152-live", 1797501298868, 1797501566945, 1),
        ("旧桌面-静态幽灵空座", "20261217-171152-live", 1797501576945, 1797506250816, 0),
        ("旧桌面-后仰/就座3",   "20261217-171152-live", 1797506260816, 1797507700000, 1),
        ("图书馆-正常就座1",    "20261218-173816-live", 1797587152576, 1797587463588, 1),
        ("图书馆-故意一动不动", "20261218-173816-live", 1797587473588, 1797587594430, 1),
        ("图书馆-趴着休息",     "20261218-173816-live", 1797587604430, 1797587807051, 1),
        ("图书馆-无人+背景",    "20261218-173816-live", 1797587817051, 1797587965488, 0),
        ("图书馆-正常就座2(净)", "20261218-173816-live", 1797587975488, 1797588145000, 1),
        ("图书馆-纯无人",       "20261218-173816-live", 1797588266339, 1797588546209, 0),
        ("图书馆-笔记本遮挡人", "20261218-180953-live", 1797588616958, 1797588711876, 1),
        ("图书馆-只有笔记本空", "20261218-180953-live", 1797588721876, 1797589183717, 0),
        ("图书馆-放本回座",     "20261218-180953-live", 1797589193717, 1797589795000, 1),
    ]
    trk_map = {}
    for sn, p in prob_map.items():
        if p is not None and sn in sess_map:
            trk_map[sn], _ = simulate_tracker(TrackerCls, p, sess_map[sn]["d_ms"], sess_map[sn]["d_cm"])

    for label, sn, t0, t1, y in subdefs:
        if sn not in prob_map or prob_map[sn] is None:
            continue
        d = sess_map[sn]
        p = prob_map[sn]
        m = (d["d_ts"] >= t0) & (d["d_ts"] < t1) & (d["ys_eval"] == y)
        if m.sum() == 0:
            continue
        pm = p[m]
        st = trk_map[sn]
        if y == 1:
            rec_f = (pm >= 0.5).mean() * 100.0
            rec_t = (st[m] == 1).mean() * 100.0
            print("  %-18s [POS n=%5d] frame_Rec=%6.2f%%  p_med=%.3f  trk_Rec=%6.2f%%" % (
                label, int(m.sum()), rec_f, float(np.median(pm)), rec_t
            ))
        else:
            far_f = (pm >= 0.5).mean() * 100.0
            m_ss = (d["d_ts"] >= t0 + 32000) & (d["d_ts"] < t1) & (d["ys_eval"] == y)
            far_t = (st[m_ss] == 1).mean() * 100.0 if m_ss.sum() else 0.0
            print("  %-18s [NEG n=%5d] frame_FAR=%6.2f%%  p_med=%.3f  trk_FAR(ss)=%6.2f%%" % (
                label, int(m.sum()), far_f, float(np.median(pm)), far_t
            ))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="训练并导出 R7 跨场景 V2 双雷达板端 GBDT 模型")
    ap.add_argument("--sessions", nargs="+", default=None,
                    help="会话目录列表（默认加载全部 3 段标注会话）")
    ap.add_argument("--out", default=os.path.join(root, "firmware", "dual_model.py"))
    ap.add_argument("--trees", type=int, default=35)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.12)
    ap.add_argument("--neg-weight", type=float, default=2.5)
    ap.add_argument("--min-leaf", type=int, default=40)
    args = ap.parse_args()

    if args.sessions:
        sess_dirs = args.sessions
    else:
        sess_dirs = [os.path.join(root, "pc", "sessions", s) for s in DEFAULT_SESSIONS]

    sess_list = []
    for sd in sess_dirs:
        print("加载会话：%s" % sd)
        s = load_session(sd, DEFAULT_SEAT_ROI)
        v_ev = s["ys_eval"] >= 0
        v_tr = s["ys_train"] >= 0
        print("  总 24G 帧=%d | 评测有效=%d(人=%d,空=%d) | 训练净帧=%d" % (
            len(s["d_ts"]), int(v_ev.sum()),
            int((s["ys_eval"] == 1).sum()), int((s["ys_eval"] == 0).sum()),
            int(v_tr.sum()),
        ))
        sess_list.append(s)

    sess_map = {s["name"]: s for s in sess_list}
    TrackerCls = _load_fw_tracker(root)

    def fit_gbdt(X_tr, y_tr, sw):
        clf = GradientBoostingClassifier(
            n_estimators=args.trees, max_depth=args.depth, learning_rate=args.lr,
            subsample=0.6, min_samples_leaf=args.min_leaf, random_state=42,
        )
        clf.fit(X_tr, y_tr, sample_weight=sw)
        return clf

    # 1. 跨场景 LOSO 验证（旧桌面 <-> 图书馆）
    if ("20261217-171152-live" in sess_map and
            "20261218-173816-live" in sess_map and
            "20261218-180953-live" in sess_map):
        s1 = sess_map["20261217-171152-live"]
        s2 = sess_map["20261218-173816-live"]
        s3 = sess_map["20261218-180953-live"]

        # LOSO-1: 旧桌面 -> 图书馆
        t1 = s1["ys_train"] >= 0
        X1_tr, y1_tr = s1["X"][t1][::2], s1["ys_train"][t1][::2]
        clf_l1 = fit_gbdt(X1_tr, y1_tr, balanced_weights(y1_tr, np.zeros(len(y1_tr), int), args.neg_weight))
        p_s2_l1 = clf_l1.predict_proba(s2["X"])[:, 1]
        p_s3_l1 = clf_l1.predict_proba(s3["X"])[:, 1]
        v2, v3 = s2["ys_eval"] >= 0, s3["ys_eval"] >= 0
        y_lib = np.concatenate([s2["ys_eval"][v2], s3["ys_eval"][v3]])
        p_lib = np.concatenate([p_s2_l1[v2], p_s3_l1[v3]])
        print("\n=== LOSO-1（旧桌面训 -> 图书馆测）Acc=%.2f%% Rec=%.2f%% FAR=%.2f%% AUC=%.4f ===" % (
            accuracy_score(y_lib, p_lib >= 0.5) * 100,
            recall_score(y_lib, p_lib >= 0.5) * 100,
            (p_lib[y_lib == 0] >= 0.5).mean() * 100,
            roc_auc_score(y_lib, p_lib),
        ))
        report_subscenarios(sess_map, {s2["name"]: p_s2_l1, s3["name"]: p_s3_l1},
                            TrackerCls, "LOSO-1 子场景明细")

        # LOSO-2: 图书馆 -> 旧桌面
        t2, t3 = s2["ys_train"] >= 0, s3["ys_train"] >= 0
        X_l2 = np.vstack([s2["X"][t2], s3["X"][t3]])
        y_l2 = np.concatenate([s2["ys_train"][t2], s3["ys_train"][t3]])
        sid_l2 = np.concatenate([np.full(int(t2.sum()), 2), np.full(int(t3.sum()), 3)])
        clf_l2 = fit_gbdt(X_l2, y_l2, balanced_weights(y_l2, sid_l2, args.neg_weight))
        p_s1_l2 = clf_l2.predict_proba(s1["X"])[:, 1]
        v1 = s1["ys_eval"] >= 0
        y_s1 = s1["ys_eval"][v1]
        print("\n=== LOSO-2（图书馆训 -> 旧桌面测）Acc=%.2f%% Rec=%.2f%% FAR=%.2f%% AUC=%.4f ===" % (
            accuracy_score(y_s1, p_s1_l2[v1] >= 0.5) * 100,
            recall_score(y_s1, p_s1_l2[v1] >= 0.5) * 100,
            (p_s1_l2[v1][y_s1 == 0] >= 0.5).mean() * 100,
            roc_auc_score(y_s1, p_s1_l2[v1]),
        ))
        report_subscenarios(sess_map, {s1["name"]: p_s1_l2},
                            TrackerCls, "LOSO-2 子场景明细")

    # 2. 全量 3 会话联合 5 折 30 s 时间块分组 CV
    X_ev_all, y_ev_all, blk_all, sid_all, is_tr_all, meta = [], [], [], [], [], []
    blk_off = 0
    for si, s in enumerate(sess_list):
        v = np.where(s["ys_eval"] >= 0)[0]
        X_ev_all.append(s["X"][v])
        y_ev_all.append(s["ys_eval"][v])
        is_tr_all.append(s["ys_train"][v] >= 0)
        blks = (s["d_ts"][v] - s["d_ts"][v[0]]) // 30000 + blk_off
        blk_off = int(blks.max()) + 10
        blk_all.append(blks)
        sid_all.append(np.full(len(v), si, dtype=int))
        meta.append((s["name"], v))

    X_ev_all = np.vstack(X_ev_all)
    y_ev_all = np.concatenate(y_ev_all)
    blk_all = np.concatenate(blk_all)
    sid_all = np.concatenate(sid_all)
    is_tr_all = np.concatenate(is_tr_all)
    oof = np.zeros(len(y_ev_all))

    for tr, te in StratifiedGroupKFold(n_splits=5).split(X_ev_all, y_ev_all, blk_all):
        tr_clean = tr[is_tr_all[tr]]
        clf_cv = fit_gbdt(
            X_ev_all[tr_clean], y_ev_all[tr_clean],
            balanced_weights(y_ev_all[tr_clean], sid_all[tr_clean], args.neg_weight),
        )
        oof[te] = clf_cv.predict_proba(X_ev_all[te])[:, 1]

    cv_acc = accuracy_score(y_ev_all, oof >= 0.5)
    cv_rec = recall_score(y_ev_all, oof >= 0.5)
    cv_far = (oof[y_ev_all == 0] >= 0.5).mean()
    cv_auc = roc_auc_score(y_ev_all, oof)
    metrics_str = "3sess-5fold-30sCV Acc=%.2f%% Rec=%.2f%% FAR=%.2f%% AUC=%.4f" % (
        cv_acc * 100, cv_rec * 100, cv_far * 100, cv_auc
    )
    print("\n=== 联合分组 CV：%s ===" % metrics_str)

    oof_map = {}
    pos = 0
    for sn, v in meta:
        fp = np.full(len(sess_map[sn]["ys_eval"]), np.nan)
        fp[v] = oof[pos:pos + len(v)]
        last = 0.0
        for i in range(len(fp)):
            if np.isnan(fp[i]):
                fp[i] = last
            else:
                last = fp[i]
        oof_map[sn] = fp
        pos += len(v)
    report_subscenarios(sess_map, oof_map, TrackerCls, "联合 5 折 OOF 子场景明细（含新版抗抖动 Tracker）")

    # 3. 全量 3 会话联合拟合（会话均衡 + 负类加权）
    X_tr_l, y_tr_l, sid_tr_l = [], [], []
    for si, s in enumerate(sess_list):
        m_tr = s["ys_train"] >= 0
        X_tr_l.append(s["X"][m_tr])
        y_tr_l.append(s["ys_train"][m_tr])
        sid_tr_l.append(np.full(int(m_tr.sum()), si, dtype=int))
    X_tr = np.vstack(X_tr_l)
    y_tr = np.concatenate(y_tr_l)
    sid_tr = np.concatenate(sid_tr_l)
    sw_tr = balanced_weights(y_tr, sid_tr, args.neg_weight)
    clf = fit_gbdt(X_tr, y_tr, sw_tr)

    tr_p = clf.predict_proba(X_ev_all)[:, 1]
    print("\n全量拟合（在评测集上）：Acc=%.2f%% Rec=%.2f%% FAR=%.2f%%" % (
        accuracy_score(y_ev_all, tr_p >= 0.5) * 100,
        recall_score(y_ev_all, tr_p >= 0.5) * 100,
        (tr_p[y_ev_all == 0] >= 0.5).mean() * 100,
    ))
    top_imp = sorted(zip(FEATURE_NAMES, clf.feature_importances_), key=lambda x: -x[1])[:12]
    print("Top-12 特征重要度：", [(n, round(float(v), 4)) for n, v in top_imp])

    # 测量入座响应延迟（使用最终模型在完整流上跑新版 Tracker）
    print("\n--- 入座响应延迟（mark enter -> Tracker present）---")
    for s in sess_list:
        p_full = clf.predict_proba(s["X"])[:, 1]
        _, evs = simulate_tracker(TrackerCls, p_full, s["d_ms"], s["d_cm"])
        for mts, iso, kind in s["marks"]:
            if kind != "enter":
                continue
            # 找到 mts 时刻后的第一帧 p>=0.5 与第一个 present 事件
            after_idx = np.where(s["d_ts"] >= mts)[0]
            if len(after_idx) == 0:
                continue
            t0_ms = int(s["d_ms"][after_idx[0]])
            p_hit = [int(s["d_ms"][i]) - t0_ms for i in after_idx[:120] if p_full[i] >= 0.5]
            p_lat = (p_hit[0] / 1000.0) if p_hit else -1.0
            ev_hit = [ems - t0_ms for _, ems, ek, _ in evs if ek == "present" and 0 <= ems - t0_ms <= 20000]
            ev_lat = (ev_hit[0] / 1000.0) if ev_hit else -1.0
            print("  %s enter@%s: p>=0.5 延迟=%.2fs, Tracker present 延迟=%.2fs" % (
                s["name"], iso[11:19], p_lat, ev_lat
            ))

    # 4. 导出 firmware/dual_model.py
    src = render_firmware_module(
        clf, [s["name"] for s in sess_list], DEFAULT_SEAT_ROI, metrics_str,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(src)
    size_bytes = len(src.encode("utf-8"))
    print("\n已导出 %s（%d 字节 = %.2f KB）" % (args.out, size_bytes, size_bytes / 1024.0))

    # 5. 端侧/桌面一致性严格校验 + seat_present 统计
    checked, max_f_diff, max_p_diff, avg_ms, seat_stats = verify_parity(args.out, sess_list, clf)
    print("一致性自检（%d 帧，覆盖全部 %d 会话）：max_feat_diff=%.2e, max_prob_diff=%.2e, CPython单帧=%.3f ms" % (
        checked, len(sess_list), max_f_diff, max_p_diff, avg_ms
    ))
    print("seat_present()（60G radar-02）评测：")
    for sn, (rec, far) in seat_stats.items():
        print("  %s: Rec=%.2f%%  FAR=%.2f%%" % (sn, rec, far))
    if max_f_diff > 1e-5 or max_p_diff > 1e-6:
        raise SystemExit("一致性校验失败！max_feat_diff=%.2e, max_prob_diff=%.2e" % (max_f_diff, max_p_diff))
    print("一致性自检通过！")


if __name__ == "__main__":
    main()
