"""自动生成：pc/train_dual.py（跨场景 V2，会话 20261217-171152-live+20261218-173816-live+20261218-180953-live，2026-12-18 19:03:18）。勿手改。

56 维跨场景双雷达无 EMA 特征（24G 无底噪双窗 1.5s/9.5s + 60G 无幽灵硬编码 3s/10s + 跨模态交互）
+ 35 棵 depth=3 GBDT（零依赖纯 MicroPython 推理，< 1 ms）。
评测摘要：3sess-5fold-30sCV Acc=98.13% Rec=96.01% FAR=0.47% AUC=0.9986
"""

import math
import time

MODEL_NAME = 'dual-v2-gbdt-d3-n35-20261218'
CREATED = '2026-12-18 19:03:18'
SESSION = '20261217-171152-live+20261218-173816-live+20261218-180953-live'
DIMS = 56
W24_S = 10
W24_L = 64
W60_S_MS = 3000
W60_L_MS = 10000
PRIOR_S = 12.0
PRIOR_L = 30.0
THRESHOLD = 0.5
SEAT_ROI = (-0.82, 0.55, 0.5, 1.05, -0.5, 0.55)

_INIT = -0.91629073
_LR = 0.12000000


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
        self._i24_s = (self._i24_s + 1) % self.w24_s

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
        self._i5 = (i5 + 1) % 5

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

        self._i24_l = (il + 1) % self.w24_l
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
  if f[54]<=0.31703603:
    if f[17]<=0.65855351:
      if f[12]<=1.46276516:
        s+=3.50000000
      else:
        s+=-1.17564826
    else:
      if f[42]<=0.68696970:
        s+=3.50000000
      else:
        s+=-1.40000000
  else:
    if f[47]<=0.99748743:
      if f[54]<=0.34444112:
        s+=2.75723033
      else:
        s+=3.49715123
    else:
      s+=-1.40000000
  if f[54]<=0.30911233:
    if f[17]<=0.65340549:
      if f[16]<=1.64810914:
        s+=-1.12237530
      else:
        s+=3.32442442
    else:
      if f[38]<=0.45929708:
        s+=2.68028296
      else:
        s+=-1.34254885
  else:
    if f[47]<=0.99238577:
      if f[55]<=0.34808214:
        s+=2.01046799
      else:
        s+=2.64626437
    else:
      if f[54]<=0.31668977:
        s+=-1.34695453
      else:
        s+=-1.33814153
  if f[54]<=0.30990782:
    if f[17]<=0.65285066:
      if f[12]<=1.46521461:
        s+=2.87944359
      else:
        s+=-1.06561074
    else:
      if f[40]<=0.62003425:
        s+=2.22362398
      else:
        s+=-1.29215757
  else:
    if f[42]<=0.65183094:
      if f[37]<=1.03074998:
        s+=2.19146404
      else:
        s+=1.16965344
    else:
      if f[54]<=0.31643808:
        s+=-1.29516463
      else:
        s+=-1.28797550
  if f[54]<=0.30842726:
    if f[17]<=0.64987513:
      if f[16]<=1.60344380:
        s+=-1.02564682
      else:
        s+=2.33758955
    else:
      if f[40]<=0.60953255:
        s+=1.97464455
      else:
        s+=-1.25517533
  else:
    if f[47]<=0.99748743:
      if f[16]<=1.12538582:
        s+=1.42318458
      else:
        s+=1.92667563
    else:
      if f[38]<=0.71645388:
        s+=-1.25963153
      else:
        s+=-1.24800505
  if f[54]<=0.31119838:
    if f[17]<=0.64644921:
      if f[12]<=1.44941640:
        s+=2.50458958
      else:
        s+=-0.96839976
    else:
      if f[38]<=0.45910032:
        s+=1.82984608
      else:
        s+=-1.24146299
  else:
    if f[47]<=0.99747476:
      if f[37]<=1.03074998:
        s+=1.72857268
      else:
        s+=0.73695105
    else:
      if f[54]<=0.32361096:
        s+=-1.21573787
      else:
        s+=-1.21240216
  if f[54]<=0.31482036:
    if f[16]<=1.57748371:
      if f[17]<=0.64031592:
        s+=-0.95690300
      else:
        s+=1.23129900
    else:
      if f[42]<=0.65904871:
        s+=2.24649569
      else:
        s+=-1.30084740
  else:
    if f[47]<=0.98743719:
      if f[37]<=1.03100002:
        s+=1.59213892
      else:
        s+=0.77043979
    else:
      if f[54]<=0.32653996:
        s+=-1.18769824
      else:
        s+=-1.18365459
  if f[54]<=0.30877401:
    if f[16]<=1.57448888:
      if f[21]<=0.21862652:
        s+=-0.93469043
      else:
        s+=1.40184166
    else:
      if f[38]<=0.50255994:
        s+=2.04166001
      else:
        s+=-1.25276864
  else:
    if f[47]<=0.99748743:
      if f[16]<=1.15361261:
        s+=1.15151927
      else:
        s+=1.49580629
    else:
      if f[38]<=0.71796086:
        s+=-1.16983177
      else:
        s+=-1.15999309
  if f[54]<=0.31475350:
    if f[17]<=0.63649315:
      if f[21]<=0.22410613:
        s+=-0.90772825
      else:
        s+=1.35657721
    else:
      if f[39]<=0.34760391:
        s+=1.81619548
      else:
        s+=-1.20093950
  else:
    if f[47]<=0.99747476:
      if f[37]<=1.03100002:
        s+=1.40233202
      else:
        s+=0.32385139
    else:
      if f[25]<=0.17475339:
        s+=-1.13879616
      else:
        s+=-1.14153030
  if f[54]<=0.30990782:
    if f[16]<=1.57314748:
      if f[12]<=1.44941640:
        s+=1.98083766
      else:
        s+=-0.82316426
    else:
      if f[47]<=0.91957071:
        s+=1.92602195
      else:
        s+=-0.91846888
  else:
    if f[47]<=0.99748743:
      if f[54]<=0.35516101:
        s+=0.86463499
      else:
        s+=1.34951070
    else:
      if f[54]<=0.31489161:
        s+=-1.12878863
      else:
        s+=-1.12182614
  if f[54]<=0.30465461:
    if f[16]<=1.54137874:
      if f[17]<=0.63649315:
        s+=-0.82865124
      else:
        s+=1.14677728
    else:
      if f[38]<=0.51374270:
        s+=1.93011240
      else:
        s+=-1.16178224
  else:
    if f[47]<=0.99747476:
      if f[55]<=0.29373728:
        s+=0.76416004
      else:
        s+=1.29936637
    else:
      if f[54]<=0.30876987:
        s+=-1.16336640
      else:
        s+=-1.10950879
  if f[54]<=0.34552290:
    if f[50]<=0.00000200:
      if f[14]<=0.99277174:
        s+=2.15159760
      else:
        s+=-0.47708725
    else:
      if f[17]<=0.65846023:
        s+=-0.87763263
      else:
        s+=1.25852439
  else:
    if f[37]<=1.03100002:
      if f[45]<=0.61653575:
        s+=0.58163584
      else:
        s+=1.25393549
    else:
      s+=0.41040902
  if f[55]<=0.39679478:
    if f[21]<=0.22235226:
      if f[16]<=1.50185668:
        s+=-0.87669487
      else:
        s+=0.77432394
    else:
      if f[38]<=0.03750000:
        s+=2.85466520
      else:
        s+=-0.96648326
  else:
    if f[16]<=1.17702162:
      if f[17]<=0.57113227:
        s+=-0.48895942
      else:
        s+=1.96777572
    else:
      if f[54]<=0.31377812:
        s+=2.12734640
      else:
        s+=1.21822635
  if f[54]<=0.33015618:
    if f[17]<=0.63502747:
      if f[21]<=0.21910908:
        s+=-0.76982669
      else:
        s+=1.05233688
    else:
      if f[38]<=0.48266648:
        s+=1.67507873
      else:
        s+=-1.14794328
  else:
    if f[42]<=0.61840189:
      if f[37]<=1.06619316:
        s+=1.17942799
      else:
        s+=1.39096728
    else:
      s+=-0.84454915
  if f[55]<=0.37525077:
    if f[50]<=0.00000200:
      if f[16]<=1.28167510:
        s+=-0.15054739
      else:
        s+=2.19438480
    else:
      if f[49]<=4.70036268:
        s+=-0.85143948
      else:
        s+=3.02096383
  else:
    if f[16]<=1.16815615:
      if f[41]<=0.28971104:
        s+=-0.62444244
      else:
        s+=1.24341583
    else:
      if f[43]<=0.55906108:
        s+=1.20386392
      else:
        s+=3.18264506
  if f[55]<=0.37659205:
    if f[21]<=0.21918461:
      if f[17]<=0.63608822:
        s+=-0.79203871
      else:
        s+=0.80374832
    else:
      if f[38]<=0.03750000:
        s+=2.36238743
      else:
        s+=-0.93479571
  else:
    if f[16]<=0.99696648:
      if f[41]<=0.28462222:
        s+=-1.02601211
      else:
        s+=1.27931018
    else:
      if f[46]<=0.17988764:
        s+=2.34056271
      else:
        s+=1.14212085
  if f[55]<=0.34658068:
    if f[49]<=4.73782015:
      if f[16]<=1.49472713:
        s+=-0.70940094
      else:
        s+=0.73002994
    else:
      s+=2.99497579
  else:
    if f[16]<=1.09567225:
      if f[41]<=0.28883944:
        s+=-0.71430712
      else:
        s+=1.23300334
    else:
      if f[48]<=0.27183215:
        s+=1.13063096
      else:
        s+=2.33133469
  if f[55]<=0.37525077:
    if f[38]<=0.07556723:
      if f[14]<=0.85080290:
        s+=1.71923226
      else:
        s+=-0.29443614
    else:
      if f[13]<=2.79660761:
        s+=-1.02025129
      else:
        s+=0.97635101
  else:
    if f[16]<=1.17702705:
      if f[17]<=0.61816135:
        s+=-0.33104003
      else:
        s+=2.98169272
    else:
      if f[43]<=0.52742121:
        s+=1.12406539
      else:
        s+=2.14555512
  if f[55]<=0.34992960:
    if f[50]<=0.00000200:
      if f[14]<=0.94133985:
        s+=1.76733556
      else:
        s+=-0.26768721
    else:
      if f[17]<=0.66140124:
        s+=-0.78767515
      else:
        s+=1.15851585
  else:
    if f[16]<=1.16692418:
      if f[17]<=0.56929591:
        s+=-0.46540472
      else:
        s+=1.76718806
    else:
      if f[54]<=0.31377812:
        s+=1.46471880
      else:
        s+=1.09417024
  if f[16]<=1.42635083:
    if f[17]<=0.62521812:
      if f[21]<=0.21079179:
        s+=-0.74064117
      else:
        s+=0.84612188
    else:
      if f[41]<=0.16155674:
        s+=3.01948391
      else:
        s+=0.65383417
  else:
    if f[42]<=0.64200297:
      if f[43]<=0.52629399:
        s+=1.19831325
      else:
        s+=2.96115708
    else:
      if f[17]<=0.63654262:
        s+=-1.06904083
      else:
        s+=-1.11464864
  if f[16]<=1.42634696:
    if f[17]<=0.62539127:
      if f[21]<=0.19982658:
        s+=-0.76020428
      else:
        s+=0.64333360
    else:
      if f[40]<=0.41922219:
        s+=2.48229786
      else:
        s+=0.35749763
  else:
    if f[42]<=0.64200297:
      if f[39]<=0.00748769:
        s+=1.93704301
      else:
        s+=1.08466767
    else:
      if f[17]<=0.63660643:
        s+=-1.06035443
      else:
        s+=-1.10048761
  if f[55]<=0.35033309:
    if f[49]<=4.32670331:
      if f[49]<=0.15549999:
        s+=0.70212358
      else:
        s+=-0.62089444
    else:
      if f[12]<=2.23844206:
        s+=2.35992633
      else:
        s+=1.32997381
  else:
    if f[16]<=0.96028486:
      if f[29]<=0.37057769:
        s+=-0.98521269
      else:
        s+=1.59206183
    else:
      if f[42]<=0.53327969:
        s+=1.08049915
      else:
        s+=-0.47108458
  if f[54]<=0.30209477:
    if f[50]<=0.00000200:
      if f[14]<=1.02433318:
        s+=1.39053052
      else:
        s+=-0.52426909
    else:
      if f[17]<=0.62598422:
        s+=-0.72828275
      else:
        s+=0.68564592
  else:
    if f[37]<=1.07188481:
      if f[37]<=0.97485715:
        s+=1.03114827
      else:
        s+=-1.32317365
    else:
      s+=1.65830184
  if f[46]<=0.13165774:
    if f[49]<=4.94749999:
      if f[38]<=0.08521357:
        s+=0.08386275
      else:
        s+=-0.96175457
    else:
      s+=1.96369484
  else:
    if f[49]<=0.95831269:
      if f[43]<=0.48836122:
        s+=0.91434862
      else:
        s+=2.21014848
    else:
      if f[2]<=2.19634151:
        s+=-0.94248493
      else:
        s+=1.75434473
  if f[16]<=1.30620563:
    if f[21]<=0.20245503:
      if f[41]<=0.30720843:
        s+=-0.82905773
      else:
        s+=1.01263067
    else:
      if f[38]<=0.04020202:
        s+=1.64976005
      else:
        s+=-0.98109195
  else:
    if f[42]<=0.64559972:
      if f[21]<=0.14978791:
        s+=1.00541432
      else:
        s+=2.12291545
    else:
      if f[17]<=0.63626754:
        s+=-1.04158349
      else:
        s+=-1.08314869
  if f[16]<=1.26437193:
    if f[21]<=0.20057002:
      if f[17]<=0.60624999:
        s+=-0.84174066
      else:
        s+=1.55083834
    else:
      if f[15]<=0.68875071:
        s+=-0.27978114
      else:
        s+=1.78825816
  else:
    if f[42]<=0.63760099:
      if f[21]<=0.14646436:
        s+=0.86219701
      else:
        s+=1.91222802
    else:
      if f[17]<=0.63645628:
        s+=-1.03683581
      else:
        s+=-1.07395196
  if f[16]<=1.32440311:
    if f[14]<=0.57214928:
      if f[24]<=0.53135836:
        s+=0.97780996
      else:
        s+=2.11479558
    else:
      if f[17]<=0.62482038:
        s+=-0.60821141
      else:
        s+=1.53654821
  else:
    if f[42]<=0.64243683:
      if f[43]<=0.52742121:
        s+=0.98851795
      else:
        s+=2.71235350
    else:
      if f[17]<=0.63652390:
        s+=-1.03261609
      else:
        s+=-1.06530956
  if f[55]<=0.58540162:
    if f[12]<=1.45319343:
      if f[14]<=0.72552764:
        s+=1.17253656
      else:
        s+=2.10159786
    else:
      if f[16]<=1.47928566:
        s+=-0.49196064
      else:
        s+=0.69585487
  else:
    if f[49]<=0.95545557:
      if f[12]<=2.12394691:
        s+=1.75176886
      else:
        s+=0.94063359
    else:
      if f[2]<=2.00330651:
        s+=-1.06261710
      else:
        s+=1.67798920
  if f[16]<=1.24389327:
    if f[21]<=0.21046032:
      if f[17]<=0.61883414:
        s+=-0.74311022
      else:
        s+=1.64334630
    else:
      if f[38]<=0.03750000:
        s+=1.54146970
      else:
        s+=-0.80146843
  else:
    if f[42]<=0.49241261:
      if f[47]<=0.99748743:
        s+=1.06631837
      else:
        s+=4.01105090
    else:
      if f[37]<=0.47922882:
        s+=-0.84250504
      else:
        s+=5.38812432
  if f[55]<=0.34992960:
    if f[49]<=4.94600010:
      if f[17]<=0.62578833:
        s+=-0.45177523
      else:
        s+=0.74902197
    else:
      s+=1.62403154
  else:
    if f[16]<=0.94894049:
      if f[29]<=0.37026025:
        s+=-0.99013642
      else:
        s+=1.39520430
    else:
      if f[12]<=2.09912217:
        s+=1.64208494
      else:
        s+=0.83429659
  if f[16]<=1.25259990:
    if f[14]<=0.96758389:
      if f[15]<=0.70011827:
        s+=-0.39895656
      else:
        s+=2.42305854
    else:
      if f[41]<=0.32749662:
        s+=-0.91713359
      else:
        s+=1.03667796
  else:
    if f[42]<=0.63803485:
      if f[21]<=0.14984472:
        s+=0.67994614
      else:
        s+=1.67523692
    else:
      if f[17]<=0.62597808:
        s+=-1.02338071
      else:
        s+=-1.04911279
  if f[55]<=0.03742575:
    if f[21]<=0.19960537:
      if f[16]<=1.49637020:
        s+=-0.66026317
      else:
        s+=0.53506889
    else:
      if f[15]<=0.90140575:
        s+=0.07558393
      else:
        s+=2.79061709
  else:
    if f[46]<=0.01524780:
      s+=5.59619711
    else:
      if f[17]<=0.56428704:
        s+=-0.04940548
      else:
        s+=1.03414611
  if f[16]<=1.23614007:
    if f[14]<=0.83356845:
      if f[24]<=0.49615605:
        s+=0.06455522
      else:
        s+=2.01993496
    else:
      if f[41]<=0.35570069:
        s+=-0.75901298
      else:
        s+=1.08445912
  else:
    if f[42]<=0.49195832:
      if f[47]<=0.99750000:
        s+=0.90669623
      else:
        s+=2.94421898
    else:
      if f[45]<=0.62750384:
        s+=-0.98813107
      else:
        s+=2.19553125
  if f[16]<=1.29815912:
    if f[14]<=0.59037450:
      if f[49]<=0.62150000:
        s+=0.31713918
      else:
        s+=1.53545825
    else:
      if f[55]<=1.34868294:
        s+=-0.58159937
      else:
        s+=0.94153211
  else:
    if f[30]<=0.63032156:
      if f[21]<=0.14621412:
        s+=0.47637366
      else:
        s+=1.61214404
    else:
      if f[51]<=0.14213564:
        s+=-0.99187295
      else:
        s+=1.79886965
  if f[16]<=1.31476134:
    if f[21]<=0.19928324:
      if f[55]<=1.34445697:
        s+=-0.71408819
      else:
        s+=0.90821544
    else:
      if f[38]<=0.03248831:
        s+=1.24339961
      else:
        s+=-0.71375970
  else:
    if f[43]<=0.52722809:
      if f[42]<=0.64559972:
        s+=0.69183514
      else:
        s+=-1.02266398
    else:
      if f[15]<=1.06092316:
        s+=1.16894971
      else:
        s+=6.58460383
  if f[34]<=0.01680791:
    if f[13]<=2.79015815:
      if f[12]<=1.45319343:
        s+=1.34570335
      else:
        s+=-0.33879495
    else:
      if f[25]<=0.15628011:
        s+=4.05354752
      else:
        s+=0.91849135
  else:
    if f[49]<=0.47409944:
      if f[54]<=0.31019104:
        s+=2.19329600
      else:
        s+=1.07221384
    else:
      if f[45]<=0.82007611:
        s+=0.82140967
      else:
        s+=-0.93813403
  z = _INIT + _LR * s
  if z >= 0.0:
    return 1.0 / (1.0 + math.exp(-z))
  ez = math.exp(z)
  return ez / (1.0 + ez)
