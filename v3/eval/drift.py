"""每画师画风漂移估计 (spec §4.3): 保持度曲线 r_a(Δt) 与 τ0.8 (保持度降到 0.8 所需年数)。CPU。

输入是每张图的特征和原发日 date_day; 输出 DriftFit (存成 drift_table.npz, time_kernel.sample_aux 直接读)。
1. 画师内预处理: 彩色图 >= MIN_COLOR 张只用彩色图, 否则全用并标 mono_flag (同 index_feats select; 给出 mono_flag
   时按它选); 同一天的图合成一个时间点 (merge_days)。
2. 基线 base_a = 该画师各时间点与 n_ref 个其他画师时间点的平均 cos。参考点在全体 (画师, 天) 时间点上不放回抽一次
   (种子固定), 每个画师去掉属于自己的参考点; 平均 cos = 画师点均值 · 参考点均值 (精确, 不建全对矩阵)。
3. 成对统计: 画师内时间点对 (都不同天), 只留角色标签与作品标签都不相交的对; 按 |Δt| 落进 GAP_EDGES 分桶
   (>= 30 年并入最后一桶), 每桶平均 cos m、方差 s² (ddof=1) 与对数 n。
4. 归一化: ref_a = 前两桶 (Δt < 0.5 年) 合并的平均 cos, d_a = ref_a - base_a, r_ab = (m_ab - base_a) / d_a;
   前两桶合计 < min_pairs 对或 d_a <= MIN_D 的画师 fallback (曲线 = 全体曲线)。
5. 全体曲线: R_b = 非 fallback 画师中 n_ab >= min_pairs 的 r_ab 的中位数; (0, 1) + MIDS 上递减等渗回归
   (权重 = 参与画师数) -> GRID。
6. 经验贝叶斯收缩: n_eff = min(n_ab, n_points_a), v_ab = s²_ab / (n_eff d_a²), τ²_b = max(var_a r - mean_a v, 1e-4),
   r̃ = w r + (1 - w) R_b, w = τ² / (τ² + v); 跨度内无对的桶 r̃ = R_b。
   裁定 R7: n_ab < min_pairs 的桶 s² 用该画师的合并组内方差 (各桶 ddof=1 方差按 n-1 加权; 否则 1 对的桶 s² = 0, w = 1)。
7. 画师曲线 (裁定 R6, 覆盖 brief 第 6-7 步的跨度外部分): b_s = 最后一个 n_ab > 0 的桶;
   (0, 1) + MIDS[:b_s+1] 上递减等渗回归 (权重 n_eff + 1, 跨度内的空桶取 R_b、权重 1) -> GRID;
   t > MIDS[b_s] 时 c(t) = c(MIDS[b_s]) · G(t) / G(MIDS[b_s]) (G = 全体曲线, G(MIDS[b_s]) == 0 时取 0), 即跨度外
   完全按全体曲线的形状外推 (spec §4.3); 最后裁到 [0, 1] -> 累计最小值。
   (0, 1) 锚点取无穷权重: 等价于不带锚点拟合后裁到 [0, 1] 再接上 (有界等渗回归 = 无界解截断), 所以曲线[0] 恒为 1。
8. τ: 曲线第一次 <= level 的网格点, 从未降到则为 GRID[-1] = 30 (与 time_kernel 的读法相同)。
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from v3.eval import featio
from v3.time_kernel import DAYS_PER_YEAR, GRID_STEP, _tau_at_level

GAP_EDGES = (0, .25, .5, 1, 2, 3, 4, 6, 10, 30)
_EDGES = np.asarray(GAP_EDGES, np.float64)
MIDS = (_EDGES[:-1] + _EDGES[1:]) / 2
N_BINS = len(MIDS)
GRID = np.arange(0, 30 + 1e-9, GRID_STEP)
MIN_COLOR = 20         # 同 index_feats select --min-color
MIN_D = 0.02           # d_a = ref_a - base_a 不超过它 -> fallback
TAU2_FLOOR = 1e-4
LEVEL = 0.8


@dataclass
class DriftFit:
    artists: np.ndarray       # [A] str (numpy unicode)
    grid: np.ndarray          # [G] 年
    curves: np.ndarray        # [A, G] float32
    global_curve: np.ndarray  # [G] float32
    tau: np.ndarray           # [A] level 0.8
    global_tau: float
    n_points: np.ndarray      # [A] 合并后的时间点数
    span_years: np.ndarray    # [A]
    mono_flag: np.ndarray     # [A] bool
    fallback: np.ndarray      # [A] bool
    raw: np.ndarray           # [A, B] 未收缩的 r_ab (无对或 fallback 为 NaN)
    n_pairs: np.ndarray       # [A, B] 内容控制后的对数

    def save(self, path) -> None:
        """npz (不含 object 数组, allow_pickle=False 可读); 已存在 / 符号链接时拒绝。"""
        p = featio.check_target(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        kw = {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}
        kw['artists'] = np.asarray(self.artists).astype(str)
        kw['gap_edges'] = _EDGES
        with open(p, 'wb') as fh:
            np.savez(fh, **kw)

    @classmethod
    def load(cls, path) -> 'DriftFit':
        with np.load(path, allow_pickle=False) as z:
            kw = {f.name: z[f.name] for f in fields(cls)}
        kw['global_tau'] = float(kw['global_tau'])
        return cls(**kw)

    def tau_at(self, level: float) -> np.ndarray:
        return _tau_at_level(self.grid, self.curves, level)


def _l2(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float32)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def _union(ids: np.ndarray, inv: np.ndarray, P: int) -> np.ndarray:
    """按组 (inv) 取标签 id 的并集 -> [P, w] (-1 补齐, w >= 原宽度)。"""
    ids = np.asarray(ids)
    k = ids.shape[1]
    g, v = np.repeat(inv, k), ids.ravel()
    m = v >= 0
    gv = np.unique(np.stack([g[m], v[m]], 1), axis=0) if m.any() else np.zeros((0, 2), np.int64)
    cnt = np.bincount(gv[:, 0], minlength=P)
    out = np.full((P, max(k, int(cnt.max(initial=0)))), -1, ids.dtype)
    out[gv[:, 0], np.arange(len(gv)) - np.repeat(np.cumsum(cnt) - cnt, cnt)] = gv[:, 1]
    return out


def merge_days(z, day, chars, copys):
    """单个画师: 同一 date_day 的特征 (先 L2 归一化) 取均值再归一化, 角色 / 作品标签取并集; 按天升序。"""
    z = _l2(z)
    pday, inv = np.unique(np.asarray(day), return_inverse=True)
    inv = inv.reshape(-1)
    P = len(pday)
    pz = np.zeros((P, z.shape[1]), np.float32)
    np.add.at(pz, inv, z)
    return _l2(pz), pday, _union(chars, inv, P), _union(copys, inv, P)


def _overlap(ids: np.ndarray) -> np.ndarray:
    """[P, k] 标签 id (-1 = 空) -> [P, P] 布尔: 两点有共同的有效标签。"""
    m = ids >= 0
    if not m.any():
        return np.zeros((len(ids), len(ids)), bool)
    _, col = np.unique(ids[m], return_inverse=True)
    inc = np.zeros((len(ids), col.max() + 1), np.float32)
    inc[np.nonzero(m)[0], col.reshape(-1)] = 1
    return (inc @ inc.T) > 0


def _pair_stats(pz, pday, pchars, pcopys):
    """内容控制后的每桶 (对数 n, cos 和, cos 平方和), float64 [B]。"""
    P = len(pz)
    iu, ju = np.triu_indices(P, 1)
    ok = ~(_overlap(pchars) | _overlap(pcopys))[iu, ju]
    iu, ju = iu[ok], ju[ok]
    cos = (pz @ pz.T)[iu, ju].astype(np.float64)
    gap = np.abs(pday[ju] - pday[iu]).astype(np.float64) / DAYS_PER_YEAR
    b = np.clip(np.searchsorted(_EDGES, gap, side='right') - 1, 0, N_BINS - 1)
    return (np.bincount(b, minlength=N_BINS).astype(np.float64), np.bincount(b, cos, N_BINS),
            np.bincount(b, cos * cos, N_BINS))


def _pava_dec(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """加权递减等渗回归 (pool adjacent violators)。"""
    val, wt, cnt = [], [], []
    for yi, wi in zip(y, w):
        val.append(float(yi))
        wt.append(float(wi))
        cnt.append(1)
        while len(val) > 1 and val[-2] < val[-1]:
            v, ww, c = val.pop(), wt.pop(), cnt.pop()
            val[-1] = (val[-1] * wt[-1] + v * ww) / (wt[-1] + ww)
            wt[-1] += ww
            cnt[-1] += c
    return np.repeat(val, cnt)


def _curve(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(0, 1) 锚点 + (x, y) 上递减等渗回归 -> GRID; 超过最后一个点取常数; 裁到 [0, 1]; 累计最小值。"""
    iso = np.clip(_pava_dec(y, w), 0.0, 1.0) if len(x) else np.zeros(0)
    c = np.clip(np.interp(GRID, np.concatenate([[0.0], x]), np.concatenate([[1.0], iso])), 0.0, 1.0)
    return np.minimum.accumulate(c).astype(np.float32)


def _artist_curve(y: np.ndarray, w: np.ndarray, b_s: int, gcurve: np.ndarray) -> np.ndarray:
    """裁定 R6: y / w 为 MIDS 上的 r̃ 与权重; 只在 MIDS[:b_s+1] 上做等渗回归, 跨度外按全体曲线 gcurve 的形状外推。"""
    iso = np.clip(_pava_dec(y[:b_s + 1], w[:b_s + 1]), 0.0, 1.0)
    t_s = MIDS[b_s]
    c = np.interp(GRID, np.concatenate([[0.0], MIDS[:b_s + 1]]), np.concatenate([[1.0], iso]))
    g = np.asarray(gcurve, np.float64)
    g_s = float(np.interp(t_s, GRID, g))
    beyond = GRID > t_s
    c[beyond] = iso[-1] * g[beyond] / g_s if g_s > 0 else 0.0
    return np.minimum.accumulate(np.clip(c, 0.0, 1.0)).astype(np.float32)


def _sample_refs(z, code, day, sel, n_ref, seed):
    """全体 (画师, 天) 时间点里不放回抽 min(n_ref, 总数) 个 -> (参考点向量 [R, D] float64, 所属画师 code [R])。"""
    rows = np.flatnonzero(sel)
    key = code[rows].astype(np.int64) * (1 << 32) + (day[rows].astype(np.int64) - int(day[rows].min()))
    ukey, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(ukey), min(n_ref, len(ukey)), replace=False))
    slot = np.full(len(ukey), -1, np.int64)
    slot[pick] = np.arange(len(pick))
    s = slot[inv]
    m = s >= 0
    vec = np.zeros((len(pick), z.shape[1]), np.float64)
    np.add.at(vec, s[m], _l2(z[rows[m]]))
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    return vec, (ukey[pick] >> 32).astype(np.int64)


def fit_drift(z, artists, day, medium, chars, copys, mono_flag=None, n_ref=2000, min_pairs=5, seed=0) -> DriftFit:
    """z [N, D] 特征 (任意 dtype, 内部按图 L2 归一化); artists [N]; day [N] 整数原发日; medium [N] ('color' 为彩色);
    chars / copys [N, k] 标签 id (timestrata.tag_ids, -1 补齐); mono_flag [N] (可选, 同画师内一致)。"""
    names, code = np.unique(np.asarray(artists).astype(str), return_inverse=True)
    code = code.reshape(-1)
    A, N = len(names), len(code)
    day = np.asarray(day).astype(np.int64)
    chars, copys = np.asarray(chars), np.asarray(copys)
    color = np.asarray(medium) == 'color'
    if mono_flag is None:
        mono_a = np.bincount(code, color, A) < MIN_COLOR
    else:
        mono_a = np.bincount(code, np.asarray(mono_flag, bool), A) > 0
    sel = color | mono_a[code]

    ref_vec, ref_code = _sample_refs(z, code, day, sel, n_ref, seed) if sel.any() else (np.zeros((0, 1)), np.zeros(0, int))
    ref_sum = ref_vec.sum(0)
    ro = np.argsort(ref_code, kind='stable')
    ref_vec, ref_code = ref_vec[ro], ref_code[ro]

    order = np.argsort(code, kind='stable')
    order = order[sel[order]]
    cuts = np.searchsorted(code[order], np.arange(A + 1))
    n_points, span, base = np.zeros(A, np.int64), np.zeros(A), np.full(A, np.nan)
    n, s1, s2 = np.zeros((A, N_BINS)), np.zeros((A, N_BINS)), np.zeros((A, N_BINS))
    for a in range(A):
        rows = order[cuts[a]:cuts[a + 1]]
        if len(rows) == 0:
            continue
        pz, pday, pc, pk = merge_days(z[rows], day[rows], chars[rows], copys[rows])
        n_points[a], span[a] = len(pz), (pday[-1] - pday[0]) / DAYS_PER_YEAR
        lo, hi = np.searchsorted(ref_code, [a, a + 1])
        n_other = len(ref_code) - (hi - lo)
        if n_other > 0:
            base[a] = float(pz.mean(0, dtype=np.float64) @ (ref_sum - ref_vec[lo:hi].sum(0))) / n_other
        if len(pz) >= 2:
            n[a], s1[a], s2[a] = _pair_stats(pz, pday, pc, pk)

    with np.errstate(invalid='ignore', divide='ignore'):
        m = s1 / n
        var = np.maximum(s2 - n * m * m, 0) / (n - 1)                  # ddof=1; n < 2 -> NaN / inf, 下面不用
        pooled = np.nansum(np.where(n >= 2, var * (n - 1), 0), 1) / np.where(n >= 2, n - 1, 0).sum(1)
        n01 = n[:, 0] + n[:, 1]
        d = (s1[:, 0] + s1[:, 1]) / n01 - base
        fallback = (n01 < min_pairs) | ~(d > MIN_D)                     # NaN (无参考 / 无近期对) 也 fallback
        has = (n > 0) & ~fallback[:, None]
        raw = np.where(has, (m - base[:, None]) / d[:, None], np.nan)
        good = has & (n >= min_pairs)
        cnt = good.sum(0)
        R = np.array([np.median(raw[good[:, b], b]) if cnt[b] else np.nan for b in range(N_BINS)])
        gcurve = _curve(MIDS[cnt > 0], R[cnt > 0], cnt[cnt > 0].astype(np.float64))
        R = np.where(cnt > 0, R, np.interp(MIDS, GRID, gcurve))          # 没有画师参与的桶: 用全体曲线的值

        n_eff = np.minimum(n, n_points[:, None])
        s2_use = np.where(n >= min_pairs, var, pooled[:, None])
        v = s2_use / (n_eff * d[:, None] ** 2)
        tau2 = np.array([max(np.var(raw[good[:, b], b]) - np.mean(v[good[:, b], b]), TAU2_FLOOR) if cnt[b]
                         else TAU2_FLOOR for b in range(N_BINS)])
        w = tau2 / (tau2 + v)
        shrunk = np.where(has, w * raw + (1 - w) * R, R)

    curves = np.repeat(gcurve[None], A, 0)
    for a in np.flatnonzero(~fallback):
        curves[a] = _artist_curve(shrunk[a], n_eff[a] + 1, int(np.flatnonzero(n[a] > 0)[-1]), gcurve)
    return DriftFit(artists=names, grid=GRID.copy(), curves=curves, global_curve=gcurve,
                    tau=_tau_at_level(GRID, curves, LEVEL), global_tau=float(_tau_at_level(GRID, gcurve, LEVEL)),
                    n_points=n_points, span_years=span, mono_flag=mono_a, fallback=fallback, raw=raw,
                    n_pairs=n.astype(np.int64))
