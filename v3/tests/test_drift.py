"""v3/eval/drift.py: 每画师保持度曲线 (合成数据: 每个画师在自己的 2D 平面上以角速度 ω 随时间旋转, 加噪声, 嵌入 32 维)。"""
import numpy as np
import pandas as pd
import pytest

from v3.eval import drift
from v3.eval.featio import RefuseWrite
from v3.time_kernel import GRID_STEP, period_ids, sample_aux

D = 32
YEAR = 365.25


def _artist(rng, omega, n, span=12.0, start=15000, noise=0.03):
    """n 个不同天的图: x(t) = cos(ωt) u + sin(ωt) v + 0.5 c + 噪声 (u, v, c 随画师随机正交)。"""
    q, _ = np.linalg.qr(rng.normal(size=(D, 3)))
    u, v, c = q.T
    day = start + np.sort(rng.choice(int(span * YEAR), n, replace=False))
    t = (day - start) / YEAR
    z = np.cos(omega * t)[:, None] * u + np.sin(omega * t)[:, None] * v + 0.5 * c + noise * rng.normal(size=(n, D))
    return z.astype(np.float32), day.astype(np.int64)


def _data(spec, seed=0):
    """spec: [(name, omega, n_images, span[, noise])] -> dict of fit_drift 输入 (全部彩色, 无标签)。"""
    rng = np.random.default_rng(seed)
    zs, days, names = [], [], []
    for name, omega, n, span, *noise in spec:
        z, d = _artist(rng, omega, n, span, *noise)
        zs.append(z)
        days.append(d)
        names += [name] * n
    N = len(names)
    return dict(z=np.concatenate(zs), artists=np.array(names), day=np.concatenate(days),
                medium=np.full(N, 'color', dtype=object), chars=np.full((N, 4), -1, np.int32),
                copys=np.full((N, 4), -1, np.int32))


def _take(d, m):
    return {k: v[m] for k, v in d.items()}


def _cat(a, b):
    w = max(a['chars'].shape[1], b['chars'].shape[1])
    pad = lambda x: np.pad(x, ((0, 0), (0, w - x.shape[1])), constant_values=-1)
    out = {k: np.concatenate([a[k], b[k]]) for k in ('z', 'artists', 'day', 'medium')}
    out.update(chars=np.concatenate([pad(a['chars']), pad(b['chars'])]),
               copys=np.concatenate([pad(a['copys']), pad(b['copys'])]))
    return out


def _row(fit, name):
    return int(np.flatnonzero(fit.artists == name)[0])


def _at_mids(curve):
    return np.interp(drift.MIDS, drift.GRID, curve)


POP = [(f'slow{i:02d}', 0.1, 80, 12.0) for i in range(8)] + [(f'fast{i:02d}', 0.8, 80, 12.0) for i in range(8)]


def test_constants():
    assert len(drift.GRID) == 601 and drift.GRID[0] == 0 and drift.GRID[-1] == 30.0
    assert np.allclose(np.diff(drift.GRID), GRID_STEP)
    assert np.allclose(drift.MIDS, [0.125, 0.375, 0.75, 1.5, 2.5, 3.5, 5, 8, 20])


def test_fast_vs_slow_tau():
    fit = drift.fit_drift(**_data(POP))
    tau = dict(zip(fit.artists, fit.tau))
    fast = [tau[f'fast{i:02d}'] for i in range(8)]
    slow = [tau[f'slow{i:02d}'] for i in range(8)]
    assert not fit.fallback.any()
    assert max(fast) < min(slow) / 2, (fast, slow)
    # 解析值: r(Δt) ≈ (cos ωΔt + 0.25) / 1.25 -> τ0.8: 慢 ≈ 7.2 年, 快 ≈ 0.9 年
    assert 5.5 < np.median(slow) < 9.0 and 0.5 < np.median(fast) < 1.5
    assert np.allclose(fit.tau_at(0.8), fit.tau)


def test_curve_monotone_bounded():
    d = _data(POP + [('lone', 0.3, 1, 1.0)])
    fit = drift.fit_drift(**d)
    for c in np.vstack([fit.curves, fit.global_curve[None]]):
        assert c[0] == 1.0
        assert np.all(np.diff(c) <= 0)
        assert np.all((c >= 0) & (c <= 1))
    assert fit.curves.dtype == np.float32 and fit.curves.shape == (len(fit.artists), len(drift.GRID))


def test_merge_days():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, D)).astype(np.float32)
    day = np.array([10, 20, 10, 30, 10])
    chars = np.array([[1, -1], [2, -1], [3, 1], [4, -1], [5, 6]], np.int32)
    copys = np.array([[7, -1], [-1, -1], [8, -1], [-1, -1], [7, -1]], np.int32)
    pz, pday, pc, pk = drift.merge_days(z, day, chars, copys)
    assert list(pday) == [10, 20, 30]
    zn = z / np.linalg.norm(z, axis=1, keepdims=True)
    m = zn[[0, 2, 4]].mean(0)
    np.testing.assert_allclose(pz[0], m / np.linalg.norm(m), atol=1e-6)
    np.testing.assert_allclose(pz[1], zn[1], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(pz, axis=1), 1, atol=1e-6)
    assert set(pc[0][pc[0] >= 0]) == {1, 3, 5, 6} and set(pk[0][pk[0] >= 0]) == {7, 8}
    assert set(pc[1][pc[1] >= 0]) == {2} and set(pk[1][pk[1] >= 0]) == set()


def test_color_only_and_mono_flag():
    base = _data(POP + [('mono_art', 0.3, 15, 12.0)])
    base['medium'][base['artists'] == 'mono_art'] = 'comic'          # 彩色 0 张 -> 全用黑白图并标记
    # 给彩色足够的画师加黑白图: 大偏移 (若被用上会显著改变曲线)
    rng = np.random.default_rng(5)
    extra = _take(base, np.flatnonzero(np.isin(base['artists'], ['slow00', 'fast03']))[::2])
    extra['z'] = extra['z'] + 5.0 * rng.normal(size=(1, D)).astype(np.float32)
    extra['day'] = extra['day'] + 3
    extra['medium'] = np.full(len(extra['z']), 'mono', dtype=object)
    with_mono = _cat(base, extra)
    f0, f1 = drift.fit_drift(**base), drift.fit_drift(**with_mono)
    np.testing.assert_array_equal(f0.artists, f1.artists)
    np.testing.assert_allclose(f0.curves, f1.curves, atol=1e-6)
    np.testing.assert_allclose(f0.global_curve, f1.global_curve, atol=1e-6)
    np.testing.assert_array_equal(f0.n_points, f1.n_points)
    mono = dict(zip(f1.artists, f1.mono_flag))
    assert mono['mono_art'] and not mono['slow00'] and sum(mono.values()) == 1
    assert f1.n_points[_row(f1, 'mono_art')] == 15
    # 显式给出 mono_flag (Task 5 子集的列) 时按它选图: 标 True 的画师黑白图也用上
    flag = np.isin(with_mono['artists'], ['slow00', 'mono_art'])
    f2 = drift.fit_drift(**with_mono, mono_flag=flag)
    assert f2.mono_flag[_row(f2, 'slow00')] and f2.n_points[_row(f2, 'slow00')] > f1.n_points[_row(f1, 'slow00')]
    assert f2.n_points[_row(f2, 'fast03')] == f1.n_points[_row(f1, 'fast03')]


def test_content_control():
    """目标画师的每个时间点 p_i 带独有角色 c_i; 加入 8 年后的副本 q_i = p_i (cos 被抬到 1), 每个 q 带全部 c_*:
    q 参与的对全都共享角色 -> 被排除; 画师的平均向量不变, n_ref 取全部点 -> raw 与没有这些副本时相同。"""
    d = _data(POP + [('target', 0.3, 30, 4.0)])
    n = len(d['z'])
    t = np.flatnonzero(d['artists'] == 'target')
    w = len(t)
    chars = np.full((n, w), -1, np.int32)
    chars[t, 0] = 1000 + np.arange(w)
    d['chars'] = chars
    q = _take(d, t)
    q['day'] = q['day'] + int(8 * YEAR)
    q['chars'] = np.tile(1000 + np.arange(w, dtype=np.int32), (w, 1))
    kw = dict(n_ref=10 ** 6)
    f0, f1 = drift.fit_drift(**d, **kw), drift.fit_drift(**_cat(d, q), **kw)
    a = _row(f0, 'target')
    assert f1.n_points[a] == 2 * w
    np.testing.assert_array_equal(f0.n_pairs[a], f1.n_pairs[a])
    np.testing.assert_allclose(f0.raw[a], f1.raw[a], atol=1e-6, equal_nan=True)
    # 不加内容标签时这些副本对会被计入 (测试本身不是空的)
    q['chars'][:] = -1
    f2 = drift.fit_drift(**_cat(d, q), **kw)
    assert f2.n_pairs[a].sum() > f0.n_pairs[a].sum()
    assert np.nanmax(np.abs(np.nan_to_num(f2.raw[a]) - np.nan_to_num(f0.raw[a]))) > 0.05


def test_shrinkage():
    # 总体是慢画师 (ω=0.1); 两个测试画师更快 (ω=0.15: 12 年内 ωΔt <= 1.8, 保持度在跨度内单调且 > 0, 等渗回归不改形状)
    spec = POP[:8] + [('few', 0.15, 3, 0.4), ('many', 0.15, 400, 12.0)]
    fit = drift.fit_drift(**_data(spec))
    few, many = _row(fit, 'few'), _row(fit, 'many')
    assert fit.n_points[few] == 3
    assert np.max(np.abs(fit.curves[few] - fit.global_curve)) < 0.05
    ok = fit.n_pairs[many] >= 5
    assert ok.sum() >= 7
    raw = np.clip(fit.raw[many][ok], 0, 1)                               # 曲线按定义裁在 [0, 1]
    assert np.max(np.abs(_at_mids(fit.curves[many])[ok] - raw)) < 0.05
    assert np.max(np.abs(fit.curves[many] - fit.global_curve)) > 0.3     # 确实偏离总体


def test_shrinkage_sparse_non_fallback():
    """噪声大 (0.15) 的稀疏画师不 fallback, 走 EB 路径: 在与全体曲线差得多的桶上曲线落在 raw 与全体之间,
    且点越多越贴近自己的 raw (同 ω, 15 点 vs 40 点)。"""
    spec = POP[:8] + [('s15', 0.25, 15, 6.0, 0.15), ('s40', 0.25, 40, 6.0, 0.15)]
    fit = drift.fit_drift(**_data(spec, seed=0))
    G = _at_mids(fit.global_curve)
    pulls = {}
    for name in ('s15', 's40'):
        a = _row(fit, name)
        assert not fit.fallback[a]
        raw = fit.raw[a]
        far = (fit.n_pairs[a] > 0) & (np.abs(np.nan_to_num(G - raw)) > 0.1)
        assert far.sum() >= 2
        pull = np.abs(_at_mids(fit.curves[a]) - raw)[far] / np.abs(G - raw)[far]
        assert np.all((pull > 0) & (pull < 1)), (name, pull)
        pulls[name] = pull.mean()
    assert pulls['s15'] > pulls['s40'], pulls


def test_beyond_span_follows_global_shape():
    """裁定 R6: 跨度外 c(t) / c(t_s) == G(t) / G(t_s), t_s = 最后一个有对的桶的中点。"""
    spec = POP[:8] + [('short', 0.03, 40, 1.75), ('short_fast', 0.4, 40, 1.75)]
    fit = drift.fit_drift(**_data(spec))
    s = np.searchsorted(drift.GRID, 1.5)                                 # 跨度 1.75 年 -> 最后一桶 [1, 2), 中点 1.5
    assert np.isclose(drift.GRID[s], 1.5)
    G = fit.global_curve.astype(np.float64)
    for name in ('short', 'short_fast'):
        a = _row(fit, name)
        assert not fit.fallback[a] and np.flatnonzero(fit.n_pairs[a] > 0)[-1] == 3
        c = fit.curves[a].astype(np.float64)
        np.testing.assert_allclose(c[s + 1:] / c[s], G[s + 1:] / G[s], atol=1e-5)
    # 慢画师: 跨度内几乎不变, 跨度外不出现掉到全体水平的断崖 (曲线连续)
    c = fit.curves[_row(fit, 'short')]
    assert np.max(np.abs(np.diff(c))) < 0.01


def test_observed_buckets_ignore_far_empty_buckets():
    """裁定 R6: 跨度外空桶的取值 (原来是 R_b, 参与等渗回归) 不影响跨度内的曲线; 等于只在观测桶上拟合。"""
    rng = np.random.default_rng(3)
    gcurve = drift._curve(drift.MIDS, np.array([1, .99, .97, .93, .88, .82, .76, .69, .57]), np.ones(9))
    y = np.array([1.0, .97, .9, .8, .6, .55, .5, .45, .4])
    w = rng.integers(1, 50, 9).astype(np.float64)
    b_s = 3
    obs = drift.GRID <= drift.MIDS[b_s]
    hi, lo = y.copy(), y.copy()
    hi[b_s + 1:], lo[b_s + 1:] = 1.0, 0.0                               # 远处空桶取极端值
    c_hi, c_lo = (drift._artist_curve(v, w, b_s, gcurve) for v in (hi, lo))
    np.testing.assert_array_equal(c_hi, c_lo)
    trunc = drift._curve(drift.MIDS[:b_s + 1], y[:b_s + 1], w[:b_s + 1])
    np.testing.assert_allclose(c_hi[obs], trunc[obs], atol=1e-7)
    # 全体曲线在跨度外为 0 时取 0
    c0 = drift._artist_curve(y, w, b_s, np.where(drift.GRID < 1.0, gcurve, 0).astype(np.float32))
    assert np.all(c0[~obs] == 0) and c0[0] == 1


def test_degenerate_artist_uses_global():
    d = _data(POP + [('sameday', 0.3, 12, 1.0)])
    d['day'][d['artists'] == 'sameday'] = 16000
    fit = drift.fit_drift(**d)
    a = _row(fit, 'sameday')
    assert fit.fallback[a] and fit.n_points[a] == 1 and fit.span_years[a] == 0
    np.testing.assert_array_equal(fit.curves[a], fit.global_curve)
    assert np.isfinite(fit.curves).all() and np.isfinite(fit.tau).all()
    assert fit.tau[a] == fit.global_tau


def test_save_load_roundtrip_refuses_overwrite(tmp_path):
    fit = drift.fit_drift(**_data(POP[:6] + [('lone', 0.3, 1, 1.0)]))
    p = tmp_path / 'drift_table.npz'
    fit.save(p)
    z = np.load(p, allow_pickle=False)                                  # time_kernel.sample_aux 的读法
    assert z['artists'].dtype.kind == 'U'
    assert z['curves'].dtype == np.float32 and z['global_curve'].shape == (601,)
    g = drift.DriftFit.load(p)
    for k in ('artists', 'grid', 'curves', 'global_curve', 'tau', 'n_points', 'span_years', 'mono_flag',
              'fallback', 'raw', 'n_pairs'):
        np.testing.assert_array_equal(getattr(g, k), getattr(fit, k))
    assert g.global_tau == fit.global_tau
    with pytest.raises(RefuseWrite):
        fit.save(p)


def test_period_ids_from_tau(tmp_path):
    d = _data(POP)
    fit = drift.fit_drift(**d)
    p = tmp_path / 'drift_table.npz'
    fit.save(p)
    keep = ~np.isin(d['artists'], ['fast07'])                            # 表里有、但这批样本里没有的画师无妨
    df = pd.DataFrame({'artist': np.append(d['artists'][keep], 'unseen')})
    day = np.append(d['day'][keep], 15000).astype(np.float64)
    labels = pd.factorize(df['artist'])[0]
    aux, _ = sample_aux(df, labels, {'mode': 'period', 'drift': str(p)},
                        {'day': day, 'family': np.arange(len(df))})
    tau_row = dict(zip(fit.artists, fit.tau))
    tau = np.array([tau_row.get(a, fit.global_tau) for a in df['artist']])
    np.testing.assert_array_equal(aux['period'], period_ids(labels, day, tau))


def test_cli_fit_and_speeds(tmp_path):
    from v3.eval import featio
    from v3.scripts import drift_cli
    d = _data(POP[:4] + POP[8:12])
    n = len(d['z'])
    tags = [['char_a'] if i % 7 == 0 else [] for i in range(n)]
    df = pd.DataFrame(dict(sample_key=[f'k{i}' for i in range(n)], artist=d['artists'], date_day=d['day'],
                           medium=d['medium'].astype(str), characters=tags, copyrights=[[] for _ in range(n)],
                           mono_flag=np.zeros(n, bool)))
    df.to_parquet(tmp_path / 'subset.parquet', index=False)
    featio.save_feats(tmp_path / 'feats.npz', d['z'], df['sample_key'])
    args = ['fit', '--feats', str(tmp_path / 'feats.npz'), '--subset', str(tmp_path / 'subset.parquet'),
            '--out', str(tmp_path / 'drift.npz')]
    drift_cli.main(args)
    fit = drift.DriftFit.load(tmp_path / 'drift.npz')
    assert len(fit.artists) == 8 and not fit.fallback.any()
    with pytest.raises(RefuseWrite):
        drift_cli.main(args)
    noisy = drift.fit_drift(**dict(d, z=d['z'] + 0.02 * np.random.default_rng(1).normal(size=d['z'].shape)))
    res = drift_cli.speeds({'a': fit, 'b': noisy}, min_span=4.0)
    sp = res['spearman']['a-vs-b']
    assert sp['n'] == 8 and sp['rho'] > 0.5
    assert set(res['models']['a']['artists']) == set(fit.artists)
