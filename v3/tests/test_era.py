"""v3/eval/era.py + era_sheets 的选择逻辑 (全部合成数据: 无真实画师名 / 图片)。"""
import numpy as np
import pandas as pd
import pytest

from v3.eval import dateest, era
from v3.eval.drift import DriftFit

D = 16


def _artist_rows(rng, label, n, span=8.0, start=2012.0, noise=0.02):
    """特征随时间在一个平面内旋转; 每张图不同日期、不同作品族"""
    t = np.sort(start + rng.uniform(0, span, n))
    th = 0.5 * (t - start)
    z = np.zeros((n, D))
    z[:, 0], z[:, 1] = np.cos(th), np.sin(th)
    z += noise * rng.normal(size=(n, D))
    day = (t * 365.25).astype(np.int64) + np.arange(n)
    df = pd.DataFrame(dict(sample_key=[f'k{label}_{i}' for i in range(n)], label=label, t_year=t, date_day=day,
                           family=label * 1000 + np.arange(n), date_source='twitter', medium='color'))
    return df, z.astype(np.float32)


def _data(sizes, seed=0):
    rng = np.random.default_rng(seed)
    parts = [_artist_rows(rng, i, n) for i, n in enumerate(sizes)]
    return pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])


def test_annotate_columns_and_nan():
    df, z = _data([40, 3])
    out = era.annotate(df, z)
    assert list(out.columns) == ['sample_key', 'year', 'date_source', 'medium', 'style_year', 'conflict_score',
                                 'date_conflict']
    assert len(out) == len(df) and (out['sample_key'] == df['sample_key']).all()
    assert np.allclose(out['year'], df['t_year'])
    small = (df['label'] == 1).to_numpy()
    assert out.loc[small, 'style_year'].isna().all() and out.loc[small, 'conflict_score'].isna().all()
    assert out.loc[~small, 'style_year'].notna().all()
    assert out['date_conflict'].dtype == bool and not out['date_conflict'].any()   # thr None -> 全 False
    assert not out.loc[small, 'date_conflict'].any()


def test_conflict_threshold():
    assert era.calibrate_conflict_thr(np.arange(100.0)) == pytest.approx(np.percentile(np.arange(100.0), 99))
    assert era.calibrate_conflict_thr(np.r_[np.arange(100.0), [np.nan] * 50]) == pytest.approx(98.01)


def test_conflict_flags_injected():
    df, z = _data([40])
    df = df.copy()
    bad = 17
    df.loc[bad, 't_year'] += 6.0
    base = era.annotate(df, z)
    assert int(np.nanargmax(base['conflict_score'].to_numpy())) == bad
    thr = era.calibrate_conflict_thr(base['conflict_score'].to_numpy())
    out = era.annotate(df, z, conflict_thr=thr)
    flagged = np.flatnonzero(out['date_conflict'].to_numpy())
    assert list(flagged) == [bad]


def test_annotate_block_excludes_shared_characters():
    """block = 角色 / 作品: 同角色的图不当近邻候选 (有该标签的图在 block 下候选更少)"""
    df, z = _data([14])
    df['characters'] = [['c1']] * 7 + [[] for _ in range(7)]
    df['copyrights'] = [[] for _ in range(14)]
    # 前 7 张共享角色, 每张只剩后 7 张候选 (7 < min_candidates=10) -> NaN; 后 7 张无标签, 候选 13 个
    out = era.annotate(df, z)
    assert out['style_year'].iloc[:7].isna().all() and out['style_year'].iloc[7:].notna().all()


def test_artist_summary():
    A, G = 3, 5
    fit = DriftFit(artists=np.array(['0', '1', '2']), grid=np.linspace(0, 1, G), curves=np.zeros((A, G), np.float32),
                   global_curve=np.zeros(G, np.float32), tau=np.array([1.0, 2.0, 3.0]), global_tau=2.0,
                   n_points=np.array([10, 20, 30]), span_years=np.array([5.0, 6.0, 7.0]),
                   mono_flag=np.array([False, True, False]), fallback=np.array([False, False, True]),
                   raw=np.zeros((A, 2)), n_pairs=np.zeros((A, 2)))
    s = era.artist_summary(fit)
    assert list(s.columns) == ['artist', 'n_points', 'span_years', 'tau08', 'mono_flag', 'fallback']
    assert list(s['artist']) == ['0', '1', '2'] and list(s['tau08']) == [1.0, 2.0, 3.0]
    assert list(s['fallback']) == [False, False, True]


def test_sheet_rating_filter():
    df = pd.DataFrame(dict(sample_key=list('abcd'), rating=['g', 's', 'q', 'e'], year=[2010.2, 2011.5, 2012.1, 2013.9],
                           style_year=[2010.0, 2011.0, 2012.0, 2013.0], date_conflict=[False] * 4))
    sel = era.sheet_rows(df)
    assert list(sel['sample_key']) == ['a', 'b']


def test_sheet_rows_sorted_capped_deterministic():
    n = 30
    df = pd.DataFrame(dict(sample_key=[f's{i}' for i in range(n)], rating='g',
                           year=np.r_[np.full(20, 2015.3), np.linspace(2010, 2014, 10)], style_year=0.0,
                           date_conflict=False))
    a = era.sheet_rows(df, max_per_year=8, seed=0)
    b = era.sheet_rows(df, max_per_year=8, seed=0)
    assert list(a['sample_key']) == list(b['sample_key'])
    assert (np.diff(a['year'].to_numpy()) >= 0).all()
    assert (np.floor(a['year']) == 2015).sum() == 8


def test_select_artists_tertiles():
    n = 30
    art = pd.DataFrame(dict(artist=[str(i) for i in range(n)], n_points=50, span_years=np.where(np.arange(n) < 3, 2.0, 8.0),
                            tau08=np.arange(n, dtype=float), mono_flag=False,
                            fallback=np.arange(n) % 10 == 9))
    sel = era.select_artists(art, n=9, min_span=6.0, seed=0)
    assert len(sel) == 9 and len(set(sel['artist'])) == 9
    assert (sel['span_years'] >= 6).all() and not sel['fallback'].any()
    assert list(sel['speed']) == ['fast'] * 3 + ['medium'] * 3 + ['slow'] * 3
    assert sel['tau08'].iloc[:3].max() < sel['tau08'].iloc[3:6].min() <= sel['tau08'].iloc[3:6].max() < sel['tau08'].iloc[6:].min()
    again = era.select_artists(art, n=9, min_span=6.0, seed=0)
    assert list(again['artist']) == list(sel['artist'])


def test_render_sheet_smoke():
    from PIL import Image
    df = pd.DataFrame(dict(sample_key=list('abc'), rating='g', year=[2010.2, 2010.8, 2012.5],
                           style_year=[2010.0, np.nan, 2012.0], date_conflict=[False, True, False]))
    imgs = [Image.new('RGB', (100, 300), c) for c in ('red', 'green', 'blue')]
    im = era.render_sheet(df, imgs, title='artist_0')
    assert im.mode == 'RGB' and im.size[0] >= 160 and im.size[1] >= 2 * 160


def test_label_truncates_not_rounds():
    assert era._fmt(2012.97) == '2012.9' and era._fmt(2013.0) == '2013.0' and era._fmt(float('nan')) == '-'


def test_sheet_rows_keeps_conflicts_first():
    n = 20
    conf = np.zeros(n, bool)
    conf[[3, 11, 17]] = True
    df = pd.DataFrame(dict(sample_key=[f's{i}' for i in range(n)], rating='s', year=np.full(n, 2015.3),
                           style_year=0.0, date_conflict=conf))
    for seed in range(5):
        r = era.sheet_rows(df, max_per_year=5, seed=seed)
        assert len(r) == 5 and {'s3', 's11', 's17'} <= set(r['sample_key']) and r.attrs['n_conflict_dropped'] == 0
    r = era.sheet_rows(df, max_per_year=2, seed=0)         # 冲突图多于名额: 只留冲突图, 并记录丢掉的个数
    assert len(r) == 2 and r['date_conflict'].all() and r.attrs['n_conflict_dropped'] == 1
    assert list(era.sheet_rows(df, 5, 0)['sample_key']) == list(era.sheet_rows(df, 5, 0)['sample_key'])


def test_flag_and_reliable_helpers():
    assert list(era.conflict_flags([1.0, 5.0, np.nan, 3.0], 3.0)) == [False, True, False, False]
    df = pd.DataFrame(dict(date_source=['twitter', 'danbooru_upload', None, 'pixiv']))
    assert list(era.reliable_dates(df)) == [True, False, False, True]
    with pytest.raises(ValueError):
        era.calibrate_conflict_thr([np.nan, np.nan])
