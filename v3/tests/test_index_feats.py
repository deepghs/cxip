import numpy as np
import pandas as pd
import pytest

from v3.eval import featio
from v3.scripts import index_feats as IF


def _rows(artist, medium, n, t0=2010.0, t1=2020.0, start=0):
    return pd.DataFrame(dict(
        sample_key=[f'{artist}{start + i:05d}' for i in range(n)], shard='s.tar', offset=np.arange(n) * 512,
        size=100, ext='webp', label=0, artist=artist, date_day=np.arange(n), t_year=np.linspace(t0, t1, n),
        family=np.arange(n), medium=medium, characters=[['c']] * n, copyrights=[[]] * n, rating='g'))


def _index(tmp_path, parts):
    df = pd.concat(parts, ignore_index=True)
    df['label'] = pd.factorize(df['artist'])[0]
    p = tmp_path / 'index.parquet'
    df.to_parquet(p, row_group_size=40)                       # 多个 row group, 覆盖逐组取行
    return p, df


def test_select_color_and_cap(tmp_path):
    p, df = _index(tmp_path, [_rows('A', 'color', 50), _rows('A', 'mono', 10, start=100),
                              _rows('B', 'color', 5), _rows('B', 'comic', 40, start=100)])
    out = tmp_path / 'sub.parquet'
    IF.select(p, out, per_artist=96, min_color=20)
    s = pd.read_parquet(out)
    a, b = s[s.artist == 'A'], s[s.artist == 'B']
    assert len(a) == 50 and (a.medium == 'color').all() and not a.mono_flag.any()
    assert len(b) == 45 and b.mono_flag.all()
    assert set(IF.KEEP) | {'mono_flag'} <= set(s.columns)
    assert s.sample_key.is_unique
    IF.select(p, tmp_path / 'sub2.parquet', per_artist=20, min_color=20)
    assert (pd.read_parquet(tmp_path / 'sub2.parquet').groupby('artist').size() <= 20).all()


def test_select_spread_in_time(tmp_path):
    p, df = _index(tmp_path, [_rows('A', 'color', 300)])
    out = tmp_path / 'sub.parquet'
    IF.select(p, out, per_artist=96, min_color=20)
    s = pd.read_parquet(out)
    assert len(s) == 96
    assert s.t_year.min() == df.t_year.min() and s.t_year.max() == df.t_year.max()
    gaps = np.diff(np.sort(s.t_year.to_numpy()))
    assert gaps.max() < 3 * gaps.mean()


def test_select_independent_of_row_order(tmp_path):
    parts = [_rows('A', 'color', 300), _rows('B', 'color', 100)]
    p, df = _index(tmp_path, parts)
    df.iloc[np.random.default_rng(0).permutation(len(df))].to_parquet(tmp_path / 'perm.parquet', row_group_size=77)
    IF.select(p, tmp_path / 'a.parquet', 50, 20)
    IF.select(tmp_path / 'perm.parquet', tmp_path / 'b.parquet', 50, 20)
    ka, kb = (set(pd.read_parquet(tmp_path / f'{x}.parquet').sample_key) for x in 'ab')
    assert ka == kb


def test_select_refuses_existing(tmp_path):
    p, _ = _index(tmp_path, [_rows('A', 'color', 30)])
    out = tmp_path / 'sub.parquet'
    IF.select(p, out)
    with pytest.raises(featio.RefuseWrite):
        IF.select(p, out)


def _fake_encode(count_log=None):
    def encode_feats(read, count):
        f = np.stack([[float(read(j)), 1.0] for j in range(count)]).astype(np.float32)
        if count_log is not None:
            count_log.append(count)
        return f
    return encode_feats


def test_extract_shards_and_merge(tmp_path):
    subset = _rows('A', 'color', 10)
    sp = tmp_path / 'sub.parquet'
    subset.to_parquet(sp)
    out = tmp_path / 'feats'
    read = lambda i: i                                        # 图片 = 全局行号
    for r in (2, 0, 1):
        assert IF.extract_shard(subset, read, _fake_encode(), out, r, 3, meta_fn=lambda: dict(scale=2.0, bias=-1.0))
    assert sorted(x.name for x in out.iterdir()) == ['meta.json', 'part00of03.npz', 'part01of03.npz',
                                                     'part02of03.npz']
    IF.merge(out, sp)
    z = np.load(out / 'feats.npz')
    assert z['feats'].dtype == np.float16 and (z['feats'][:, 0] == np.arange(10)).all()
    assert (z['sample_key'] == subset.sample_key.to_numpy()).all()


def test_extract_skips_existing_and_meta_only_r0(tmp_path):
    subset = _rows('A', 'color', 6)
    out = tmp_path / 'feats'
    log = []
    assert IF.extract_shard(subset, lambda i: i, _fake_encode(log), out, 1, 2, meta_fn=lambda: dict(scale=1.0, bias=0.0))
    assert not (out / 'meta.json').exists()
    assert not IF.extract_shard(subset, lambda i: i, _fake_encode(log), out, 1, 2)
    assert log == [3]
    IF.extract_shard(subset, lambda i: i, _fake_encode(log), out, 0, 2, meta_fn=lambda: dict(scale=1.0, bias=0.0))
    assert (out / 'meta.json').exists()
    assert not list(out.glob('*.tmp'))


def _write_parts(d, subset, n, keys_override=None):
    for r, idx in enumerate(np.array_split(np.arange(len(subset)), n)):
        k = subset.sample_key.to_numpy()[idx]
        if keys_override is not None and r == 1:
            k = k[::-1]
        featio.save_feats(d / IF.part_name(r, n), np.stack([idx, idx], 1).astype(np.float32), k)


def test_merge_alignment(tmp_path):
    subset = _rows('A', 'color', 9)
    sp = tmp_path / 'sub.parquet'
    subset.to_parquet(sp)
    d = tmp_path / 'ok'
    _write_parts(d, subset, 3)
    IF.merge(d, sp)
    z = np.load(d / 'feats.npz')
    assert (z['feats'][:, 0] == np.arange(9)).all() and (z['sample_key'] == subset.sample_key.to_numpy()).all()
    with pytest.raises(featio.RefuseWrite):
        IF.merge(d, sp)
    bad = tmp_path / 'bad'
    _write_parts(bad, subset, 3, keys_override=True)           # 乱序 sample_key
    with pytest.raises(AssertionError, match='aligned'):
        IF.merge(bad, sp)


def test_merge_rejects_missing_shard_and_nonfinite(tmp_path):
    subset = _rows('A', 'color', 6)
    sp = tmp_path / 'sub.parquet'
    subset.to_parquet(sp)
    d = tmp_path / 'm'
    _write_parts(d, subset, 3)
    (d / IF.part_name(2, 3)).unlink()
    with pytest.raises(AssertionError, match='missing'):
        IF.merge(d, sp)
    d2 = tmp_path / 'n'
    keys = subset.sample_key.to_numpy()
    f = np.ones((6, 2), np.float32); f[3, 1] = np.nan
    featio.save_feats(d2 / IF.part_name(0, 1), f, keys)
    with pytest.raises(AssertionError, match='finite'):
        IF.merge(d2, sp)
