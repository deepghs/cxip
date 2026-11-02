import numpy as np
import pandas as pd

from v3.train_cxip import _ids, load_train_df


def test_ids_handles_nullable_int_float_lists_and_strings():
    df = pd.DataFrame(dict(
        year=pd.array([2010, None, 2020], dtype='Int64'),
        y_np=np.array([1, 2, 3]),
        f=[1.0, np.nan, 3.0],
        chars=[np.array(['a']), np.array(['a', 'b']), None],
        s=['x', None, 'x']))
    assert _ids(df, 'year').tolist() == [2010, -1, 2020]
    assert _ids(df, 'y_np').tolist() == [1, 2, 3]
    assert _ids(df, 'f').tolist() == [1, -1, 3]
    assert _ids(df, 'chars').tolist() == [0, -1, -1]
    assert _ids(df, 's').tolist() == [0, -1, 0]
    assert _ids(df, 'missing') is None and _ids(df, None) is None


def _write_index(tmp_path, with_cols=True):
    df = pd.DataFrame(dict(
        label=[5, 5, 9, 9, 9, 7], sample_key=list('abcdef'),
        date_day=np.array([7000, 3000, 5000, 9000, 1000, 4000], dtype=np.int64),
        family=np.array([1, 1, 2, 3, 3, 4], dtype=np.int64)))
    p = tmp_path / 'idx.parquet'
    df.to_parquet(p)
    return str(p)


def test_aux_day_is_numeric(tmp_path):
    dc = dict(index=_write_index(tmp_path), time_key='date_day', family_key='family')
    df, C, ids, aux = load_train_df(dc)
    assert C == 3
    assert aux['day'].dtype == np.float64 and np.array_equal(aux['day'], df['date_day'].to_numpy(np.float64))
    assert aux['day'].tolist() == [7000.0, 3000.0, 5000.0, 9000.0, 1000.0, 4000.0]  # 保持时间顺序, 不 factorize
    assert aux['family'].dtype == np.int64 and aux['family'].tolist() == [1, 1, 2, 3, 3, 4]
    assert len(aux['day']) == len(df)


def test_aux_empty_without_keys(tmp_path):
    p = _write_index(tmp_path)
    assert load_train_df(dict(index=p))[3] == {}
    assert load_train_df(dict(index=p, time_key='nope', family_key='nope'))[3] == {}


def test_aux_follows_exclude_filter(tmp_path):
    import json
    p = _write_index(tmp_path)
    ex = tmp_path / 'ex.json'
    ex.write_text(json.dumps(dict(heldout_labels=[9], exclude_sample_keys=['a'])))
    df, C, ids, aux = load_train_df(dict(index=p, exclude=str(ex), time_key='date_day', family_key='family'))
    assert len(df) == 2 and aux['day'].tolist() == [3000.0, 4000.0] and aux['family'].tolist() == [1, 4]
