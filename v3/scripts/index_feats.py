"""CSIP v4 漂移估计用: 训练 index 的 "每画师时间铺开 + 只取彩色图" 子集, 以及该子集上的多卡分片特征提取。

  select   --index <parquet> --per-artist 96 --min-color 20 --out <subset.parquet>
           每个画师: 彩色图 (medium == 'color') >= min_color 张时只从彩色图里按 spread_pick(t_year) 取 per-artist 张;
           否则从全部图里取, 并标 mono_flag=True. 同一 t_year 的并列按 sample_key 排序, 结果与 index 行序无关.
  extract  --exp <exp> --subset <subset.parquet> --root <data root> --out <dir> --shard r --num-shards n [--bs 64]
           处理 np.array_split 的第 r 段, 写 <dir>/part{r:02d}of{n:02d}.npz (feats fp16, sample_key); r=0 另写 meta.json
           (scale, bias). 分片已存在则跳过 (断点续跑). 每张卡跑一个进程 (CUDA_VISIBLE_DEVICES 指定).
  merge    --dir <dir> --subset <subset.parquet>
           按 subset 行序拼接各分片 -> <dir>/feats.npz, 断言 sample_key 完全对齐、特征全部有限.
任何输出已存在都拒绝覆盖 (v3.eval.featio).
用法: PYTHONPATH=. python -m v3.scripts.index_feats select --index ... --out ...
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from v3.data.bench2_sets import spread_pick
from v3.eval import featio

CORE = ('sample_key', 'shard', 'offset', 'size', 'ext', 'label')
KEEP = (*CORE, 'artist', 'date_day', 't_year', 'family', 'medium', 'characters', 'copyrights', 'rating')
LIGHT = ('sample_key', 'artist', 't_year', 'medium')


def select_rows(light: pd.DataFrame, per_artist: int, min_color: int):
    """light: DataFrame with sample_key, artist, t_year, medium. Returns (row positions in light, mono_flag per
    returned row), both ordered by position in ``light``."""
    n = len(light)
    codes, _ = pd.factorize(light['artist'])
    order = np.lexsort((light['sample_key'].to_numpy(str), codes))        # artist 主序, sample_key 次序 (并列时确定)
    sc = codes[order]
    t = light['t_year'].to_numpy(np.float64)[order]
    color = (light['medium'].to_numpy() == 'color')[order]
    cuts = np.flatnonzero(np.diff(sc)) + 1
    picked, mono = [], []
    for g in np.split(np.arange(n), cuts):
        if len(g) == 0 or sc[g[0]] < 0:                                   # artist 缺失 (code -1) 不选
            continue
        cg = g[color[g]]
        use_color = len(cg) >= min_color
        cand = cg if use_color else g
        p = cand[spread_pick(t[cand], per_artist)]
        picked.append(p)
        mono.append(np.full(len(p), not use_color))
    if not picked:
        return np.zeros(0, np.int64), np.zeros(0, bool)
    pos, flag = order[np.concatenate(picked)], np.concatenate(mono)
    o = np.argsort(pos, kind='stable')
    return pos[o], flag[o]


def select(index, out, per_artist=96, min_color=20):
    featio.check_target(out)
    pf = pq.ParquetFile(index)
    missing = [c for c in KEEP if c not in pf.schema_arrow.names]
    if missing:
        raise KeyError(f'columns not in index {index}: {missing}')
    light = pf.read(columns=list(LIGHT)).to_pandas()                      # 5.8M 行只读 4 列; list 列等选完再读
    pos, mono = select_rows(light, per_artist, min_color)
    del light
    parts, base = [], 0
    for rg in range(pf.num_row_groups):                                   # 逐 row group 读全列, 只留选中的行
        m = pf.metadata.row_group(rg).num_rows
        sel = pos[(pos >= base) & (pos < base + m)] - base
        if len(sel):
            parts.append(pf.read_row_group(rg, columns=list(KEEP)).take(sel))
        base += m
    import pyarrow as pa
    table = pa.concat_tables(parts) if parts else pf.schema_arrow.empty_table().select(list(KEEP))
    df = table.to_pandas()
    assert len(df) == len(pos)
    df['mono_flag'] = mono
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    n_art = df['artist'].nunique()
    print(f'selected {len(df)} rows, {n_art} artists, mono_flag artists {df.loc[df.mono_flag, "artist"].nunique()} '
          f'-> {out}', flush=True)
    return df


def part_name(r, n):
    return f'part{r:02d}of{n:02d}.npz'


def extract_shard(subset, read_image, encode_feats, out, r, n, meta_fn=None):
    """第 r 段 (np.array_split(range(len(subset)), n)[r]) 的特征. 已存在 -> 跳过, 返回 False.
    read_image(i) 读 subset 第 i 行 (全局下标); encode_feats(read, count) -> (count, D) 特征, read 取局部下标.
    meta_fn() 仅 r == 0 调用, 在写分片之前写 meta.json (分片存在 => meta 一定在)."""
    out = Path(out)
    target = out / part_name(r, n)
    if target.is_symlink():
        featio.check_target(target)                                       # 符号链接一律拒绝
    if target.exists():
        print(f'skip existing {target}', flush=True)
        return False
    idx = np.array_split(np.arange(len(subset)), n)[r]
    assert len(idx) > 0, f'shard {r}/{n} is empty ({len(subset)} rows)'
    if r == 0 and meta_fn is not None:
        featio.write_json(out / 'meta.json', meta_fn())
    feats = encode_feats(lambda j: read_image(int(idx[j])), len(idx))
    assert feats.shape[0] == len(idx) and np.isfinite(feats).all()
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (part_name(r, n) + '.tmp')                                # 先写临时文件再改名, 中断不留半截分片
    featio.save_feats(tmp, feats, subset['sample_key'].to_numpy()[idx], overwrite=True)
    os.replace(tmp, target)
    return True


def extract(exp, subset_path, root, out, r, n, bs=64, workers=16):
    import torch
    from v3.data.indexed_tar import IndexedTarDataset
    from v3.eval import runner
    from v3.eval_exp import load_exp_model, make_encode
    from v3.transforms import NativeFullEval

    out = Path(out)
    if (out / part_name(r, n)).exists():                                  # 已完成的分片: 不加载模型直接跳过
        print(f'skip existing {out / part_name(r, n)}', flush=True)
        return
    subset = pd.read_parquet(subset_path, columns=list(CORE))
    model, cfg = load_exp_model(Path(exp))
    model = model.cuda().eval().to(torch.bfloat16)
    if getattr(model.head, 'uses_taps', False):
        model.head.float()
    encode = make_encode(lambda x: model(x.to(torch.bfloat16))['embedding'], NativeFullEval(short_side=640))
    scale, bias = model.sim.logit_scale.exp().item(), model.sim.logit_bias.item()
    ds = IndexedTarDataset(root, subset)

    def encode_feats(read, count):
        return runner.extract_features(encode, read, count, batch_size=bs, workers=workers, desc=f'shard {r}/{n}')

    extract_shard(subset, lambda i: ds[i]['image'], encode_feats, out, r, n,
                  meta_fn=lambda: dict(exp=str(exp), scale=scale, bias=bias))
    ds.close()


def merge(dir_, subset_path, overwrite=False):
    d = Path(dir_)
    featio.check_target(d / 'feats.npz', overwrite)
    parts = sorted(p.name for p in d.glob('part*of*.npz'))
    ms = {re.fullmatch(r'part(\d+)of(\d+)\.npz', p) for p in parts}
    assert parts and None not in ms, f'no/odd shard files in {d}: {parts}'
    ns = {int(m.group(2)) for m in ms}
    assert len(ns) == 1, f'mixed shard counts {ns}'
    n = ns.pop()
    want = [part_name(r, n) for r in range(n)]
    assert parts == want, f'missing shards: {sorted(set(want) - set(parts))}'
    subset = pd.read_parquet(subset_path, columns=['sample_key'])
    keys, feats = [], []
    for p in want:
        z = np.load(d / p, allow_pickle=False)
        keys.append(z['sample_key'])
        feats.append(z['feats'])
    keys, feats = np.concatenate(keys), np.concatenate(feats)
    assert len(keys) == len(subset), f'{len(keys)} shard rows != {len(subset)} subset rows'
    assert (keys == subset['sample_key'].to_numpy().astype(str)).all(), 'sample_key not aligned with subset'
    assert np.isfinite(feats.astype(np.float32)).all(), 'non-finite features'
    featio.save_feats(d / 'feats.npz', feats, keys, overwrite)
    print('merged', feats.shape, '->', d / 'feats.npz', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('--index', required=True)
    s.add_argument('--per-artist', type=int, default=96)
    s.add_argument('--min-color', type=int, default=20)
    s.add_argument('--out', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--exp', required=True)
    e.add_argument('--subset', required=True)
    e.add_argument('--root', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--shard', type=int, required=True)
    e.add_argument('--num-shards', type=int, required=True)
    e.add_argument('--bs', type=int, default=64)
    m = sub.add_parser('merge')
    m.add_argument('--dir', required=True)
    m.add_argument('--subset', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'select':
        select(a.index, a.out, a.per_artist, a.min_color)
    elif a.cmd == 'extract':
        assert 0 <= a.shard < a.num_shards
        extract(a.exp, a.subset, a.root, a.out, a.shard, a.num_shards, a.bs)
    else:
        merge(a.dir, a.subset)


if __name__ == '__main__':
    main()
