"""SDXL 画师集每张图定年 + 彩色标记。

年份规则 (用户定):
  - danbooru_<id>_*: 到 Danbooru 全量快照查 id; 有原发时间 (source 里的 Twitter status id 雪花时间 / Pixiv 作品时间) 用原发,
    否则用 Danbooru 上传时间。
  - 其他文件: 文件名里能解析出 Twitter status id 或 Pixiv 作品 id 的用它, 否则用 tar 头的 mtime ("文件记录")。
  - 任何来源的日期都夹到所在文件夹的范围里: 2010s <2010, 2017s 2010-2017, 2020s 2018-2020, 2022s 2021-2022, new 2023-2026。
彩色: Danbooru 图按 tag (style_drift.NONCOLOR); 其他图按彩色度阈值 (在 Danbooru 图上按 tag 标定)。
输出 /scratch/sdxl_flow/images_dated_v1.parquet (每行一张有特征的图) + feats_v1_all.npy (同顺序, float16)。
"""
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from v3.scripts.style_drift import NONCOLOR

D = '/scratch/sdxl_flow'
RANGE = {'2010s': (2000.0, 2010.0), '2017s': (2010.0, 2018.0), '2020s': (2018.0, 2021.0),
         '2022s': (2021.0, 2023.0), 'new': (2023.0, 2027.0)}
EPS = 1e-3


def frac_year(ts):
    ts = pd.to_datetime(ts, utc=True)
    start = pd.to_datetime(ts.dt.year.astype('Int64').astype(str) + '-01-01', utc=True, errors='coerce')
    return ts.dt.year + (ts - start).dt.total_seconds() / (365.25 * 86400)


def snowflake_ms(s):
    tid = pd.to_numeric(s, errors='coerce')
    ms = (tid // 2 ** 22) + 1288834974657
    return ms.where((tid > 2 ** 32) & (ms > 1.2e12) & (ms < 1.83e12))


def main():
    parts = []
    for f in sorted(glob.glob(f'{D}/feats_v1/part*.npz')):
        z = np.load(f)
        parts.append((pd.DataFrame(dict(path=z['path'], mtime=z['mtime'], colorfulness=z['colorfulness'], valid=z['valid'])),
                      z['feats']))
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    F = np.concatenate([p[1] for p in parts])
    keep = df.valid.values
    df, F = df[keep].reset_index(drop=True), F[keep]
    sp = df.path.str.split('/')
    df['artist'], df['folder'], df['fn'] = sp.str[0], sp.str[1], sp.str[2]
    print('images with features', len(df), 'artists', df.artist.nunique())

    # --- Danbooru ---
    df['db_id'] = pd.to_numeric(df.fn.str.extract(r'^danbooru_(\d+)_')[0], errors='coerce')
    snap = pq.read_table('/scratch/anime_tagger/dl/nyanko_danbooru2026/posts-snapshot.parquet',
                         columns=['id', 'created_at', 'source', 'pixiv_id', 'tag_string_general']).to_pandas()
    snap = snap[snap.id.isin(set(df.db_id.dropna().astype(int)))]
    R = '/scratch/pixiv_probe/pixiv_index/tables'
    aw = pd.concat([pq.read_table(f'{R}/{i}/artworks.parquet', columns=['id', 'created_at']).to_pandas()
                    for i in (1, 2, 3, 4)]).drop_duplicates('id')
    px_t = pd.Series(pd.to_datetime(aw.created_at.values, unit='s', utc=True), index=aw.id.values)
    tw = snowflake_ms(snap.source.fillna('').str.extract(r'(?:twitter\.com|x\.com)/[^/]+/status(?:es)?/(\d+)')[0])
    t_orig = pd.to_datetime(tw, unit='ms', utc=True)
    t_orig = t_orig.fillna(pd.Series(px_t.reindex(snap.pixiv_id.values).values, index=snap.index))
    snap['t_db'] = frac_year(snap.created_at)
    snap['t_orig'] = frac_year(t_orig)
    snap['noncolor_tag'] = snap.tag_string_general.fillna('').str.split().map(lambda s: bool(NONCOLOR & set(s)))
    df = df.merge(snap[['id', 't_db', 't_orig', 'noncolor_tag']].rename(columns={'id': 'db_id'}), on='db_id', how='left')

    # --- 其他文件: 文件名里的 Twitter / Pixiv id ---
    nm_tw = snowflake_ms(df.fn.str.extract(r'^(\d{17,20})_\d+_')[0])
    nm_px = pd.to_numeric(df.fn.str.extract(r'^(\d{5,9})_p\d+')[0], errors='coerce')
    t_name = pd.to_datetime(nm_tw, unit='ms', utc=True).fillna(
        pd.Series(px_t.reindex(nm_px.values).values, index=df.index))
    df['t_name'] = frac_year(t_name)
    df['t_mtime'] = frac_year(pd.to_datetime(df.mtime.where(df.mtime > 0), unit='s', utc=True))

    is_db = df.db_id.notna()
    raw = np.where(is_db & df.t_orig.notna(), df.t_orig,
          np.where(is_db & df.t_db.notna(), df.t_db,
          np.where(df.t_name.notna(), df.t_name, df.t_mtime)))
    src = np.where(is_db & df.t_orig.notna(), 'db_orig', np.where(is_db & df.t_db.notna(), 'db_upload',
          np.where(df.t_name.notna(), 'filename_id', np.where(df.t_mtime.notna(), 'mtime', 'none'))))
    lo = df.folder.map(lambda f: RANGE[f][0]).values
    hi = df.folder.map(lambda f: RANGE[f][1]).values - EPS
    raw = pd.to_numeric(pd.Series(raw), errors='coerce').values
    df['t_raw'], df['t_src'] = raw, src
    df['clamped'] = np.isfinite(raw) & ((raw < lo) | (raw > hi))
    df['t'] = np.where(np.isfinite(raw), np.clip(raw, lo, hi), (lo + hi) / 2)
    df.loc[~np.isfinite(raw), 't_src'] = 'folder_mid'

    # --- 彩色: Danbooru 按 tag, 其他按彩色度阈值 (使 Danbooru 上 tag 判定的平衡准确率最高) ---
    m = df.noncolor_tag.notna()
    y = df.loc[m, 'noncolor_tag'].astype(bool).values
    c = df.loc[m, 'colorfulness'].values
    best = max(np.arange(2, 40, 0.5), key=lambda th: ((c < th)[y].mean() + (c >= th)[~y].mean()) / 2)
    bacc = ((c < best)[y].mean() + (c >= best)[~y].mean()) / 2
    df['noncolor'] = np.where(m, df.noncolor_tag.fillna(False).astype(bool), df.colorfulness < best)
    print(f'colorfulness threshold {best} (balanced acc on danbooru tags {bacc:.3f})')

    print('date source share', df.t_src.value_counts(normalize=True).round(3).to_dict())
    print('clamped to folder range', df.clamped.mean().round(3), df.groupby('folder').clamped.mean().round(3).to_dict())
    print('noncolor share', df.noncolor.mean().round(3))
    cols = ['path', 'artist', 'folder', 't', 't_raw', 't_src', 'clamped', 'noncolor', 'colorfulness', 'db_id']
    df[cols].to_parquet(f'{D}/images_dated_v1.parquet')
    np.save(f'{D}/feats_v1_all.npy', F)


if __name__ == '__main__':
    main()
