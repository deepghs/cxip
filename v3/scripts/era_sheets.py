"""按画师的年代接触表 (v3/eval/era.py): 只放分级 g / s 的图, 每行一个年份, 格下标 year / style_year, date_conflict 红框。CPU。

  CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m v3.scripts.era_sheets --era <era_tool 输出目录> --set bench2_b1 --n 9 \\
      --out <新目录>

选 n 个画师 (span_years >= --min-span, 非 fallback, 且至少 --min-gs 张 g / s 图), 按 τ0.8 三分位 (快 / 中 / 慢) 各取 n/3 个
(--seed 默认 0). 每画师一张 artist_{i}.jpg (匿名编号), 编号 -> 画师名写 names_private.json (只放本机 /scratch, 不进仓库),
sheets_index.json 记每张表的速度档 / τ0.8 / 跨度 / 图数 (无名字). 输出目录已存在则拒绝.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v3.eval import era, featio
from v3.scripts.drift_cli import load_set


def run(a) -> None:
    out = featio.check_target(a.out)
    t0 = time.time()
    era_dir = Path(a.era)
    imgs = pd.read_parquet(era_dir / 'images.parquet')
    art = pd.read_parquet(era_dir / 'artists.parquet')
    df_set, read_image = load_set(a.set)
    df_set = df_set.reset_index(drop=True)
    pos = pd.Series(np.arange(len(df_set)), index=df_set['sample_key'])
    meta = df_set[['sample_key', 'label', 'label_name', 'rating']].assign(row=pos.to_numpy())
    m = imgs.merge(meta, on='sample_key', how='left', validate='one_to_one')
    assert m['row'].notna().all(), 'era images not found in set index'
    m['artist'] = m['label'].astype(str)
    gs = m[m['rating'].isin(era.SHEET_RATINGS)].groupby('artist').size()
    art = art[art['artist'].map(gs).fillna(0) >= a.min_gs]
    sel = era.select_artists(art, n=a.n, min_span=a.min_span, seed=a.seed)

    out.mkdir(parents=True)
    names, index = {}, {}
    for i, r in sel.iterrows():
        rows = era.sheet_rows(m[m['artist'] == r['artist']], max_per_year=a.max_per_year, seed=a.seed)
        images = [read_image(int(j)) for j in rows['row']]
        key = f'artist_{i}'
        sheet = era.render_sheet(rows, images, title=f"{key}  {r['speed']}  tau0.8 {r['tau08']:.2f}y  "
                                                     f"span {r['span_years']:.1f}y  {len(rows)} imgs", cell=a.cell)
        sheet.save(out / f'{key}.jpg', quality=90)
        names[key] = str(m.loc[m['artist'] == r['artist'], 'label_name'].iloc[0])
        index[key] = dict(speed=r['speed'], tau08=float(r['tau08']), span_years=float(r['span_years']),
                          n_points=int(r['n_points']), n_images=int(len(rows)),
                          n_conflict=int(rows['date_conflict'].sum()),
                          n_conflict_dropped=int(rows.attrs.get('n_conflict_dropped', 0)))
        print(f'[sheets] {key} {index[key]}', flush=True)
    (out / 'names_private.json').write_text(json.dumps(names, indent=1, ensure_ascii=False))
    (out / 'sheets_index.json').write_text(json.dumps(index, indent=1))
    print(f'[sheets] wrote {len(sel)} sheets to {out} {time.time() - t0:.0f}s', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--era', required=True)
    ap.add_argument('--set', default='bench2_b1')
    ap.add_argument('--n', type=int, default=9)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-span', type=float, default=6.0)
    ap.add_argument('--min-gs', type=int, default=6, help='至少这么多张 g / s 图才可入选')
    ap.add_argument('--max-per-year', type=int, default=8)
    ap.add_argument('--cell', type=int, default=160)
    ap.add_argument('--seed', type=int, default=0)
    run(ap.parse_args(argv))


if __name__ == '__main__':
    main()
