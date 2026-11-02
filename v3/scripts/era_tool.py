"""年代工具雏形 (v3/eval/era.py): 每张图的 style_year / conflict_score / date_conflict + 每画师漂移摘要。CPU。

  CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m v3.scripts.era_tool --set bench2_b1 --split dev \\
      --feats <模型特征目录, 含 <set>.npz> --out <新目录>

写 <out>/images.parquet (annotate 的列), artists.parquet (artist = 标签号的字符串, 同 drift_cli speeds 的画师键),
config.json (k, temp, conflict_thr 及其来源, 以及该集合的 date_mae / inject_auroc/bad_date 点估计).
未给 --conflict-thr 时用本集合的分数校准 (第 99 百分位), 来源记为 'calibrated_p99:<set>/<split>'.
输出目录已存在则拒绝 (换名字重跑).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v3.eval import bench2, dateest, era, featio
from v3.scripts.drift_cli import _fit_df, load_set

NOTE = ('date_mae / inject_auroc/bad_date: bench2.evaluate_set 的点估计 (画师权重全 1, 未加权; 同 DATE_KW, '
        '无 block 的 style_dates; 真值 = 非 upload 来源的日期). images.parquet 的 style_year 用 block = 角色 + 作品 '
        '(content-controlled), 其 MAE 见 date_mae_content.')


def run(a) -> dict:
    out = featio.check_target(a.out)
    from v3.scripts.csip_full_eval import load_aligned
    t0 = time.time()
    df_full, _ = load_set(a.set)
    df_full = df_full.reset_index(drop=True)
    keep = (df_full['split'] == a.split).to_numpy() if 'split' in df_full.columns else np.ones(len(df_full), bool)
    feats_full = load_aligned(a.feats, a.set, df_full)
    d, feats = df_full[keep].reset_index(drop=True), feats_full[keep]
    d = d.assign(family=bench2._family_codes(df_full)[keep])
    print(f'[era] {a.set}/{a.split}: {len(d)} images, feats {feats.shape}, load {time.time() - t0:.0f}s', flush=True)

    ann = era.annotate(d, feats, k=a.k, temp=a.temp)
    n_est = int(ann['style_year'].notna().sum())
    if a.conflict_thr is None:
        thr, src = era.calibrate_conflict_thr(ann['conflict_score'].to_numpy()), f'calibrated_p99:{a.set}/{a.split}'
    else:
        thr, src = float(a.conflict_thr), 'cli'
    ann['date_conflict'] = np.nan_to_num(ann['conflict_score'].to_numpy(), nan=-np.inf) > thr
    print(f'[era] style_year for {n_est}/{len(ann)} images; conflict thr {thr:.4f} ({src}), '
          f'flagged {int(ann["date_conflict"].sum())}', flush=True)

    fit = _fit_df(d, feats, 'label', None, n_ref=a.n_ref, min_pairs=a.min_pairs, seed=a.seed)
    art = era.artist_summary(fit)
    print(f'[era] drift fit: {len(art)} artists, {int(art["fallback"].sum())} fallback, {time.time() - t0:.0f}s',
          flush=True)

    met = era.bench2_date_metrics(df_full, feats_full, a.split, a.set, inject_dir=a.inject_dir)
    err_c = dateest.date_errors(ann['style_year'].to_numpy(), ann['year'].to_numpy(), _reliable(d))
    met['date_mae_content'] = float(np.nanmean(err_c)) if np.isfinite(err_c).any() else None
    print(f'[era] date_mae {met["date_mae"]}  date_mae_content {met["date_mae_content"]}  '
          f'inject_auroc/bad_date {met["inject_auroc/bad_date"]}', flush=True)

    out.mkdir(parents=True)
    ann.to_parquet(out / 'images.parquet', index=False)
    art.to_parquet(out / 'artists.parquet', index=False)
    cfg = dict(set=a.set, split=a.split, feats=str(a.feats), k=a.k, temp=a.temp, conflict_thr=thr,
               conflict_thr_source=src, n_images=int(len(ann)), n_style_year=n_est,
               n_flagged=int(ann['date_conflict'].sum()), n_artists=int(len(art)), n_fallback=int(art['fallback'].sum()),
               drift=dict(n_ref=a.n_ref, min_pairs=a.min_pairs, seed=a.seed), note=NOTE, **met)
    (out / 'config.json').write_text(json.dumps(cfg, indent=1))
    print(f'[era] wrote {out} {time.time() - t0:.0f}s', flush=True)
    return cfg


def _reliable(d: pd.DataFrame) -> np.ndarray:
    s = d['date_source']
    return (s.notna() & (s != bench2.UPLOAD_SOURCE)).to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='bench2_b1')
    ap.add_argument('--split', choices=('dev', 'test'), default='dev')
    ap.add_argument('--feats', required=True, help='目录, 含 <set>.npz (runner 的特征格式)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--temp', type=float, default=10.0)
    ap.add_argument('--conflict-thr', type=float, default=None, help='不给则按本集合分数校准 (第 99 百分位)')
    ap.add_argument('--inject-dir', default=str(bench2.BENCH / 'inject'))
    ap.add_argument('--n-ref', type=int, default=2000)
    ap.add_argument('--min-pairs', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    run(ap.parse_args(argv))


if __name__ == '__main__':
    main()
