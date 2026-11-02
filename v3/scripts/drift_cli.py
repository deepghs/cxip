"""漂移估计 CLI (v3/eval/drift.py)。CPU, 命令前加 CUDA_VISIBLE_DEVICES=。

  fit     --feats <dir>/feats.npz --subset <subset.parquet> --out <drift_table.npz>
          index_feats select 的子集 (artist, date_day, medium, characters, copyrights, mono_flag) + 对齐的特征
          -> DriftFit.save (time_kernel.sample_aux 读的漂移表)。
  speeds  --set bench2_b1 --split dev --model NAME FEATS_DIR [--model ...] --out <json>
          每个模型在该集合 (按 split 过滤, 同 bench2.evaluate_set) 上跑 fit_drift (画师 = label), 输出每画师 τ0.8
          与模型两两的 Spearman (只算 span_years >= --min-span 且两边都非 fallback 的画师)。
任何输出已存在都拒绝覆盖。
用法: CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m v3.scripts.drift_cli speeds --set bench2_b1 --split dev \\
          --model v3_x4 <dir> --model kaloscope <dir> --out <json>
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v3.eval import featio
from v3.eval.bench2 import _tag_lists
from v3.eval.drift import LEVEL, fit_drift
from v3.eval.timestrata import tag_ids

SUBSET_COLS = ('sample_key', 'artist', 'date_day', 'medium', 'characters', 'copyrights', 'mono_flag')


def _fit_df(df: pd.DataFrame, feats: np.ndarray, artist_col: str, mono_flag, **kw):
    return fit_drift(feats, df[artist_col].astype(str).to_numpy(), df['date_day'].to_numpy(np.int64),
                     df['medium'].to_numpy(), tag_ids(_tag_lists(df, 'characters')),
                     tag_ids(_tag_lists(df, 'copyrights')), mono_flag=mono_flag, **kw)


def _summary(fit) -> dict:
    return dict(n_artists=int(len(fit.artists)), n_fallback=int(fit.fallback.sum()), n_mono=int(fit.mono_flag.sum()),
                global_tau=fit.global_tau, median_tau=float(np.median(fit.tau)) if len(fit.tau) else None)


def cmd_fit(a):
    featio.check_target(a.out)
    t0 = time.time()
    df = pd.read_parquet(a.subset, columns=list(SUBSET_COLS))
    z = np.load(a.feats, allow_pickle=False)
    assert len(z['sample_key']) == len(df) and (z['sample_key'] == df['sample_key'].to_numpy(str)).all(), \
        'feats.npz not aligned with subset rows'
    feats = z['feats']
    print(f'[drift fit] {len(df)} rows, feats {feats.shape} {feats.dtype}, load {time.time() - t0:.0f}s', flush=True)
    fit = _fit_df(df, feats, 'artist', df['mono_flag'].to_numpy(bool), n_ref=a.n_ref, min_pairs=a.min_pairs,
                  seed=a.seed)
    fit.save(a.out)
    s = _summary(fit)
    print(f'[drift fit] {s} total {time.time() - t0:.0f}s -> {a.out}', flush=True)


def speeds(fits: dict, min_span: float = 4.0) -> dict:
    """fits: {模型名: DriftFit} (同一批画师) -> JSON 可写的 dict (每画师 τ0.8 + 模型两两 Spearman)。"""
    out = dict(level=LEVEL, min_span=min_span, models={}, spearman={})
    for name, f in fits.items():
        elig = (f.span_years >= min_span) & ~f.fallback
        out['models'][name] = dict(
            _summary(f), n_eligible=int(elig.sum()),
            median_tau_eligible=float(np.median(f.tau[elig])) if elig.any() else None,
            artists={str(art): dict(tau=float(t), span_years=float(sp), n_points=int(npt), fallback=bool(fb),
                                    mono_flag=bool(mo))
                     for art, t, sp, npt, fb, mo in zip(f.artists, f.tau, f.span_years, f.n_points, f.fallback,
                                                         f.mono_flag)})
    for (na, fa), (nb, fb) in itertools.combinations(fits.items(), 2):
        assert len(fa.artists) == len(fb.artists) and (fa.artists == fb.artists).all(), \
            'models must be fitted on the same artists'
        elig = (fa.span_years >= min_span) & ~fa.fallback & ~fb.fallback
        rho = spearmanr(fa.tau[elig], fb.tau[elig]).statistic if elig.sum() >= 3 else None
        out['spearman'][f'{na}-vs-{nb}'] = dict(rho=None if rho is None or np.isnan(rho) else float(rho),
                                                n=int(elig.sum()))
    return out


def cmd_speeds(a):
    featio.check_target(a.out)
    from v3.scripts.csip_full_eval import load_aligned
    df_full, _ = load_set(a.set)
    df_full = df_full.reset_index(drop=True)
    keep = (df_full['split'] == a.split).to_numpy() if 'split' in df_full.columns else np.ones(len(df_full), bool)
    d = df_full[keep].reset_index(drop=True)
    fits = {}
    for name, fdir in a.model:
        t0 = time.time()
        feats = load_aligned(fdir, a.set, df_full)[keep]
        fits[name] = _fit_df(d, feats, 'label', None, n_ref=a.n_ref, min_pairs=a.min_pairs, seed=a.seed)
        print(f'[drift speeds] {name}: {_summary(fits[name])} {time.time() - t0:.0f}s', flush=True)
    res = dict(set=a.set, split=a.split, n_images=int(len(d)), **speeds(fits, a.min_span))
    for k, v in res['spearman'].items():
        print(f'[drift speeds] spearman {k}: {v}')
    for name, m in res['models'].items():
        print(f'[drift speeds] {name}: median tau all {m["median_tau"]} eligible {m["median_tau_eligible"]} '
              f'(n={m["n_eligible"]}), global tau {m["global_tau"]}')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def load_set(name):
    from v3.eval import runner
    return runner.load_set(name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit')
    f.add_argument('--feats', required=True)
    f.add_argument('--subset', required=True)
    f.add_argument('--out', required=True)
    s = sub.add_parser('speeds')
    s.add_argument('--set', default='bench2_b1')
    s.add_argument('--split', choices=('dev', 'test'), default='dev')
    s.add_argument('--model', nargs=2, action='append', required=True, metavar=('NAME', 'FEATS_DIR'))
    s.add_argument('--min-span', type=float, default=4.0)
    s.add_argument('--out', required=True)
    for p in (f, s):
        p.add_argument('--n-ref', type=int, default=2000)
        p.add_argument('--min-pairs', type=int, default=5)
        p.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    cmd_fit(a) if a.cmd == 'fit' else cmd_speeds(a)


if __name__ == '__main__':
    main()
