"""年代工具雏形: 每张图的风格年份 (style_year)、与标注日期的冲突分数 / 标记 (date_conflict)、每画师漂移摘要,
以及按画师的接触表 (只放 Danbooru 分级 g / s 的图).

annotate: 风格年份 = dateest.style_dates 的 top-k 同画师近邻日期加权平均, block = 角色 + 作品标签 (content-controlled:
  同角色 / 同作品的图不当候选, 避免 "画同一部作品" 帮忙估年份); 冲突分数 = dateest.conflict_scores.
  conflict_thr 为 None 时不标记 (date_conflict 全 False); calibrate_conflict_thr 取非 NaN 分数的第 99 百分位 (1% 标记率).
artist_summary: DriftFit -> 每画师一行 (n_points, span_years, tau08, mono_flag, fallback).
接触表: select_artists (跨度 >= min_span 且非 fallback, 按 τ0.8 三分位各取 n/3 个: 快 / 中 / 慢) -> sheet_rows (只 g / s,
  按年份排序, 每个年份最多 max_per_year 张) -> render_sheet (每行一个年份, 每格 cell px, 格下标 year / style_year,
  date_conflict 的图红框).
bench2_date_metrics: 同 bench2.evaluate_set 的 date_mae / inject_auroc/bad_date 点估计 (未加权, 即 bench2 的 W = 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3.eval import bench2, dateest, inject
from v3.eval import timestrata as T

COLUMNS = ['sample_key', 'year', 'date_source', 'medium', 'style_year', 'conflict_score', 'date_conflict']
SHEET_RATINGS = ('g', 's')
SPEEDS = ('fast', 'medium', 'slow')


def _col(df: pd.DataFrame, name: str, default=None):
    return df[name].to_numpy() if name in df.columns else np.full(len(df), default, dtype=object)


def _block(df: pd.DataFrame) -> np.ndarray:
    """角色 + 作品标签 id (作品 id 平移, 与 bench2.evaluate_set 同一构造)"""
    chars = T.tag_ids(bench2._tag_lists(df, 'characters'))
    copys = T.tag_ids(bench2._tag_lists(df, 'copyrights'))
    return np.concatenate([chars, np.where(copys >= 0, copys + chars.max(initial=-1) + 1, -1)], axis=1)


def annotate(df: pd.DataFrame, feats, k: int = 5, temp: float = 10.0, conflict_thr: float | None = None) -> pd.DataFrame:
    """df 与 feats 行对齐; 需要列 sample_key, label, t_year, date_day, family (可缺, 缺则每图一族); 可选 date_source,
    medium, characters, copyrights."""
    df = df.reset_index(drop=True)
    lab, t = df['label'].to_numpy(), df['t_year'].to_numpy(np.float64)
    family = df['family'].to_numpy() if 'family' in df.columns else np.arange(len(df))
    est = dateest.style_dates(feats, lab, t, df['date_day'].to_numpy(), family, k=k, temp=temp,
                              min_candidates=bench2.DATE_KW['min_candidates'], block=_block(df))
    score = dateest.conflict_scores(est, t, lab)
    flag = np.zeros(len(df), bool) if conflict_thr is None else conflict_flags(score, conflict_thr)
    return pd.DataFrame(dict(sample_key=df['sample_key'].to_numpy(), year=t, date_source=_col(df, 'date_source'),
                             medium=_col(df, 'medium'), style_year=est, conflict_score=score, date_conflict=flag),
                        columns=COLUMNS)


def conflict_flags(scores, thr: float) -> np.ndarray:
    """date_conflict 规则: 分数 > thr (NaN 不标记)"""
    return np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf) > thr


def reliable_dates(df: pd.DataFrame) -> np.ndarray:
    """可靠日期掩码 (同 bench2.evaluate_set): 有来源且不是 upload 兜底日期"""
    src = df['date_source']
    return (src.notna() & (src != bench2.UPLOAD_SOURCE)).to_numpy()


def calibrate_conflict_thr(scores) -> float:
    """非 NaN 分数的第 99 百分位 (1% 标记率; spec §8 留给实施者的值)"""
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    if not len(s):
        raise ValueError('no finite conflict scores')
    return float(np.percentile(s, 99))


def artist_summary(fit) -> pd.DataFrame:
    return pd.DataFrame(dict(artist=np.asarray(fit.artists).astype(str), n_points=np.asarray(fit.n_points),
                             span_years=np.asarray(fit.span_years), tau08=np.asarray(fit.tau, dtype=np.float64),
                             mono_flag=np.asarray(fit.mono_flag, dtype=bool),
                             fallback=np.asarray(fit.fallback, dtype=bool)))


def bench2_date_metrics(df_full: pd.DataFrame, feats_full, split: str | None, set_name: str,
                        inject_dir=bench2.BENCH / 'inject') -> dict:
    """bench2.evaluate_set 的 date_mae 和 inject_auroc/bad_date 点估计 (画师权重全 1: 即 bench2 的 point).
    df_full / feats_full: 过滤 split 之前的全部行 (注入文件夹可含另一 split 的图). 无 bad_date 注入文件时对应值为 None."""
    df_full = df_full.reset_index(drop=True)
    df_full = df_full.assign(family=bench2._family_codes(df_full))
    keep = (df_full['split'] == split).to_numpy() if split and 'split' in df_full.columns else np.ones(len(df_full), bool)
    d = df_full[keep].reset_index(drop=True)
    f_full = np.asarray(feats_full)
    uniq, lab = np.unique(d['label'].to_numpy(), return_inverse=True)
    lab, A = lab.astype(np.int64), len(uniq)
    t = d['t_year'].to_numpy(np.float64)
    reliable = reliable_dates(d)
    est = dateest.style_dates(f_full[keep], lab, t, d['date_day'].to_numpy(), d['family'].to_numpy(), **bench2.DATE_KW)
    s, c = dateest.per_artist_mean(dateest.date_errors(est, t, reliable), lab, A)
    out = dict(date_mae=float(s.sum() / c.sum()) if c.sum() > 0 else None, n_date_images=int(c.sum()))
    fo, st = bench2._load_inject(inject_dir, set_name, df_full, uniq)['bad_date']
    out['inject_auroc/bad_date'] = None
    if fo is not None:
        sc = inject.date_conflict_scores(f_full, fo, df_full)
        _, au = inject.folder_auroc(sc, fo, return_ids=True)
        au = au[np.isfinite(au)]
        out['inject_auroc/bad_date'] = float(au.mean()) if len(au) else None
        out['inject_n_folders'] = int(len(au))
    return out


# ------------------------------------------------------------------------------------------------ 接触表
def select_artists(art: pd.DataFrame, n: int = 9, min_span: float = 6.0, seed: int = 0) -> pd.DataFrame:
    """art: artist_summary 的输出 (可预先按其他条件过滤). 合格 = span_years >= min_span, 非 fallback, τ 有限;
    按 τ0.8 升序分三份 (小 τ = 漂移快), 各随机取 n/3 个 (n 不整除时前几份多一个), 返回带 speed 列的行 (快 / 中 / 慢)."""
    ok = art[(art['span_years'] >= min_span) & ~art['fallback'] & np.isfinite(art['tau08'])]
    ok = ok.sort_values(['tau08', 'artist'], kind='stable').reset_index(drop=True)
    if len(ok) < n:
        raise ValueError(f'only {len(ok)} eligible artists for {n} sheets')
    rng = np.random.default_rng(seed)
    picks = []
    for i, (part, name) in enumerate(zip(np.array_split(np.arange(len(ok)), 3), SPEEDS)):
        m = n // 3 + (i < n % 3)
        if len(part) < m:
            raise ValueError(f'{name} tertile has only {len(part)} artists')
        sel = np.sort(rng.choice(part, m, replace=False))
        picks.append(ok.iloc[sel].assign(speed=name))
    return pd.concat(picks, ignore_index=True)


def sheet_rows(df: pd.DataFrame, max_per_year: int = 8, seed: int = 0) -> pd.DataFrame:
    """一个画师的图 (需要 rating, year; date_conflict 可缺) -> 只留 g / s, 每个整数年最多 max_per_year 张:
    date_conflict 的图优先保留, 剩余名额固定种子随机取; 按 year 升序. 被丢掉的冲突图数记在 .attrs['n_conflict_dropped']."""
    d = df[df['rating'].isin(SHEET_RATINGS)].reset_index(drop=True)
    conflict = d['date_conflict'].to_numpy(bool) if 'date_conflict' in d.columns else np.zeros(len(d), bool)
    rng = np.random.default_rng(seed)
    yr = np.floor(d['year'].to_numpy()).astype(int)
    keep, dropped = [], 0
    for y in np.unique(yr):
        idx = np.flatnonzero(yr == y)
        if len(idx) > max_per_year:
            c, rest = idx[conflict[idx]], idx[~conflict[idx]]
            if len(c) >= max_per_year:
                pick = np.sort(rng.choice(c, max_per_year, replace=False))
            else:
                pick = np.sort(np.r_[c, rng.choice(rest, max_per_year - len(c), replace=False)])
            dropped += int(conflict[idx].sum() - conflict[pick].sum())
            idx = pick
        keep.extend(idx)
    out = d.iloc[keep].sort_values('year', kind='stable').reset_index(drop=True)
    out.attrs['n_conflict_dropped'] = dropped
    return out


def _fmt(x) -> str:
    """截断到 0.1 年 (不四舍五入: 2012.97 显示 2012.9, 与所在行的整数年一致)"""
    return '-' if x is None or not np.isfinite(x) else f'{np.floor(x * 10 + 1e-9) / 10:.1f}'


def render_sheet(rows: pd.DataFrame, images: list, title: str, cell: int = 160, label_h: int = 20, margin: int = 54,
                 title_h: int = 30, frame: int = 4, font_size: int = 13):
    """rows (sheet_rows 的输出, 与 images 一一对应) -> PIL RGB. 每行一个整数年份 (左侧标年份), 每格 cell px 的方图
    (等比缩放, 灰底居中), 格下标 'year / style_year', date_conflict 的格红框."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=font_size)
    yr = np.floor(rows['year'].to_numpy()).astype(int)
    years = sorted(set(yr.tolist()))
    ncol = max(int((yr == y).sum()) for y in years)
    rh = cell + label_h + 6
    sheet = Image.new('RGB', (margin + ncol * (cell + 6) + 6, title_h + len(years) * rh + 6), 'white')
    dr = ImageDraw.Draw(sheet)
    dr.text((6, 6), title, fill='black', font=font)
    for r, y in enumerate(years):
        y0 = title_h + r * rh
        dr.text((6, y0 + cell // 2 - font_size // 2), str(y), fill='black', font=font)
        for c, i in enumerate(np.flatnonzero(yr == y)):
            x0 = margin + c * (cell + 6)
            im = images[i].convert('RGB')
            im.thumbnail((cell, cell))
            tile = Image.new('RGB', (cell, cell), (235, 235, 235))
            tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
            sheet.paste(tile, (x0, y0))
            if bool(rows['date_conflict'].iloc[i]):
                dr.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(220, 0, 0), width=frame)
            dr.text((x0, y0 + cell + 2), f"{_fmt(rows['year'].iloc[i])} / {_fmt(rows['style_year'].iloc[i])}",
                    fill='black', font=font)
    return sheet
