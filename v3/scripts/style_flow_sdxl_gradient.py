"""画风渐变图: 把一个画师的图按画风距离排成一条线 (谱排序: 高斯核相似度图的 Fiedler 向量), 均匀取 36 张拼成接触表。
排序只看画风特征, 不看时间; 每张图下标年份, 用来对照"画风顺序"和"时间顺序"是否一致。
展示图只用 g/s: Danbooru 图按快照 rating, 其他图用 imgutils anime_rating == 'safe'。画师匿名 (#编号, 同 3D 页面)。
用法: CUDA_VISIBLE_DEVICES= python -m v3.scripts.style_flow_sdxl_gradient --ids 570 --top 5 \\
          --out /data/neko/cxip_v3/eval/style_flow_sdxl_v1/gradient_v1
"""
import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from scipy.linalg import eigh
from scipy.stats import spearmanr

from v3.scripts.style_flow_sdxl_extract import fetch
from v3.scripts.style_flow_sdxl_plot import D

EVAL = '/data/neko/cxip_v3/eval/style_flow_sdxl_v1'
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
N_SHOW, COLS, TILE = 36, 12, 200


def spectral_order(X):
    S = X @ X.T
    d = 1 - S
    tau = np.median(d[np.triu_indices(len(X), 1)]) / 2
    W = np.exp(-d / tau)
    np.fill_diagonal(W, 0)
    deg = W.sum(1)
    L = np.diag(deg) - W
    _, vec = eigh(L, np.diag(deg), subset_by_index=[1, 1])  # 广义特征: 归一化割的 Fiedler 向量
    return np.argsort(vec[:, 0])


def end_gap(X, order):
    k = max(3, len(order) // 10)
    a, b = X[order[:k]].mean(0), X[order[-k:]].mean(0)
    return float(1 - a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def thumb(b):
    im = Image.open(io.BytesIO(b))
    im.draft('RGB', (TILE * 2, TILE * 2))
    if im.mode in ('RGBA', 'LA', 'P'):
        rgba = im.convert('RGBA')
        bg = Image.new('RGB', rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        im = bg
    im = im.convert('RGB')
    im.thumbnail((TILE * 2, TILE * 2))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', type=int, nargs='*', default=[])
    ap.add_argument('--top', type=int, default=5, help='另外挑画风两端差距最大的 N 个画师')
    ap.add_argument('--min-images', type=int, default=150)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = json.load(open(f'{EVAL}/names_private.json'))
    num = {a: int(k) for k, a in names.items()}
    df = pd.read_parquet(f'{D}/images_dated_v1.parquet')
    F = np.load(f'{D}/feats_v1_all.npy').astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    keep = (~df.noncolor.values) & df.artist.isin(num).values
    df, F = df[keep].reset_index(drop=True), F[keep]

    gaps = {}
    for a, g in df.groupby('artist'):
        if len(g) >= args.min_images:
            X = F[g.index.values]
            gaps[a] = end_gap(X, spectral_order(X))
    chosen = [names[str(i)] for i in args.ids]
    chosen += [a for a, _ in sorted(gaps.items(), key=lambda kv: -kv[1]) if a not in chosen][:args.top]
    print('end-gap percentiles of chosen:', {num[a]: round(float(np.mean(np.array(list(gaps.values())) < gaps.get(a, 0))), 2)
                                             for a in chosen})

    man = pd.read_parquet(f'{D}/manifest_v1.parquet').set_index('path')
    snap = pq.read_table('/scratch/anime_tagger/dl/nyanko_danbooru2026/posts-snapshot.parquet',
                         columns=['id', 'rating']).to_pandas().set_index('id').rating
    from imgutils.validate import anime_rating
    font = ImageFont.truetype(FONT, 15)
    font_t = ImageFont.truetype(FONT, 22)
    summary = []
    for a in chosen:
        g = df[df.artist == a]
        X = F[g.index.values]
        order = spectral_order(X)
        rows = g.iloc[order].reset_index(drop=True)
        rho = spearmanr(np.arange(len(rows)), rows.t.values).statistic
        # 方向统一: 让排序左端偏早
        if rho < 0:
            rows = rows.iloc[::-1].reset_index(drop=True)
            rho = -rho
        db_ok = rows.db_id.map(lambda i: snap.get(int(i), 'x') in ('g', 's') if pd.notna(i) else None)

        def load(i):
            r = man.loc[rows.path[i]]
            _, b = fetch(r.shard, int(r.offset), int(r['size']))
            return thumb(b)
        # 目标秩均匀分布; 每个目标就近找一张 g/s 图
        targets = np.linspace(0, len(rows) - 1, N_SHOW).round().astype(int)
        picked, used = [], set()
        with ThreadPoolExecutor(16) as ex:
            for tg in targets:
                for off in sorted(range(-len(rows), len(rows)), key=abs):
                    i = tg + off
                    if not (0 <= i < len(rows)) or i in used or db_ok[i] is False:
                        continue
                    im = ex.submit(load, i).result()
                    if db_ok[i] is None and anime_rating(im)[0] != 'safe':
                        used.add(i)
                        continue
                    used.add(i)
                    picked.append((i, im))
                    break
        H = TILE + 24
        nrow = int(np.ceil(len(picked) / COLS))
        sheet = Image.new('RGB', (COLS * TILE + 24, nrow * H + 64), (252, 252, 251))
        dr = ImageDraw.Draw(sheet)
        dr.text((12, 14), f'画师 #{num[a]} · 按画风排序 (左上 → 右下) · {len(rows)} 张中均匀取 {len(picked)} 张 · '
                          f'排序与时间的秩相关 {rho:.2f}', fill=(11, 11, 11), font=font_t)
        for k, (i, im) in enumerate(picked):
            x0, y0 = 12 + (k % COLS) * TILE, 56 + (k // COLS) * H
            t = im.copy()
            t.thumbnail((TILE - 8, TILE - 8))
            sheet.paste(t, (x0 + (TILE - t.width) // 2, y0 + (TILE - 8 - t.height) // 2))
            yr = rows.t[i]
            lab = f'{int(yr)}' + ('*' if rows.clamped[i] else '')
            dr.text((x0 + TILE // 2 - 18, y0 + TILE - 6), lab, fill=(82, 81, 78), font=font)
        fn = out / f'gradient_{num[a]:04d}.jpg'
        sheet.save(fn, quality=90)
        summary.append(dict(id=num[a], n=len(rows), shown=len(picked), rho_order_time=round(float(rho), 3),
                            end_gap=round(gaps.get(a, end_gap(X, order)), 3), file=fn.name))
        print(summary[-1], flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
