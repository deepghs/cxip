"""不分画师的画风渐变: 只看图片本身的画风特征。
1) 画风地图: 抽样图片 (每画师最多 25 张) 的画风特征 UMAP 到二维, 铺成方格, 相邻格子画风相近。
2) 测地路径: 在图片 kNN 图上 (不限画师, 边权 = 距离^3, 强烈偏好小步), 在相距最远的画风簇之间走最短路径,
   沿路径按累计距离均匀取 24 张。
节点只用 Danbooru 上 rating g/s 的彩色图 (展示安全, 不必另跑分级模型)。图下标年份, 不标画师。
用法: OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= python -m v3.scripts.style_flow_sdxl_global_gradient \\
          --out /data/neko/cxip_v3/eval/style_flow_sdxl_v1/global_gradient_v1
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from v3.scripts.style_flow_sdxl_extract import fetch
from v3.scripts.style_flow_sdxl_gradient import FONT, thumb
from v3.scripts.style_flow_sdxl_plot import D

N_STRIP, TILE, K = 16, 180, 15


def knn_all(X, k):
    """每个节点取 k 个最近邻 (不含自己)。"""
    n = len(X)
    idx = np.zeros((n, k), np.int64)
    dist = np.zeros((n, k), np.float32)
    for b0 in range(0, n, 4096):
        S = X[b0:b0 + 4096] @ X.T
        S[np.arange(len(S)), np.arange(b0, b0 + len(S))] = -2
        p = np.argpartition(-S, k, axis=1)[:, :k]
        idx[b0:b0 + 4096] = p
        dist[b0:b0 + 4096] = 1 - np.take_along_axis(S, p, 1)
    return idx, dist


def sheet(rows, title, out_fn):
    """rows: [(行标题, [(PIL, 年份)])]"""
    font, font_t = ImageFont.truetype(FONT, 14), ImageFont.truetype(FONT, 20)
    cols = max(len(r[1]) for r in rows)
    H = TILE + 46
    img = Image.new('RGB', (cols * TILE + 24, len(rows) * H + 56), (252, 252, 251))
    dr = ImageDraw.Draw(img)
    dr.text((12, 12), title, fill=(11, 11, 11), font=font_t)
    for r, (lab, tiles) in enumerate(rows):
        y0 = 50 + r * H
        dr.text((12, y0), lab, fill=(82, 81, 78), font=font)
        for c, (im, yr) in enumerate(tiles):
            x0 = 12 + c * TILE
            t = im.copy()
            t.thumbnail((TILE - 8, TILE - 8))
            img.paste(t, (x0 + (TILE - t.width) // 2, y0 + 20 + (TILE - 8 - t.height) // 2))
            dr.text((x0 + TILE // 2 - 16, y0 + TILE + 14), f'{int(yr)}', fill=(120, 119, 114), font=font)
    img.save(out_fn, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows', type=int, default=10)
    ap.add_argument('--cols', type=int, default=16)
    ap.add_argument('--paths', type=int, default=5)
    ap.add_argument('--map-only', action='store_true')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(f'{D}/images_dated_v1.parquet')
    F = np.load(f'{D}/feats_v1_all.npy').astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    snap = pq.read_table('/scratch/anime_tagger/dl/nyanko_danbooru2026/posts-snapshot.parquet',
                         columns=['id', 'rating']).to_pandas().set_index('id').rating
    ok = (~df.noncolor) & df.db_id.notna()
    ok &= df.db_id.map(lambda i: snap.get(int(i), 'x') if pd.notna(i) else 'x').isin(['g', 's'])
    df, X = df[ok.values].reset_index(drop=True), F[ok.values]
    art = pd.factorize(df.artist)[0]
    print('nodes (danbooru g/s color images)', len(df), 'artists', art.max() + 1, flush=True)
    man = pd.read_parquet(f'{D}/manifest_v1.parquet').set_index('path')
    ex = ThreadPoolExecutor(16)

    def load(i):
        r = man.loc[df.path[i]]
        return thumb(fetch(r.shard, int(r.offset), int(r['size']))[1])

    info = {}
    rng = np.random.default_rng(0)
    # ---- 1) 画风地图: UMAP 到 2D, 按秩拉平铺满方格, 每格取离格心最近的一张 ----
    import umap
    sub = df.groupby('artist', group_keys=False).apply(lambda g: g.sample(min(len(g), 25), random_state=0)).index.values
    emb = umap.UMAP(n_neighbors=30, min_dist=0.1, metric='cosine', random_state=0).fit_transform(X[sub])
    rk = np.column_stack([pd.Series(emb[:, j]).rank(pct=True).values for j in range(2)])
    R, C = args.rows, args.cols
    # 每格取落在格内所有点的画风中心点 (与格内其他点平均相似度最高), 让每张图代表它那一片
    cr = np.minimum((rk[:, 0] * C).astype(int), C - 1)
    rr = np.minimum(((1 - rk[:, 1]) * R).astype(int), R - 1)
    cells = []
    for r in range(R):
        for c in range(C):
            m = np.where((rr == r) & (cr == c))[0]
            Xm = X[sub[m]]
            cells.append(sub[m[np.argmax((Xm @ Xm.mean(0)))]])
    thumbs = list(ex.map(load, cells))
    T = 160
    mp = Image.new('RGB', (C * T, R * T), (252, 252, 251))
    for k, im in enumerate(thumbs):
        t = im.copy()
        t.thumbnail((T - 4, T - 4))
        mp.paste(t, ((k % C) * T + (T - t.width) // 2, (k // C) * T + (T - t.height) // 2))
    mp.save(out / 'style_map_v2.jpg', quality=88)
    info['map'] = dict(sampled=int(len(sub)), rows=R, cols=C)
    print('map done', flush=True)

    if args.map_only:
        return
    # ---- 2) 测地路径: 不限画师, 边权 = 距离^3 (强烈偏好小步); 端点 = 相距最远的几对画风簇中心 ----
    from sklearn.cluster import KMeans
    n = len(X)
    idx, dist = knn_all(X, K)
    G = csr_matrix((dist.ravel().astype(np.float64) ** 3 + 1e-9, (np.repeat(np.arange(n), K), idx.ravel())), shape=(n, n))
    G = G.maximum(G.T)
    ncomp, lab = connected_components(G, directed=False)
    main_c = np.bincount(lab).argmax()
    info['graph_main_component'] = float((lab == main_c).mean())
    km = KMeans(12, n_init=4, random_state=0).fit(X[sub])
    cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    inmain = np.where(lab == main_c)[0]
    medoid = [inmain[np.argmax(X[inmain] @ c)] for c in cen]
    Dc = 1 - cen @ cen.T
    order = np.dstack(np.unravel_index(np.argsort(-Dc, axis=None), Dc.shape))[0]
    pairs, usedc = [], set()
    for i, j in order:
        if i < j and i not in usedc and j not in usedc:
            pairs.append((medoid[i], medoid[j]))
            usedc |= {i, j}
        if len(pairs) == args.paths:
            break
    rows = []
    info['paths'] = []
    for k, (a, b) in enumerate(pairs):
        _, pred = dijkstra(G, indices=a, return_predecessors=True)
        path = [b]
        while path[-1] != a:
            path.append(pred[path[-1]])
        path = np.array(path[::-1])
        step = 1 - (X[path[1:]] * X[path[:-1]]).sum(1)
        cum = np.concatenate([[0], np.cumsum(step)])
        pick = list(dict.fromkeys(path[np.argmin(np.abs(cum[:, None] - np.linspace(0, cum[-1], N_STRIP)[None]), 0)]))
        tiles = list(zip(ex.map(load, pick), df.t.values[pick]))
        rows.append((f'路径 {k + 1}: 共 {len(path)} 张图、经过 {len(set(art[path]))} 个画师, 起止距离 {1 - X[a] @ X[b]:.2f}', tiles))
        info['paths'].append(dict(length=int(len(path)), artists=int(len(set(art[path]))), mean_step=float(step.mean()),
                                  end_to_end=float(1 - X[a] @ X[b])))
        print('path', k + 1, len(path), flush=True)
    sheet(rows, '不分画师的画风渐变 · 测地路径: 从一种画风沿最相近的图一步步走到另一种画风, 按画风距离均匀取图', out / 'paths_v2.jpg')
    (out / 'info_v1.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
