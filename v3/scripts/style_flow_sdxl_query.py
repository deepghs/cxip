"""把一张新图放进 SDXL 画风"世界线"图 (图 3) 里: CPU 上提 CSIP v3 特征, 投到图 3 同一组主方向, 竖轴 = 给定日期。
同时在完整特征空间里找最近的画师 (画师 × 年份 画风中心) 和最近的图片, 最近画师的世界线在图里高亮。
用法: CUDA_VISIBLE_DEVICES= python -m v3.scripts.style_flow_sdxl_query --image q.jpg --date 2025.84 \\
          --out /data/neko/cxip_v3/eval/style_flow_sdxl_v1/query_v1
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.decomposition import PCA
from transformers import AutoImageProcessor, AutoModel

from v3.scripts.style_flow_sdxl_extract import fetch
from v3.scripts.style_flow_sdxl_global_gradient import sheet
from v3.scripts.style_flow_sdxl_gradient import thumb
from v3.scripts.style_flow_sdxl_plot import ACCENT, D, INK, SURF, colorbar_trace, lines_trace, scene, trajectories

EVAL = '/data/neko/cxip_v3/eval/style_flow_sdxl_v1'
MODEL = '/data/neko/cxip_v3/release/AnimeCSIP-v3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--date', type=float, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--top', type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.float32).eval()
    proc = AutoImageProcessor.from_pretrained(MODEL, trust_remote_code=True)
    with torch.no_grad():
        q = model.get_image_features(proc([Image.open(args.image)])['pixel_values'], normalize=False)[0].numpy()
    q /= np.linalg.norm(q)

    df = pd.read_parquet(f'{D}/images_dated_v1.parquet')
    F = np.load(f'{D}/feats_v1_all.npy').astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    m = ~df.noncolor.values
    df, Z = df[m].reset_index(drop=True), F[m]
    traj = trajectories(df, Z)
    names = json.load(open(f'{EVAL}/names_private.json'))
    num = {a: int(k) for k, a in names.items()}
    tn = sorted(traj)
    y0, y1 = min(int(traj[a][0][0]) for a in tn), max(int(traj[a][0][-1]) for a in tn)
    allc = np.concatenate([traj[a][1] for a in tn])
    ally = np.concatenate([traj[a][0] for a in tn])
    pa = PCA(2, random_state=0).fit(allc)  # 与 style_flow_sdxl_plot 图 3 相同
    qp = pa.transform(q[None])[0]

    # ---- 最近画师 (取该画师各年画风中心里和查询图最像的一年) ----
    best = {a: (float((traj[a][1] @ q).max()), int(traj[a][0][(traj[a][1] @ q).argmax()])) for a in tn}
    rank = sorted(best.items(), key=lambda kv: -kv[1][0])
    top = [a for a, _ in rank[:args.top]]
    # 参照: 一张图和它自己画师当年画风中心的典型相似度
    ref = []
    rng = np.random.default_rng(0)
    for a in rng.choice(tn, 300, replace=False):
        g = df[df.artist == a]
        ys, cs = traj[a]
        for i in rng.choice(g.index.values, min(5, len(g)), replace=False):
            k = np.argmin(np.abs(ys + 0.5 - df.t[i]))
            ref.append(float(Z[i] @ cs[k]))
    ref = np.array(ref)
    sims_all = np.array([v[0] for _, v in rank])
    res = dict(query_xy=qp.round(4).tolist(), date=args.date,
               nearest_artists=[dict(id=num[a], name=a, sim=round(best[a][0], 3), year=best[a][1]) for a in top],
               nearest_sim_percentile_vs_own_artist=round(float((ref < best[top[0]][0]).mean()), 3),
               own_artist_sim_median=round(float(np.median(ref)), 3),
               all_artist_best_sim_median=round(float(np.median(sims_all)), 3))
    # 投影后离查询点最近的画师 (图上看起来近, 不一定真近)
    pos = {a: pa.transform(traj[a][1]) for a in tn}
    d2 = sorted(tn, key=lambda a: np.min(np.linalg.norm(pos[a] - qp, axis=1)))
    res['nearest_in_2d_projection'] = [dict(id=num[a], name=a, full_space_rank=[r[0] for r in rank].index(a) + 1) for a in d2[:5]]

    # ---- 图 3 + 查询点 ----
    fig = go.Figure()
    fig.add_trace(lines_trace([(num[a] - 1, traj[a][0], np.column_stack([pos[a], traj[a][0]])) for a in tn if a not in top],
                              y0, y1, 2, 0.25))
    for k, a in enumerate(top):
        p = pos[a]
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=traj[a][0], mode='lines', name=f'最近画师 #{num[a]} (相似度 {best[a][0]:.2f})',
                                   line=dict(color=INK if k == 0 else '#52514e', width=7 if k == 0 else 4),
                                   text=[f'画师 #{num[a]} · {y}' for y in traj[a][0]], hoverinfo='text'))
    yy = np.arange(y0, y1 + 1)
    pm = np.array([[*pa.transform(allc[ally == y].mean(0, keepdims=True))[0], y] for y in yy if (ally == y).sum() >= 30])
    fig.add_trace(go.Scatter3d(x=pm[:, 0], y=pm[:, 1], z=pm[:, 2], mode='lines', name='当年全体画师的平均位置',
                               line=dict(color=ACCENT, width=5), hoverinfo='skip'))
    fig.add_trace(go.Scatter3d(x=[qp[0]], y=[qp[1]], z=[args.date], mode='markers', name='这张图',
                               marker=dict(size=9, color=ACCENT, symbol='diamond', line=dict(color=INK, width=2)),
                               text=[f'这张图 · {args.date:.2f}'], hoverinfo='text'))
    fig.add_trace(go.Scatter3d(x=[qp[0], qp[0]], y=[qp[1], qp[1]], z=[y0, args.date], mode='lines', showlegend=False,
                               line=dict(color=ACCENT, width=2, dash='dash'), hoverinfo='skip'))
    fig.add_trace(colorbar_trace(y0, y1))
    fig.update_layout(paper_bgcolor=SURF, margin=dict(l=0, r=0, t=10, b=0), height=780,
                      font=dict(family='-apple-system, "PingFang SC", "Noto Sans CJK SC", sans-serif', color=INK),
                      legend=dict(x=0.01, y=0.98, bgcolor='rgba(252,252,251,0.85)'),
                      scene=scene('画风主方向 1', '画风主方向 2', '年份', 1.3),
                      scene_camera=dict(eye=dict(x=1.6, y=1.6, z=0.6)))
    fig.write_html(out / 'query_worldline_v1.html', include_plotlyjs=True, config=dict(displaylogo=False))

    # ---- 最近的图片 (每个画师最多一张, 只展示 Danbooru g/s) ----
    snap = pq.read_table('/scratch/anime_tagger/dl/nyanko_danbooru2026/posts-snapshot.parquet',
                         columns=['id', 'rating']).to_pandas().set_index('id').rating
    s = Z @ q
    order = np.argsort(-s)
    pick, seen = [], set()
    for i in order:
        if df.artist[i] in seen or pd.isna(df.db_id[i]) or snap.get(int(df.db_id[i]), 'x') not in ('g', 's'):
            continue
        seen.add(df.artist[i])
        pick.append(i)
        if len(pick) == 12:
            break
    man = pd.read_parquet(f'{D}/manifest_v1.parquet').set_index('path')

    def load(i):
        r = man.loc[df.path[i]]
        return thumb(fetch(r.shard, int(r.offset), int(r['size']))[1])
    with ThreadPoolExecutor(12) as ex:
        ims = list(ex.map(load, pick))
    qi = thumb(open(args.image, 'rb').read())
    sheet([('这张图', [(qi, args.date)]),
           ('最像的图 (每个画师一张, 左 → 右 越来越不像)', list(zip(ims, df.t.values[pick])))],
          '和这张图画风最近的图片', out / 'nearest_images_v1.jpg')
    res['nearest_images'] = [dict(id=num.get(df.artist[i]), name=df.artist[i], sim=round(float(s[i]), 3), year=round(float(df.t[i]), 1))
                             for i in pick]
    (out / 'result_v1.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
