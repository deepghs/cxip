"""SDXL 画师集的画风"流"三维交互图 (plotly): 图 2 = 起点对齐的三维变化空间 + 平均路径 + 风格组; 图 3 = 世界线。

输入: style_flow_sdxl_dates.py 的 images_dated_v1.parquet + feats_v1_all.npy。只用彩色图。
每个画师每年一个画风中心: 以 y+0.5 为中心、σ=1.5 年的高斯加权平均 (权重和 >= 5, 且 1 年内有图), 取最长的连续年段 (>= 5 年)。
画师匿名 (#编号)。
用法: CUDA_VISIBLE_DEVICES= python -m v3.scripts.style_flow_sdxl_plot --out /data/neko/cxip_v3/eval/style_flow_sdxl_v1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

D = '/scratch/sdxl_flow'
SIG, MIN_W, MIN_RUN = 1.5, 5.0, 5
CS = [[0, '#9ec5f4'], [0.25, '#6da7ec'], [0.5, '#3987e5'], [0.75, '#184f95'], [1, '#0d366b']]
SURF, INK, INK2, RULE, ACCENT = '#fcfcfb', '#0b0b0b', '#52514e', '#e0dfd9', '#eb6834'


def trajectories(df, Z):
    traj = {}
    for a, g in df.groupby('artist'):
        t, zz = g.t.values, Z[g.index.values]
        ys, cs = [], []
        for y in range(int(np.floor(t.min())), int(np.floor(t.max())) + 1):
            w = np.exp(-0.5 * ((t - (y + 0.5)) / SIG) ** 2)
            if w.sum() < MIN_W or np.abs(t - (y + 0.5)).min() > 1:
                continue
            c = (w[:, None] * zz).sum(0) / w.sum()
            ys.append(y)
            cs.append(c / np.linalg.norm(c))
        if not ys:
            continue
        ys, cs = np.array(ys), np.stack(cs)
        # 最长连续年段
        br = np.where(np.diff(ys) != 1)[0] + 1
        segs = np.split(np.arange(len(ys)), br)
        s = max(segs, key=len)
        if len(s) >= MIN_RUN:
            traj[a] = (ys[s], cs[s])
    return traj


def scene(xt, yt, zt, zr=1.0):
    def ax(t):
        return dict(title=dict(text=t, font=dict(color=INK2, size=12)), showticklabels=False, gridcolor=RULE,
                    zerolinecolor='#c9c8c2', backgroundcolor=SURF, showbackground=True)
    return dict(xaxis=ax(xt), yaxis=ax(yt), zaxis=ax(zt), aspectmode='manual', aspectratio=dict(x=1, y=1, z=zr),
                bgcolor=SURF)


def lines_trace(items, y0, y1, width, opacity):
    """所有画师合成一条 trace (None 断开), 千条线也流畅。items: [(编号, years, (n,3) 坐标)]"""
    xs, ys, zs, col, txt = [], [], [], [], []
    for i, yr, p in items:
        xs += list(p[:, 0]) + [None]
        ys += list(p[:, 1]) + [None]
        zs += list(p[:, 2]) + [None]
        col += list(yr) + [yr[-1]]
        txt += [f'画师 #{i + 1} · {y}' for y in yr] + ['']
    return go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', opacity=opacity, hoverinfo='text', text=txt, showlegend=False,
                        line=dict(color=col, colorscale=CS, cmin=y0, cmax=y1, width=width))


def colorbar_trace(y0, y1):
    return go.Scatter3d(x=[None], y=[None], z=[None], mode='markers', showlegend=False, hoverinfo='skip',
                        marker=dict(color=[y0], colorscale=CS, cmin=y0, cmax=y1, showscale=True,
                                    colorbar=dict(title=dict(text='年份'), len=0.6, thickness=12, outlinewidth=0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(f'{D}/images_dated_v1.parquet')
    F = np.load(f'{D}/feats_v1_all.npy').astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    m = ~df.noncolor.values
    df, Z = df[m].reset_index(drop=True), F[m]
    traj = trajectories(df, Z)
    names = sorted(traj)
    order = np.random.default_rng(0).permutation(len(names))  # 编号打乱, 与画师名顺序无关
    num = {a: int(order[k]) for k, a in enumerate(names)}
    y0 = min(int(traj[a][0][0]) for a in names)
    y1 = max(int(traj[a][0][-1]) for a in names)
    st = dict(images_color=int(len(df)), artists=len(names), artist_years=int(sum(len(traj[a][0]) for a in names)),
              years=[y0, y1], run_len_median=float(np.median([len(traj[a][0]) for a in names])))

    # ---- 数值: 画师之间 vs 自身每年变化, 净变化方向一致度, 共同方向能量占比 ----
    mean_style = np.stack([traj[a][1].mean(0) for a in names])
    ms = mean_style / np.linalg.norm(mean_style, axis=1, keepdims=True)
    S = ms @ ms.T
    st['between_artist_1mcos'] = float(1 - S[np.triu_indices(len(names), 1)].mean())
    steps = np.concatenate([traj[a][1][1:] - traj[a][1][:-1] for a in names])
    st['yearly_step_1mcos'] = float(np.mean([1 - (traj[a][1][1:] * traj[a][1][:-1]).sum(1).mean() for a in names]))
    mstep = steps.mean(0)
    st['common_dir_energy'] = float(((steps @ (mstep / np.linalg.norm(mstep))) ** 2).sum() / (steps ** 2).sum())
    net = np.stack([(traj[a][1][-1] - traj[a][1][0]) for a in names])
    u = net / np.linalg.norm(net, axis=1, keepdims=True)
    st['net_dir_pairwise_cos'] = float((u @ u.T)[np.triu_indices(len(names), 1)].mean())
    st['coherence_all'] = float(np.linalg.norm(u.mean(0)))
    st['coherence_noise'] = float(1 / np.sqrt(len(names)))

    layout = dict(paper_bgcolor=SURF, margin=dict(l=0, r=0, t=10, b=0), height=760,
                  font=dict(family='-apple-system, "PingFang SC", "Noto Sans CJK SC", sans-serif', color=INK),
                  legend=dict(x=0.01, y=0.98, bgcolor='rgba(252,252,251,0.85)'))

    # ---- 图 2: 起点对齐的三维变化空间 ----
    disp = np.concatenate([traj[a][1] - traj[a][1][0] for a in names])
    pd3 = PCA(3, random_state=0).fit(disp)
    st['fig2_pca_var'] = pd3.explained_variance_ratio_.round(4).tolist()
    P = {a: (traj[a][1] - traj[a][1][0]) @ pd3.components_.T for a in names}
    fig = go.Figure()
    fig.add_trace(lines_trace([(num[a], traj[a][0], P[a]) for a in names], y0, y1, 2, 0.35))
    ends = np.stack([P[a][-1] for a in names])
    fig.add_trace(go.Scatter3d(x=ends[:, 0], y=ends[:, 1], z=ends[:, 2], mode='markers', hoverinfo='skip',
                               showlegend=False, marker=dict(size=2, color=[traj[a][0][-1] for a in names],
                                                             colorscale=CS, cmin=y0, cmax=y1)))

    def bundle(idx, min_n):
        pts = []
        for k in range(0, 40):
            v = [P[names[i]][k] for i in idx if len(P[names[i]]) > k]
            if len(v) < min_n:
                break
            pts.append(np.mean(v, 0))
        return np.stack(pts)
    G = 10
    gl = KMeans(G, n_init=10, random_state=0).fit_predict(mean_style)
    sizes = np.bincount(gl, minlength=G)
    for g in range(G):
        idx = np.where(gl == g)[0]
        p = bundle(idx, 10)
        if len(p) < 3:
            continue
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines', legendgroup='grp',
                                   showlegend=bool(g == 0), name='风格组平均 (粗细 = 人数)', visible='legendonly',
                                   line=dict(color='#256abf', width=2 + 10 * len(idx) / sizes.max()), hoverinfo='text',
                                   text=[f'风格组 {g + 1} ({len(idx)} 人) · 第 {k} 年' for k in range(len(p))]))
    p = bundle(range(len(names)), 30)
    st['mean_path_len_years'] = len(p)
    st['mean_path_end_dist'] = float(np.linalg.norm(p[-1]))
    k = len(p) - 1
    st['spread_at_same_k'] = float(np.sqrt(np.mean([np.sum(P[a][k] ** 2) for a in names if len(P[a]) > k])))
    fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines+markers', name='全体平均 (出道后第 k 年)',
                               line=dict(color=ACCENT, width=9), marker=dict(size=3, color=ACCENT), hoverinfo='text',
                               text=[f'全体平均 · 第 {k} 年' for k in range(len(p))]))
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode='markers', name='起点', marker=dict(size=5, color=INK)))
    fig.add_trace(colorbar_trace(y0, y1))
    fig.update_layout(**layout, scene=scene('变化方向 1', '变化方向 2', '变化方向 3'))
    figs = [fig]

    # ---- 图 3: 世界线 ----
    allc = np.concatenate([traj[a][1] for a in names])
    ally = np.concatenate([traj[a][0] for a in names])
    pa = PCA(2, random_state=0).fit(allc)
    st['fig3_pca_var'] = pa.explained_variance_ratio_.round(4).tolist()
    fig = go.Figure()
    fig.add_trace(lines_trace([(num[a], traj[a][0], np.column_stack([pa.transform(traj[a][1]), traj[a][0]]))
                               for a in names], y0, y1, 2.5, 0.45))
    yy = np.arange(y0, y1 + 1)
    pm = [(y, pa.transform(allc[ally == y].mean(0, keepdims=True))[0]) for y in yy if (ally == y).sum() >= 30]
    pm = np.array([[q[0], q[1], y] for y, q in pm])
    fig.add_trace(go.Scatter3d(x=pm[:, 0], y=pm[:, 1], z=pm[:, 2], mode='lines+markers', name='当年全体画师的平均位置',
                               line=dict(color=ACCENT, width=8), marker=dict(size=3, color=ACCENT), hoverinfo='text',
                               text=[f'全体平均 · {int(y)}' for y in pm[:, 2]]))
    fig.add_trace(colorbar_trace(y0, y1))
    fig.update_layout(**layout, scene=scene('画风主方向 1', '画风主方向 2', '年份', 1.3),
                      scene_camera=dict(eye=dict(x=1.6, y=1.6, z=0.6)))
    figs.append(fig)

    # ---- 群体中心逐年代位移: 同一批画师自身变化能解释多少 ----
    eras = [(2000, 2010, '<2010'), (2010, 2018, '2010-17'), (2018, 2021, '2018-20'), (2021, 2023, '2021-22'),
            (2023, 2027, '2023+')]
    A = np.concatenate([[a] * len(traj[a][0]) for a in names])
    em = []
    for lo, hi, _ in eras:
        msk = (ally >= lo) & (ally < hi)
        em.append({a: allc[msk & (A == a)].mean(0) for a in np.unique(A[msk])})
    dec = []
    for i in range(len(eras) - 1):
        d0, d1 = em[i], em[i + 1]
        if len(d0) < 10:
            continue
        tot = np.mean(list(d1.values()), 0) - np.mean(list(d0.values()), 0)
        both = sorted(set(d0) & set(d1))
        within = np.mean([d1[a] - d0[a] for a in both], 0)
        dec.append(dict(frm=eras[i][2], to=eras[i + 1][2], n0=len(d0), n1=len(d1), stayers=len(both),
                        pop_shift=float(np.linalg.norm(tot)),
                        within_share=float(within @ tot / np.linalg.norm(tot) ** 2)))
    st['era_decomposition'] = dec
    (out / 'stats_v1.json').write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(json.dumps(st, indent=1, ensure_ascii=False))
    for k, f in enumerate(figs):
        f.write_html(out / f'_fig{k + 2}.html', full_html=False, include_plotlyjs=(k == 0),
                     config=dict(displaylogo=False))


if __name__ == '__main__':
    main()
