"""把 style_flow_sdxl_plot.py 的两张三维图和统计拼成一个自包含 HTML 页面。
用法: python -m v3.scripts.style_flow_sdxl_page --dir /data/neko/cxip_v3/eval/style_flow_sdxl_v1 --notes notes.html
--notes: 页面底部"结论"的 HTML 片段 (看完数字后手写)。
"""
import argparse
import json
from pathlib import Path

CSS = '''body { margin:0; background:#fcfcfb; color:#0b0b0b; font:15px/1.6 -apple-system,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif; }
.wrap { padding:28px 32px 60px; max-width:1240px; margin:0 auto; }
h1 { font-size:22px; margin:0 0 6px; } .sub { color:#52514e; margin:0 0 22px; }
.card3 { background:#f3f2ee; border:1px solid #e0dfd9; border-radius:10px; overflow:hidden; margin-bottom:24px; }
.plot { background:#fcfcfb; } .body { padding:14px 18px 16px; } .body h2 { font-size:17px; margin:0 0 6px; }
.body p { margin:4px 0; } .label { font-size:12px; color:#52514e; margin-top:10px; letter-spacing:.04em; }
.note { padding:14px 18px; border-left:3px solid #2a78d6; background:#f3f2ee; margin-bottom:18px; }
ul { margin:2px 0 0 18px; padding:0; }
table { border-collapse:collapse; margin-top:6px; font-size:14px; } td, th { padding:3px 12px 3px 0; text-align:left; }
th { color:#52514e; font-weight:normal; } td.num { font-variant-numeric:tabular-nums; text-align:right; }'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--notes', required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    st = json.loads((d / 'stats_v1.json').read_text())
    f2, f3 = (d / '_fig2.html').read_text(), (d / '_fig3.html').read_text()
    v2 = st['fig2_pca_var']
    v3 = st['fig3_pca_var']
    rows = ''.join(f'<tr><td>{e["frm"]} → {e["to"]}</td><td class="num">{e["n0"]} → {e["n1"]}</td>'
                   f'<td class="num">{e["stayers"]}</td><td class="num">{e["pop_shift"]:.3f}</td>'
                   f'<td class="num">{100 * e["within_share"]:.0f}%</td></tr>' for e in st['era_decomposition'])
    page = f'''<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>画风流：SDXL 画师集 · 三维视图</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>画风"流"：SDXL 画师集 · 三维视图</h1>
<p class="sub">数据: dghs-wip/SDXL_large_modified_private, 每个画师每个年代文件夹最多取 120 张, 只用彩色图, 共 {st["images_color"]:,} 张。
每个画师每年取一个画风中心 (±1.5 年加权平滑), 只保留连续 5 年以上的画师: {st["artists"]} 个画师、{st["artist_years"]:,} 个"画师 × 年份"点,
{st["years"][0]}-{st["years"][1]}。特征: AnimeCSIP v3 发布版。画师均匿名编号。可拖动旋转、滚轮缩放, 悬停看编号和年份。</p>
<div class="card3"><div class="plot">{f2}</div><div class="body">
<h2>图 2. 三维变化空间：起点对齐 + 平均路径</h2>
<p>三个轴是"画风变化量"最大的三个方向 (分别占 {100 * v2[0]:.1f}% / {100 * v2[1]:.1f}% / {100 * v2[2]:.1f}%)。所有画师从同一个黑点出发,
细线颜色由浅到深是年份。橙色粗线是全体画师按"出道后第几年"的平均位置; 图例里点开"风格组平均", 可以叠加 10 个风格组各自的平均路径 (粗细 = 人数)。</p>
<div class="label">怎么看</div>
<p>细线四散 = 各自扩散; 橙线往一个方向持续走 = 共同漂移。第 {st["mean_path_len_years"] - 1} 年时, 橙线离起点 {st["mean_path_end_dist"]:.2f},
而单个画师离起点的典型距离是 {st["spread_at_same_k"]:.2f} (均方根)。</p></div></div>
<div class="card3"><div class="plot">{f3}</div><div class="body">
<h2>图 3. 世界线：原位置 + 年份竖轴</h2>
<p>不对齐起点, 每个画师在自己真实的画风位置上随年份往上长出一根线。横向两个方向是所有画风点的前两个主方向 (分别占 {100 * v3[0]:.1f}% / {100 * v3[1]:.1f}%)。
橙线是每年全体在场画师的平均位置。</p>
<div class="label">怎么看</div>
<p>线和线之间的距离 = 画师之间的差别; 单根线的弯曲 = 画师自己的变化。橙线的移动既包括画师自己在变, 也包括"每年在场的是哪批画师"在变 (见下表)。</p></div></div>
<div class="note"><b>数字</b>
<table><tr><th>不同画师之间的平均距离 (1 - cos)</th><td class="num">{st["between_artist_1mcos"]:.3f}</td></tr>
<tr><th>同一画师相邻两年的平均距离</th><td class="num">{st["yearly_step_1mcos"]:.3f}</td></tr>
<tr><th>每年变化中落在共同方向上的能量占比</th><td class="num">{100 * st["common_dir_energy"]:.1f}%</td></tr>
<tr><th>画师净变化方向两两的平均 cos (0 = 各走各的)</th><td class="num">{st["net_dir_pairwise_cos"]:.3f}</td></tr>
<tr><th>全体净变化方向的一致度 (纯噪声约 {st["coherence_noise"]:.3f})</th><td class="num">{st["coherence_all"]:.3f}</td></tr></table>
<p style="margin-top:10px">相邻年代之间群体中心的位移, 其中有多少能由"两个年代都在场的同一批画师"自身的变化解释:</p>
<table><tr><th>年代</th><th>画师数</th><th>两代都在</th><th>群体位移</th><th>自身变化占</th></tr>{rows}</table></div>
<div class="note"><b>结论</b>{Path(args.notes).read_text()}</div>
<div class="note"><b>数据说明</b><ul>
<li>定年: Danbooru 图到 Danbooru 全量快照查 id, 有原发时间 (Twitter / Pixiv) 用原发, 否则用上传时间; 其他图先看文件名里的 Twitter / Pixiv id, 再看文件记录 (tar 里的修改时间)。所有日期都夹到所在文件夹的年份范围里。来源占比: Danbooru 原发 35%、Danbooru 上传 23%、文件名 id 22%、文件记录 20%; 被夹取的 14% (2010s 文件夹 61%、2017s 30%、2020s 23%、2022s 14%、new 4%)。</li>
<li>黑白稿过滤: Danbooru 图按 tag; 其他图按彩色度阈值, 和 tag 的一致率不高, 有些彩色漫画格子会混进来。</li>
</ul></div>
</div></body></html>'''
    (d / 'style_flow_3d_sdxl_v1.html').write_text(page)
    print(len(page) // 1024, 'KB')


if __name__ == '__main__':
    main()
