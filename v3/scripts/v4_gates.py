"""CSIP v4 G1-G5 门槛表 + 消融对比表 (spec docs/csip_next_plan_2026-10-27_zh.md §1).

用法:
  python -m v3.scripts.v4_gates --results RESULTS_dev.json --ref A0 \
      [--bias NAME=<suite.json | const:I_content,I_char> ...] [--seed-pair A0 A0s1] --out gates.md

RESULTS = bench2_eval 的输出; 门槛表需要 `--refs v3_release kaloscope` 跑出的配对差 (diff['{m}-vs-{r}']).
  门槛表: 每个模型一行, 每格 = 数值 [lo, hi] + 标记; ✓ 通过, ✗ 未通过, ~ CI 跨过判据 (跨 0 或跨阈值, 无结论).
    G1 B1 上 pr_auc/<1y, pr_auc/1-3y, map_at_r/1y 相对 v3_release 的差; B2 上同三项相对 kaloscope 的差 (差的 CI > 0 为 ✓)
    G2 max_cross_f1_loss 及相对 kaloscope 的配对差 (越低越好: CI < 0 为 ✓)
    G3 B1 date_mae 相对 v3_release / kaloscope 的差 (CI < 0 为 ✓); B1 inject_auroc/bad_date 的 CI 对 0.8 (CI 下限 > 0.8 为 ✓)
    G4 B1 / B2 same_char_fpr@fpr1e-3 相对 v3_release 的差 (CI < 0 为 ✓); I_content <= 0.09, I_char <= 0.035 (只有点值)
    G5 B1 recall@1e-3/>=6y 相对 v3_release 的差 (CI 下限 > -0.05 为 ✓, 上限 < -0.05 为 ✗)
  前五列 G1..G5 是每个门槛的汇总: 有 ✗ -> ✗, 否则有 ~ -> ~, 否则 ✓; 没有可判的格子 -> —.
  消融对比表 (相对 --ref): S = mean(B1, B2 的 Δpr_auc/<1y 与 Δpr_auc/1-3y) (点估计), G4 / G5 的关键差;
    给了 --seed-pair A B: 种子噪声 = max(|A − B|, 0.006) (逐指标, 取两个模型在该指标上的点值), |Δ| 小于它的差标 "≈".
    相对 --ref 的差优先取 results 里已有的 diff['{m}-vs-{ref}'] 点估计, 没有就用两个模型点估计之差 (完全等价).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from v3.scripts.bench2_eval import _num

REL, KAL = 'v3_release', 'kaloscope'
B1, B2 = 'bench2_b1', 'bench2_b2'
NOISE_FLOOR = 0.006
I_CONTENT_MAX, I_CHAR_MAX = 0.09, 0.035
AUROC_MIN = 0.8
G5_MIN = -0.05
G1_METRICS = ('pr_auc/<1y', 'pr_auc/1-3y', 'map_at_r/1y')
FPR = 'same_char_fpr@fpr1e-3'
REC6 = 'recall@1e-3/>=6y'
# 没给 --bias 时使用 (仅当该名字在 results 里; 文件不存在则忽略): v3 发布版常数 (spec §1 G4), Kaloscope 的偏置探针
DEFAULT_BIAS = {REL: 'const:0.087,0.031', KAL: '/data/neko/cxip_v3/eval/kaloscope3/bias_proj256.json'}


def _ok(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# ----------------------------------------------------------------------------------------------- 标记
def mark_ci(lo, hi, better: str = 'high', thr: float = 0.0) -> str:
    """CI [lo, hi] 对判据 thr: better='high' (越大越好) lo > thr -> ✓, hi < thr -> ✗; better='low' 反之; 其余 ~.
    任一端无效 -> '' (不标)."""
    if not (_ok(lo) and _ok(hi)):
        return ''
    if better == 'low':
        return '✓' if hi < thr else '✗' if lo > thr else '~'
    return '✓' if lo > thr else '✗' if hi < thr else '~'


def _fmt(d: dict | None, mark: str = '', signed: bool = True) -> str:
    if not d or not _ok(d.get('point')):
        return '—'
    s = _num(d['point'], signed)
    if _ok(d.get('lo')) and _ok(d.get('hi')):
        s += f' [{_num(d["lo"], signed)}, {_num(d["hi"], signed)}]'
    return f'{s} {mark}' if mark else s


# ----------------------------------------------------------------------------------------------- 偏置输入
def load_bias(spec: str) -> tuple[float, float]:
    """'const:Ic,Ichar' 或 JSON 路径 (eval_exp 的 suite.json: result['bias']['content' | 'char']['I'];
    或 Kaloscope 的 bias_*.json: 顶层 content / char) -> (I_content, I_char)"""
    if spec.startswith('const:'):
        a, b = spec[6:].split(',')
        return float(a), float(b)
    p = Path(spec)
    if not p.is_file():
        raise ValueError(f'bias file not found: {spec}')
    d = json.loads(p.read_text())
    d = d.get('bias', d)
    try:
        return float(d['content']['I']), float(d['char']['I'])
    except (KeyError, TypeError) as e:
        raise ValueError(f'{spec}: no content.I / char.I ({e!r})') from e


def parse_bias_args(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        name, _, spec = it.partition('=')
        if not name or not spec:
            raise ValueError(f'--bias expects NAME=<suite.json|const:Ic,Ichar>, got {it!r}')
        out[name] = load_bias(spec)
    return out


# ----------------------------------------------------------------------------------------------- 取数
def _entry(res: dict, s: str, m: str, k: str) -> dict | None:
    return res.get('sets', {}).get(s, {}).get(m, {}).get(k)


def _diff(res: dict, s: str, m: str, r: str, k: str) -> dict | None:
    return res.get('sets', {}).get(s, {}).get('diff', {}).get(f'{m}-vs-{r}', {}).get(k)


def _tt_diff(res: dict, m: str, r: str) -> dict | None:
    return res.get('threshold_transfer', {}).get('diff', {}).get(f'{m}-vs-{r}', {}).get('max_cross_f1_loss')


def delta(res: dict, s: str, m: str, r: str, k: str) -> float | None:
    """m 相对 r 的差的点估计: 优先用已存的配对差, 没有就用点估计之差"""
    d = _diff(res, s, m, r, k)
    if d and _ok(d.get('point')):
        return float(d['point'])
    a, b = _entry(res, s, r, k), _entry(res, s, m, k)
    if a and b and _ok(a.get('point')) and _ok(b.get('point')):
        return float(b['point']) - float(a['point'])
    return None


def seed_noise(res: dict, a: str, b: str, s: str, k: str) -> float:
    """种子噪声 = max(|a − b| (该指标的点值), 0.006)"""
    pa, pb = _entry(res, s, a, k), _entry(res, s, b, k)
    if not (pa and pb and _ok(pa.get('point')) and _ok(pb.get('point'))):
        raise ValueError(f'seed pair {a}/{b}: no {s} {k}')
    return max(abs(float(pa['point']) - float(pb['point'])), NOISE_FLOOR)


# ----------------------------------------------------------------------------------------------- 门槛表
def _glyph(marks: list[str]) -> str:
    marks = [x for x in marks if x]
    return '—' if not marks else '✗' if '✗' in marks else '~' if '~' in marks else '✓'


def gate_row(res: dict, m: str, bias: dict, rel: str = REL, kal: str = KAL) -> tuple[list[str], list[str]]:
    """-> (G1..G5 汇总, 各格文本); 格子顺序见 CELLS"""
    groups = {g: [] for g in ('G1', 'G2', 'G3', 'G4', 'G5')}
    cells = []

    def diff_cell(g, d, better, thr=0.0, ref_name=None):
        if ref_name == m:
            cells.append('(ref)')
            return
        mk = mark_ci(d.get('lo'), d.get('hi'), better, thr) if d else ''
        groups[g].append(mk)
        cells.append(_fmt(d, mk))

    for s, r in ((B1, rel), (B2, kal)):                                   # G1
        for k in G1_METRICS:
            diff_cell('G1', _diff(res, s, m, r, k), 'high', ref_name=r)
    cells.append(_fmt(res.get('threshold_transfer', {}).get(m, {}).get('max_cross_f1_loss'), signed=False))   # G2
    diff_cell('G2', _tt_diff(res, m, kal), 'low', ref_name=kal)
    for r in (rel, kal):                                                  # G3
        diff_cell('G3', _diff(res, B1, m, r, 'date_mae'), 'low', ref_name=r)
    a = _entry(res, B1, m, 'inject_auroc/bad_date')
    mk = mark_ci(a.get('lo'), a.get('hi'), 'high', AUROC_MIN) if a else ''
    groups['G3'].append(mk)
    cells.append(_fmt(a, mk, signed=False))
    for s in (B1, B2):                                                    # G4
        diff_cell('G4', _diff(res, s, m, rel, FPR), 'low', ref_name=rel)
    for v, lim in zip(bias.get(m, (None, None)), (I_CONTENT_MAX, I_CHAR_MAX)):
        if _ok(v):
            mk = '✓' if v <= lim else '✗'
            groups['G4'].append(mk)
            cells.append(f'{v:.3f} {mk}')
        else:
            cells.append('—')
    diff_cell('G5', _diff(res, B1, m, rel, REC6), 'high', G5_MIN, ref_name=rel)   # G5
    return [_glyph(v) for v in groups.values()], cells


CELLS = ('G1 B1 pr_auc/<1y Δ rel', 'G1 B1 pr_auc/1-3y Δ rel', 'G1 B1 map@R/1y Δ rel',
         'G1 B2 pr_auc/<1y Δ kal', 'G1 B2 pr_auc/1-3y Δ kal', 'G1 B2 map@R/1y Δ kal',
         'G2 max_cross_f1_loss', 'G2 Δ kal', 'G3 B1 date_mae Δ rel', 'G3 B1 date_mae Δ kal',
         'G3 B1 inject_auroc/bad_date (>=0.8)', 'G4 B1 same_char_fpr Δ rel', 'G4 B2 same_char_fpr Δ rel',
         'G4 I_content (<=0.09)', 'G4 I_char (<=0.035)', 'G5 B1 recall>=6y Δ rel (>=-0.05)')


def _legend(rel: str, kal: str) -> list[str]:
    return [f'rel = {rel}, kal = {kal}; Δ = 模型 − 参照, 方括号 = 按画师 bootstrap 95% CI; 标记: ✓ 通过, ✗ 未通过, '
            '~ CI 跨过判据 (跨 0 或跨阈值), (ref) = 模型就是参照, — = 缺数据. G1..G5 列是汇总 (有 ✗ -> ✗, 否则有 ~ -> ~).']


def gate_table(res: dict, bias: dict, rel: str = REL, kal: str = KAL) -> str:
    head = ['model', 'G1', 'G2', 'G3', 'G4', 'G5', *CELLS]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '-|' * len(head)]
    for m in res['models']:
        summ, cells = gate_row(res, m, bias, rel, kal)
        lines.append('| ' + ' | '.join([m, *summ, *cells]) + ' |')
    return '\n'.join(lines + [''] + _legend(rel, kal))


# ----------------------------------------------------------------------------------------------- 消融对比表
S_PARTS = tuple((s, k) for s in (B1, B2) for k in ('pr_auc/<1y', 'pr_auc/1-3y'))
ABL_COLS = ('S', 'B1 pr_auc/<1y', 'B1 pr_auc/1-3y', 'B2 pr_auc/<1y', 'B2 pr_auc/1-3y',
            'B1 same_char_fpr', 'B2 same_char_fpr', 'I_content', 'I_char', 'B1 recall>=6y')
_ABL_KEYS = (None, *S_PARTS, (B1, FPR), (B2, FPR), 'I_content', 'I_char', (B1, REC6))


def _s_abs(res: dict, m: str) -> float | None:
    v = [(_entry(res, s, m, k) or {}).get('point') for s, k in S_PARTS]
    return sum(v) / len(v) if all(_ok(x) for x in v) else None


def ablation_rows(res: dict, ref: str, bias: dict, seed_pair: tuple | None = None) -> list[dict]:
    """每个非 ref 模型一行: {'model', 'S', 'cells': [Δ ...], 'noise': [噪声 ...]} (Δ 为 None -> 缺数据; noise 为 None -> 无标记)"""
    noise = [None] * len(ABL_COLS)
    if seed_pair:
        a, b = seed_pair
        sa, sb = _s_abs(res, a), _s_abs(res, b)
        noise[0] = max(abs(sa - sb), NOISE_FLOOR) if sa is not None and sb is not None else None
        for i, key in enumerate(_ABL_KEYS):
            if isinstance(key, tuple):
                noise[i] = seed_noise(res, a, b, *key)
            elif key in ('I_content', 'I_char') and a in bias and b in bias:
                j = 0 if key == 'I_content' else 1
                noise[i] = max(abs(bias[a][j] - bias[b][j]), NOISE_FLOOR)
    rows = []
    for m in res['models']:
        if m == ref:
            continue
        vals = []
        for key in _ABL_KEYS:
            if key is None:
                parts = [delta(res, s, m, ref, k) for s, k in S_PARTS]
                vals.append(sum(parts) / len(parts) if all(p is not None for p in parts) else None)
            elif isinstance(key, tuple):
                vals.append(delta(res, key[0], m, ref, key[1]))
            else:
                j = 0 if key == 'I_content' else 1
                vals.append(bias[m][j] - bias[ref][j] if m in bias and ref in bias else None)
        rows.append(dict(model=m, S=vals[0], cells=vals, noise=noise))
    return rows


def ablation_table(res: dict, ref: str, bias: dict, seed_pair: tuple | None = None) -> str:
    head = ['model', *(c if i else 'S' for i, c in enumerate(ABL_COLS))]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '-|' * len(head)]
    for r in ablation_rows(res, ref, bias, seed_pair):
        cells = []
        for v, nz in zip(r['cells'], r['noise']):
            cells.append('—' if v is None else f'{v:+.4f}' + (' ≈' if nz is not None and abs(v) < nz else ''))
        lines.append('| ' + ' | '.join([r['model'], *cells]) + ' |')
    note = (f'Δ = 模型 − {ref} (点估计); S = mean(B1, B2 的 Δpr_auc/<1y 与 Δpr_auc/1-3y); I_* 的 Δ 为偏置探针值之差.')
    if seed_pair:
        note += (f' ≈ : |Δ| < 种子噪声 = max(|{seed_pair[0]} − {seed_pair[1]}|, {NOISE_FLOOR}) (逐指标), 差异不下结论.')
    else:
        note += ' 未给 --seed-pair, 不做种子噪声标记.'
    return '\n'.join(lines + ['', note])


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--ref', required=True, help='消融对比表的参照模型 (如 A0)')
    ap.add_argument('--bias', action='append', default=[], metavar='NAME=SPEC',
                    help='NAME=<suite.json | const:I_content,I_char>, 可重复')
    ap.add_argument('--seed-pair', nargs=2, metavar=('A0', 'A0S1'))
    ap.add_argument('--release-name', default=REL)
    ap.add_argument('--kaloscope-name', default=KAL)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists() or Path(a.out).is_symlink():
        sys.exit(f'refusing to overwrite existing {a.out}')
    res = json.loads(Path(a.results).read_text())
    names = res['models']
    for n in [a.ref, *(a.seed_pair or [])]:
        if n not in names:
            sys.exit(f'model {n!r} not in results models {names}')
    try:
        bias = parse_bias_args(a.bias)
    except ValueError as e:
        sys.exit(str(e))
    for m, spec in DEFAULT_BIAS.items():
        if m in names and m not in bias and (spec.startswith('const:') or Path(spec).is_file()):
            bias[m] = load_bias(spec)
    md = '\n'.join([
        f'## CSIP v4 gates ({res.get("split", "?")}, n_boot={res.get("n_boot", "?")}, refs={res.get("refs")})', '',
        gate_table(res, bias, a.release_name, a.kaloscope_name), '',
        f'## ablation comparison vs {a.ref}', '', ablation_table(res, a.ref, bias, tuple(a.seed_pair or ())), '',
        'bias (I_content, I_char): ' + ', '.join(f'{m}=({v[0]:.3f}, {v[1]:.3f})' for m, v in bias.items()), ''])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == '__main__':
    main()
