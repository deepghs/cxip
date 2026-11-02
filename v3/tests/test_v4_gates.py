"""v4_gates: G1-G5 gate table + ablation table (synthetic results dicts only; no real data)"""
import json

import pytest

from v3.scripts import v4_gates as G

REL, KAL = 'v3_release', 'kaloscope'
METRICS = ('pr_auc/<1y', 'pr_auc/1-3y', 'map_at_r/1y', 'date_mae', 'inject_auroc/bad_date',
           'same_char_fpr@fpr1e-3', 'recall@1e-3/>=6y')


def _d(point, lo=None, hi=None):
    return dict(point=point, lo=point - 0.01 if lo is None else lo, hi=point + 0.01 if hi is None else hi, n_valid=100,
                p_gt0=0.5)


def _results(models, diffs=None, points=None):
    """models: list of names; diffs: {(set, 'm-vs-r', metric): entry}; points: {(set, model, metric): value}"""
    sets = {}
    for s in ('bench2_b1', 'bench2_b2'):
        sets[s] = {m: {k: dict(point=(points or {}).get((s, m, k), 0.5), lo=0.4, hi=0.6, n_valid=100) for k in METRICS}
                   for m in models}
        sets[s]['diff'] = {}
    for (s, key, k), v in (diffs or {}).items():
        sets[s]['diff'].setdefault(key, {})[k] = v
    tt = {m: {'max_cross_f1_loss': dict(point=0.2, lo=0.18, hi=0.22, n_valid=100)} for m in models}
    tt['diff'] = {}
    return dict(split='dev', models=models, refs=[REL, KAL], sets=sets, threshold_transfer=tt)


def _good_diffs(m):
    """every gate cell of model m passes with a CI that excludes 0 (or the threshold)"""
    d = {}
    for r, s in ((REL, 'bench2_b1'), (KAL, 'bench2_b2')):
        for k in ('pr_auc/<1y', 'pr_auc/1-3y', 'map_at_r/1y'):
            d[(s, f'{m}-vs-{r}', k)] = _d(0.03, 0.02, 0.04)
    for r in (REL, KAL):
        d[('bench2_b1', f'{m}-vs-{r}', 'date_mae')] = _d(-0.5, -0.6, -0.4)
    for s in ('bench2_b1', 'bench2_b2'):
        d[(s, f'{m}-vs-{REL}', 'same_char_fpr@fpr1e-3')] = _d(-0.001, -0.002, -0.0005)
    d[('bench2_b1', f'{m}-vs-{REL}', 'recall@1e-3/>=6y')] = _d(0.0, -0.01, 0.01)
    return d


def _mk(diffs, extra_tt=None, auroc=(0.85, 0.82, 0.88)):
    r = _results(['x', REL, KAL], diffs, points={})
    r['sets']['bench2_b1']['x']['inject_auroc/bad_date'] = dict(point=auroc[0], lo=auroc[1], hi=auroc[2], n_valid=100)
    r['threshold_transfer']['diff'][f'x-vs-{KAL}'] = {'max_cross_f1_loss': _d(-0.02, -0.03, -0.01)}
    r['threshold_transfer']['diff'].update(extra_tt or {})
    return r


BIAS = {'x': (0.08, 0.03), REL: (0.087, 0.031), KAL: (0.17, 0.049)}


def _row(md, model):
    for ln in md.splitlines():
        if ln.startswith(f'| {model} |'):
            return ln
    raise AssertionError(f'no row {model}\n{md}')


def _cells(md, model):
    """{column header: cell text} of the first (gate) table row of `model`"""
    lines = md.splitlines()
    hdr = [c.strip() for c in lines[0].strip('|').split('|')]
    cells = [c.strip() for c in _row(md, model).strip('|').split('|')]
    return dict(zip(hdr, cells))


def _with(d, key, entry):
    d = dict(d)
    d[key] = entry
    return d


def test_mark_ci_directions():
    assert G.mark_ci(0.01, 0.03) == '✓' and G.mark_ci(-0.03, -0.01) == '✗' and G.mark_ci(-0.01, 0.02) == '~'
    assert G.mark_ci(-0.03, -0.01, better='low') == '✓' and G.mark_ci(0.01, 0.03, better='low') == '✗'
    assert G.mark_ci(0.0, 0.0) == '~'                         # identical models are not a pass
    assert G.mark_ci(-0.04, -0.02, thr=-0.05) == '✓' and G.mark_ci(-0.08, -0.055, thr=-0.05) == '✗'
    assert G.mark_ci(-0.08, -0.03, thr=-0.05) == '~'
    assert G.mark_ci(None, None) == '' and G.mark_ci(float('nan'), 0.1) == ''
    # R8 non-inferiority ("not higher" / "not lower") mode: point decides the pass, CI decides the fail
    ni = dict(noninf=True)
    assert G.mark_ci(-0.01, 0.02, 'low', point=0.0, **ni) == '✓'            # point <= 0, CI crosses 0 -> pass
    assert G.mark_ci(-0.03, -0.01, 'low', point=-0.02, **ni) == '✓'
    assert G.mark_ci(-0.01, 0.02, 'low', point=0.005, **ni) == '~'          # point > 0 but CI crosses 0
    assert G.mark_ci(0.01, 0.03, 'low', point=0.02, **ni) == '✗'            # CI lo > 0
    assert G.mark_ci(-0.09, 0.01, 'high', -0.05, point=-0.04, **ni) == '✓'  # G5: point >= -0.05, wide CI
    assert G.mark_ci(-0.09, 0.01, 'high', -0.05, point=-0.06, **ni) == '~'
    assert G.mark_ci(-0.07, -0.055, 'high', -0.05, point=-0.06, **ni) == '✗'
    assert G.mark_ci(-0.01, 0.02, 'low', **ni) == ''                        # no point -> no mark
    # default (strict) mode is unchanged by noninf: G1 / G3-vs-release keep the CI-excludes-0 rule
    assert G.mark_ci(-0.01, 0.02, 'low', point=-0.001) == '~' and G.mark_ci(-0.01, 0.02, point=0.005) == '~'


def test_gate_marks():
    md = G.gate_table(_mk(_good_diffs('x')), BIAS)
    row = _row(md, 'x')
    assert row.count('✓') >= 12 and '✗' not in row and '~' not in row                       # all pass
    # CI crossing 0 -> '~' in exactly that cell (G1 B1 pr_auc/<1y)
    d = _good_diffs('x')
    d[('bench2_b1', f'x-vs-{REL}', 'pr_auc/<1y')] = _d(0.005, -0.004, 0.012)
    row2 = _row(G.gate_table(_mk(d), BIAS), 'x')
    assert row2.count('~') == 2 and row2.count('✓') == row.count('✓') - 2       # the cell + the G1 summary glyph
    # G5 diff -0.06 (CI entirely below -0.05) -> ✗
    d = _good_diffs('x')
    d[('bench2_b1', f'x-vs-{REL}', 'recall@1e-3/>=6y')] = _d(-0.06, -0.07, -0.055)
    row3 = _row(G.gate_table(_mk(d), BIAS), 'x')
    assert '-0.0600 [-0.0700, -0.0550] ✗' in row3
    # bias thresholds: I_content 0.091 -> ✗, I_char 0.035 -> ✓ (<=)
    row4 = _row(G.gate_table(_mk(_good_diffs('x')), dict(BIAS, x=(0.091, 0.035))), 'x')
    assert '0.091 ✗' in row4 and '0.035 ✓' in row4
    # inject AUROC >= 0.8 is an absolute threshold judged on the point estimate only (no '~')
    for au, mk in (((0.79, 0.77, 0.81), '✗'), ((0.8, 0.7, 0.9), '✓'), ((0.7, 0.68, 0.72), '✗'), ((0.85, 0.7, 0.9), '✓')):
        c = _cells(G.gate_table(_mk(_good_diffs('x'), auroc=au), BIAS), 'x')['G3 B1 inject_auroc/bad_date (>=0.8)']
        assert c.endswith(mk) and f'[{au[1]:.3f}, {au[2]:.3f}]' in c, (au, c)
    # G2 vs kaloscope (not higher): point 0.0 with CI crossing 0 -> ✓ (R8); CI lo > 0 -> ✗; point > 0 crossing -> ~
    for e, mk in ((_d(0.0, -0.01, 0.01), '✓'), (_d(0.02, 0.01, 0.03), '✗'), (_d(0.005, -0.01, 0.02), '~'),
                  (_d(-0.02, -0.03, -0.01), '✓')):
        r = _mk(_good_diffs('x'), {f'x-vs-{KAL}': {'max_cross_f1_loss': e}})
        assert _cells(G.gate_table(r, BIAS), 'x')['G2 Δ kal'].endswith(' ' + mk), (e, mk)
    # G3 date_mae vs kaloscope is "not higher" (point <= 0 passes) but vs release stays strict (significance)
    d = _with(_good_diffs('x'), ('bench2_b1', f'x-vs-{KAL}', 'date_mae'), _d(-0.001, -0.01, 0.02))
    d = _with(d, ('bench2_b1', f'x-vs-{REL}', 'date_mae'), _d(-0.001, -0.01, 0.02))
    c = _cells(G.gate_table(_mk(d), BIAS), 'x')
    assert c['G3 B1 date_mae Δ kal'].endswith('✓') and c['G3 B1 date_mae Δ rel'].endswith('~')
    # G4 FPR vs release (not higher): point <= 0 with CI crossing 0 -> ✓; lo > 0 -> ✗
    d = _with(_good_diffs('x'), ('bench2_b1', f'x-vs-{REL}', FPR_K), _d(-0.0001, -0.001, 0.001))
    d = _with(d, ('bench2_b2', f'x-vs-{REL}', FPR_K), _d(0.002, 0.001, 0.003))
    c = _cells(G.gate_table(_mk(d), BIAS), 'x')
    assert c['G4 B1 same_char_fpr Δ rel'].endswith('✓') and c['G4 B2 same_char_fpr Δ rel'].endswith('✗')
    # G5 (not lower than -0.05): point -0.04 with a wide CI -> ✓; point -0.06 wide CI -> ~; CI hi < -0.05 -> ✗
    for e, mk in ((_d(-0.04, -0.09, 0.01), '✓'), (_d(-0.06, -0.09, -0.03), '~'), (_d(-0.06, -0.07, -0.055), '✗')):
        d = _with(_good_diffs('x'), ('bench2_b1', f'x-vs-{REL}', 'recall@1e-3/>=6y'), e)
        assert _cells(G.gate_table(_mk(d), BIAS), 'x')['G5 B1 recall>=6y Δ rel (>=-0.05)'].endswith(' ' + mk), (e, mk)


def test_gate_table_missing_and_ref_cells():
    r = _mk(_good_diffs('x'))
    md = G.gate_table(r, {})                                   # no bias -> '—' cells, never a crash
    assert '—' in _row(md, 'x')
    row = _row(md, REL)
    assert '(ref)' in row                                      # v3_release vs itself on G1-B1 etc.
    assert KAL in md and '| model |' in md


def test_bias_loading(tmp_path):
    p = tmp_path / 'suite.json'
    p.write_text(json.dumps({'bias': {'content': {'I': 0.1}, 'char': {'I': 0.04}}}))
    q = tmp_path / 'bias.json'
    q.write_text(json.dumps({'content': {'I': 0.17}, 'char': {'I': 0.05}}))
    assert G.load_bias(str(p)) == (0.1, 0.04) and G.load_bias(str(q)) == (0.17, 0.05)
    assert G.load_bias('const:0.087,0.031') == (0.087, 0.031)
    assert G.parse_bias_args([f'a={p}', 'b=const:0.087,0.031']) == {'a': (0.1, 0.04), 'b': (0.087, 0.031)}
    with pytest.raises(ValueError):
        G.load_bias(str(tmp_path / 'missing.json'))


def _abl_results(delta_a1):
    pts = {}
    for s in ('bench2_b1', 'bench2_b2'):
        for k in METRICS:
            pts[(s, 'A0', k)] = 0.800
            pts[(s, 'A0s1', k)] = 0.804                         # seed pair differs by 0.004 -> noise floor 0.006
            pts[(s, 'A1', k)] = 0.800 + delta_a1
            pts[(s, 'A2', k)] = 0.830
    return _results(['A0', 'A0s1', 'A1', 'A2'], points=pts)


def test_seed_noise():
    r = _abl_results(0.005)
    assert G.seed_noise(r, 'A0', 'A0s1', 'bench2_b1', 'pr_auc/<1y') == pytest.approx(0.006)   # |0.004| < floor
    pts = {('bench2_b1', 'A0', 'pr_auc/<1y'): 0.80, ('bench2_b1', 'A0s1', 'pr_auc/<1y'): 0.81}
    assert G.seed_noise(_results(['A0', 'A0s1'], points=pts), 'A0', 'A0s1', 'bench2_b1', 'pr_auc/<1y') == pytest.approx(0.01)
    md = G.ablation_table(r, 'A0', {}, seed_pair=('A0', 'A0s1'))
    a1, a2 = _row(md, 'A1'), _row(md, 'A2')
    assert '+0.0050 ≈' in a1                                    # |Δ| = 0.005 < 0.006 -> noise
    assert '≈' not in a2 and '+0.0300' in a2                    # |Δ| = 0.03 -> real
    assert 'S' in md.splitlines()[0]
    r2 = _abl_results(0.007)
    assert '≈' not in _row(G.ablation_table(r2, 'A0', {}, seed_pair=('A0', 'A0s1')), 'A1')   # 0.007 > 0.006
    assert '≈' not in G.ablation_table(r, 'A0', {})                                          # no seed pair -> no marks


def test_ablation_S_and_fallback_to_point_difference():
    r = _abl_results(0.01)
    r['sets']['bench2_b1']['diff'] = {'A1-vs-A0': {'pr_auc/<1y': _d(0.01), 'pr_auc/1-3y': _d(0.01)}}   # present for B1 only
    rows = G.ablation_rows(r, 'A0', {})
    a1 = next(x for x in rows if x['model'] == 'A1')
    assert a1['S'] == pytest.approx(0.01)
    a2 = next(x for x in rows if x['model'] == 'A2')
    assert a2['S'] == pytest.approx(0.03)                       # no stored diff -> difference of point estimates
    assert all(x['model'] != 'A0' for x in rows)


def test_cli_writes_and_refuses_overwrite(tmp_path):
    res = tmp_path / 'r.json'
    res.write_text(json.dumps(_mk(_good_diffs('x'))))
    out = tmp_path / 'o.md'
    G.main(['--results', str(res), '--ref', 'x', '--bias', 'x=const:0.08,0.03', '--out', str(out)])
    text = out.read_text()
    assert '| model |' in text and 'ablation' in text.lower()
    with pytest.raises(SystemExit):
        G.main(['--results', str(res), '--ref', 'x', '--out', str(out)])
    with pytest.raises(SystemExit):
        G.main(['--results', str(res), '--ref', 'nope', '--out', str(tmp_path / 'p.md')])


# ---------------------------------------------------------------- v4_eval_exp.sh: skip / refuse paths only (never launches GPU work)
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(G.__file__).with_name('v4_eval_exp.sh')


def _run_sh(tmp_path, args, busy_gpus=(), exp_has_suite=False, feats_exist=False):
    """args: [gpuA, gpuB, exp_dir_or_None (-> tmp/exp), name]; nvidia-smi is faked (busy_gpus report a compute pid)"""
    tmp_path.mkdir(exist_ok=True)
    root, logs, exp = tmp_path / 'root', tmp_path / 'logs', tmp_path / 'exp'
    (exp / 'eval').mkdir(parents=True)
    if exp_has_suite:
        (exp / 'eval' / 'suite.json').write_text('{}')
    if feats_exist:
        (root / 'n1' / 'feats').mkdir(parents=True)
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    fake = bindir / 'nvidia-smi'
    fake.write_text('#!/bin/bash\n'
                    f'echo "$CUDA_DEVICE_ORDER $*" >> {tmp_path}/smi.log\n'
                    'while [[ $# -gt 0 ]]; do [[ $1 == -i ]] && g=$2; shift; done\n'
                    f'case " {" ".join(map(str, busy_gpus))} " in *" $g "*) echo 4242;; esac\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}', V4_EVAL_ROOT=str(root), V4_LOGS=str(logs))
    args = [exp if a is None else a for a in args]
    p = subprocess.run(['bash', str(SCRIPT), *map(str, args)], env=env, capture_output=True, text=True, timeout=60)
    return p, tmp_path / 'smi.log', logs


def test_eval_exp_script_skips_when_outputs_exist(tmp_path):
    p, smi, logs = _run_sh(tmp_path, [6, 7, None, 'n1'], busy_gpus=(6, 7), exp_has_suite=True, feats_exist=True)
    assert p.returncode == 0, p.stderr
    assert 'skip feats' in p.stdout and 'skip bias probe' in p.stdout
    assert not smi.exists() and not logs.exists()                 # nothing to run -> GPUs are not even looked at
    assert 'n1/feats' in p.stdout and 'suite.json' in p.stdout    # paths printed


def test_eval_exp_script_refuses_busy_gpu_with_exit_2(tmp_path):
    p, smi, logs = _run_sh(tmp_path / 'a', [6, 7, None, 'n1'], busy_gpus=(7,))
    assert p.returncode == 2 and 'GPU 7 has compute processes' in p.stderr and 'GPU 6' not in p.stderr
    assert smi.read_text().startswith('PCI_BUS_ID ') and not logs.exists()      # CUDA_DEVICE_ORDER exported; nothing launched
    # feats already exist -> only gpuB (the bias-probe GPU) is looked at, and a busy gpuB still refuses
    p, smi, logs = _run_sh(tmp_path / 'b', [6, 7, None, 'n1'], busy_gpus=(6, 7), feats_exist=True)
    assert p.returncode == 2 and 'GPU 7 has compute' in p.stderr and 'GPU 6' not in p.stderr and not logs.exists()
    assert 'skip feats' in p.stdout


def test_eval_exp_script_usage_and_bad_args(tmp_path):
    assert _run_sh(tmp_path / 'a', [6, 7, None])[0].returncode == 64
    assert _run_sh(tmp_path / 'b', [6, 6, None, 'n1'])[0].returncode == 64
    assert _run_sh(tmp_path / 'c', [6, 7, '/nonexistent/exp', 'n1'])[0].returncode == 1


FPR_K = 'same_char_fpr@fpr1e-3'


def _cells_abl(md, model):
    lines = [ln for ln in md.splitlines() if ln.startswith('| ')]
    hdr = [c.strip() for c in lines[0].strip('|').split('|')]
    row = next(ln for ln in lines if ln.startswith(f'| {model} |'))
    return dict(zip(hdr, [c.strip() for c in row.strip('|').split('|')]))


def test_seed_noise_floor_only_for_prauc_scale_metrics():
    """R9: 0.006 floor for S / pr_auc / map_at_r / recall keys; same_char_fpr and I_* use |A0 - A0s1| alone"""
    pts = {}
    for s in ('bench2_b1', 'bench2_b2'):
        for k in METRICS:
            pts[(s, 'A0', k)], pts[(s, 'A0s1', k)] = 0.5, 0.502                     # pair differs by 0.002 everywhere
            pts[(s, 'A1', k)] = 0.504                                                # |Δ| = 0.004
        pts[(s, 'A0', FPR_K)], pts[(s, 'A0s1', FPR_K)] = 0.010, 0.0102
        pts[(s, 'A1', FPR_K)] = 0.0105                                              # Δ = 0.0005 vs pair diff 0.0002
        pts[(s, 'A2', FPR_K)] = 0.0101                                              # Δ = 0.0001 < pair diff
    r = _results(['A0', 'A0s1', 'A1', 'A2'], points=pts)
    assert G.seed_noise(r, 'A0', 'A0s1', 'bench2_b1', 'pr_auc/<1y') == pytest.approx(0.006)
    assert G.seed_noise(r, 'A0', 'A0s1', 'bench2_b1', 'map_at_r/1y') == pytest.approx(0.006)
    assert G.seed_noise(r, 'A0', 'A0s1', 'bench2_b1', 'recall@1e-3/>=6y') == pytest.approx(0.006)
    assert G.seed_noise(r, 'A0', 'A0s1', 'bench2_b1', FPR_K) == pytest.approx(0.0002)   # no floor
    bias = {'A0': (0.100, 0.040), 'A0s1': (0.103, 0.0405), 'A1': (0.1025, 0.0402), 'A2': (0.1005, 0.0401)}
    rows = {x['model']: x for x in G.ablation_rows(r, 'A0', bias, ('A0', 'A0s1'))}
    cols = list(G.ABL_COLS)
    iF, iC, iI, iS = cols.index('B1 same_char_fpr'), cols.index('I_content'), cols.index('I_char'), cols.index('S')
    nz = rows['A1']['noise']
    assert nz[iS] == pytest.approx(0.006) and nz[iF] == pytest.approx(0.0002)
    assert nz[iC] == pytest.approx(0.003) and nz[iI] == pytest.approx(0.0005)            # |A0 - A0s1|, unfloored
    md = G.ablation_table(r, 'A0', bias, ('A0', 'A0s1'))
    a1, a2 = _cells_abl(md, 'A1'), _cells_abl(md, 'A2')
    assert not a1['B1 same_char_fpr'].endswith('≈')          # 0.0005 > 0.0002: real despite being << 0.006
    assert a2['B1 same_char_fpr'].endswith('≈')              # 0.0001 < 0.0002
    assert a1['B1 pr_auc/<1y'].endswith('≈')                 # 0.004 < floor 0.006
    assert a1['I_content'].endswith('≈') and a1['I_char'].endswith('≈')     # |ΔI| 0.0025 < 0.003, 0.0002 < 0.0005
    assert a2['I_content'].endswith('≈') and a2['I_char'].endswith('≈')     # 0.0005 < 0.003, 0.0001 < 0.0005
