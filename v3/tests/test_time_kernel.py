import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from v3.losses import GatheredSigLIP, MatryoshkaLoss
from v3.models.heads import CalibratedSim
from v3.time_kernel import GRID_STEP, TimeKernel, period_ids, sample_aux

DAYS_YEAR = 365.25


def _aux(day, family, **kw):
    out = {'day': torch.tensor(day, dtype=torch.float32), 'family': torch.tensor(family, dtype=torch.int64)}
    out.update({k: torch.tensor(v, dtype=torch.int64) for k, v in kw.items()})
    return out


def _old_siglip(emb, label, sim):
    z = F.normalize(emb.float(), dim=-1)
    logits = sim.logit_scale.exp() * z @ z.t() + sim.logit_bias
    target = (label[:, None] == label[None]).float()
    mask = torch.ones_like(target)
    idx = torch.arange(len(z))
    mask[idx, idx] = 0
    return F.binary_cross_entropy_with_logits(logits, target, weight=mask, reduction='sum') / mask.sum()


def _brute(emb, label, sim, aux, rule):
    """逐对 python 循环的参考实现; rule(i, j) -> (t, w) 只对非自对、同 label 的对调用。"""
    z = F.normalize(emb.float(), dim=-1)
    logits = sim.logit_scale.exp() * z @ z.t() + sim.logit_bias
    num, den = 0.0, 0.0
    for i in range(len(z)):
        for j in range(len(z)):
            if i == j:
                continue
            t, w = rule(i, j) if label[i] == label[j] else (0.0, 1.0)
            num = num + w * F.binary_cross_entropy_with_logits(logits[i, j], torch.tensor(t))
            den += w
    return num / den


def _setup(seed=0):
    torch.manual_seed(seed)
    return torch.randn(8, 6), CalibratedSim()


def test_none_mode_matches_v3():
    emb, sim = _setup()
    label = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
    aux = _aux([0.0, 100, 200, 0, 50, 0, 10, 20], [1, 1, 2, 1, 2, 3, 3, 3])  # 含同 label 同 family: none 也不屏蔽
    old = _old_siglip(emb, label, sim)
    assert torch.equal(GatheredSigLIP()(emb, label, sim), old)
    assert torch.equal(GatheredSigLIP()(emb, label, sim, aux=aux, kernel=TimeKernel('none')), old)
    assert torch.equal(GatheredSigLIP()(emb, label, sim, aux=None, kernel=TimeKernel('window')), old)
    assert torch.equal(GatheredSigLIP()(emb, label, sim, aux=aux, kernel=None), old)


def test_window_ignores_far_pairs():
    emb, sim = _setup()
    label = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2])
    day = [0.0, 300, 400, 0, 0, 10, 0, 0]
    fam = [1, 2, 3, 4, 1, 2, 1, 2]
    aux = _aux(day, fam)
    tk = TimeKernel('window', window_days=365.0)
    t, w = tk.pair_targets(label, label, aux, aux)
    assert (t[0, 2].item(), w[0, 2].item()) == (1.0, 0.0)   # 差 400 -> 忽略
    assert (t[0, 1].item(), w[0, 1].item()) == (1.0, 1.0)   # 差 300 -> 正对
    assert (t[1, 2].item(), w[1, 2].item()) == (1.0, 1.0)   # 差 100
    assert (t[0, 4].item(), w[0, 4].item()) == (0.0, 1.0)   # 不同 label

    def rule(i, j):
        return (1.0, 1.0) if abs(day[i] - day[j]) <= 365.0 else (1.0, 0.0)

    got = GatheredSigLIP()(emb, label, sim, aux=aux, kernel=tk)
    assert abs(got.item() - _brute(emb, label, sim, aux, rule).item()) < 1e-6


def test_family_pairs_ignored():
    label = torch.tensor([0, 0, 0, 1])
    aux = _aux([0.0, 1, 2, 0], [5, 5, 6, 5], period=[0, 0, 0, 0], curve=[1, 1, 1, 1])
    curves = torch.ones(2, 10)
    for mode in ('window', 'period', 'kernel'):
        tk = TimeKernel(mode, curves=curves)
        t, w = tk.pair_targets(label, label, aux, aux)
        assert w[0, 1] == 0 and w[1, 0] == 0, mode      # 同 label 同 family
        assert w[0, 2] == 1 and w[2, 0] == 1, mode      # 同 label 不同 family
        assert w[0, 3] == 1 and t[0, 3] == 0, mode      # 不同 label
    t, w = TimeKernel('none').pair_targets(label, label, aux, aux)   # R2: none 不屏蔽
    assert w[0, 1] == 1 and t[0, 1] == 1


def test_period_mode():
    label = torch.tensor([0, 0, 0, 1])
    aux = _aux([0.0, 10, 500, 0], [1, 2, 3, 1], period=[0, 0, 1, 0])
    t, w = TimeKernel('period').pair_targets(label, label, aux, aux)
    assert (t[0, 1].item(), w[0, 1].item()) == (1.0, 1.0)   # 同 period
    assert (t[0, 2].item(), w[0, 2].item()) == (1.0, 0.0)   # 不同 period
    assert (t[0, 3].item(), w[0, 3].item()) == (0.0, 1.0)


def test_kernel_targets_interp():
    G = 201  # 0..10 年, step 0.05
    curves = torch.stack([torch.ones(G), torch.linspace(1, 0, G)])
    tk = TimeKernel('kernel', curves=curves)
    label = torch.tensor([0, 0, 0, 0])
    day = [0.0, 2.5 * DAYS_YEAR, 20 * DAYS_YEAR, 0.0]
    aux = _aux(day, [1, 2, 3, 4], curve=[1, 1, 1, 1])
    t, w = tk.pair_targets(label, label, aux, aux)
    assert abs(t[0, 1].item() - 0.75) < 1e-5 and w[0, 1] == 1
    assert abs(t[0, 2].item() - 0.0) < 1e-6                   # 超出网格 -> 最后一个值
    assert abs(t[0, 3].item() - 1.0) < 1e-6                   # Δ=0
    aux0 = _aux(day, [1, 2, 3, 4], curve=[0, 0, 0, 0])        # 全体曲线 (恒 1)
    t0, _ = tk.pair_targets(label, label, aux0, aux0)
    assert abs(t0[0, 1].item() - 1.0) < 1e-6
    # 网格点之间线性: 半个 step
    aux1 = _aux([0.0, 0.5 * GRID_STEP * DAYS_YEAR], [1, 2], curve=[1, 1])
    t1, _ = tk.pair_targets(label[:2], label[:2], aux1, aux1)
    assert abs(t1[0, 1].item() - (1 - 0.5 / (G - 1))) < 1e-5


def _write_drift(path, artists, curves, gcurve, grid=None):
    G = curves.shape[1]
    grid = np.arange(G) * GRID_STEP if grid is None else grid
    np.savez(path, artists=np.array(artists), grid=grid, curves=curves.astype(np.float32),
             global_curve=gcurve.astype(np.float32))


def test_missing_curve_falls_back_global(tmp_path):
    G = 41
    grid = np.arange(G) * GRID_STEP
    curves = np.stack([np.exp(-grid / 0.5)])           # 只有画师 'a'
    _write_drift(tmp_path / 'd.npz', ['a'], curves, np.exp(-grid / 2.0))
    df = pd.DataFrame({'artist': ['a', 'b', 'a', 'zz']})
    base = {'day': np.array([0.0, 1, 2, 3]), 'family': np.array([1, 1, 2, 2])}
    cfg = {'mode': 'kernel', 'drift': str(tmp_path / 'd.npz'), 'curve': 'artist', 'tau_level': 0.8}
    aux, cv = sample_aux(df, np.array([0, 1, 0, 2]), cfg, base)
    assert aux['curve'].tolist() == [1, 0, 1, 0] and cv.shape == (2, G) and cv.dtype == np.float32
    assert np.allclose(cv[0], np.exp(-grid / 2.0)) and np.isfinite(cv).all()
    assert aux['day'].dtype == np.float32 and aux['family'].dtype == np.int64
    aux, cv = sample_aux(df, np.array([0, 1, 0, 2]), {**cfg, 'curve': 'global'}, base)
    assert aux['curve'].tolist() == [0, 0, 0, 0] and cv.shape == (1, G)


def test_sample_aux_period_ids(tmp_path):
    G = 81
    grid = np.arange(G) * GRID_STEP
    # 画师 a: 衰减到 0.8 的最早网格点为 1.0 年 (线性 1 -> 0.8 在 1 年, 之后继续降); 全体曲线 tau 取 2 年
    ca = np.clip(1 - 0.2 * grid, 0, 1)
    cb = np.clip(1 - 0.2 * grid, 0, 1)
    gc = np.clip(1 - 0.1 * grid, 0, 1)
    assert abs(grid[np.argmax(ca <= 0.8 + 1e-6)] - 1.0) < 1e-9
    _write_drift(tmp_path / 'd.npz', ['a', 'b'], np.stack([ca, cb]), gc)
    df = pd.DataFrame({'artist': ['a'] * 4 + ['b'] * 4})
    days = np.array([0.0, 200, 400, 800] * 2) + np.array([0] * 4 + [1000] * 4)  # b 从自己最早一天起算
    base = {'day': days, 'family': np.arange(8)}
    labels = np.array([0] * 4 + [1] * 4)
    aux, cv = sample_aux(df, labels, {'mode': 'period', 'drift': str(tmp_path / 'd.npz'), 'tau_level': 0.8}, base)
    assert cv is None
    assert aux['period'].tolist() == [0, 0, 1, 2, 0, 0, 1, 2]
    # 表里没有的画师用全体曲线 tau (0.8 在 2 年)
    df2 = pd.DataFrame({'artist': ['q'] * 4})
    aux2, _ = sample_aux(df2, np.zeros(4, int), {'mode': 'period', 'drift': str(tmp_path / 'd.npz'), 'tau_level': 0.8},
                         {'day': np.array([0.0, 200, 400, 800]), 'family': np.arange(4)})
    assert aux2['period'].tolist() == [0, 0, 0, 1]
    # 曲线始终高于 level -> tau = 网格最大值
    _write_drift(tmp_path / 'e.npz', ['a'], np.ones((1, G)), np.ones(G))
    aux3, _ = sample_aux(df.iloc[:4], labels[:4], {'mode': 'period', 'drift': str(tmp_path / 'e.npz')}, {k: v[:4] for k, v in base.items()})
    assert aux3['period'].tolist() == [0, 0, 0, 0]


def test_period_ids_direct():
    p = period_ids(np.array([5, 5, 5, 7, 7]), np.array([10.0, 210, 410, 0, 100]), 1.0)
    assert p.tolist() == [0, 0, 1, 0, 0]
    p = period_ids(np.array([5, 5]), np.array([0.0, 100]), np.array([0.1, 0.1]))
    assert p.tolist() == [0, 2]


def test_grid_step_mismatch_rejected(tmp_path):
    G = 11
    _write_drift(tmp_path / 'd.npz', ['a'], np.ones((1, G)), np.ones(G), grid=np.arange(G) * 0.1)
    df = pd.DataFrame({'artist': ['a']})
    with pytest.raises(AssertionError):
        sample_aux(df, np.zeros(1, int), {'mode': 'kernel', 'drift': str(tmp_path / 'd.npz')},
                   {'day': np.zeros(1), 'family': np.zeros(1, int)})


def test_soft_loss_grad_finite():
    emb, sim = _setup()
    emb.requires_grad_(True)
    G = 21
    tk = TimeKernel('kernel', curves=torch.stack([torch.ones(G), torch.linspace(1, 0, G)]))
    label = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
    aux = _aux([0.0, 100, 600, 0, 400, 0, 10, 900], [1, 2, 3, 1, 2, 3, 3, 4], curve=[1, 1, 1, 0, 0, 1, 1, 1])
    loss = GatheredSigLIP()(emb, label, sim, aux=aux, kernel=tk)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(emb.grad).all() and torch.isfinite(sim.logit_bias.grad)
    # MatryoshkaLoss 原样透传
    mloss = MatryoshkaLoss((6, 3), num_classes=3, arc_weight=0.0)
    total, logs = mloss(emb.detach().clone().requires_grad_(True), label, sim, aux=aux, kernel=tk)
    assert torch.allclose(total, loss.detach()) and set(logs) == {'siglip'}


def test_siglip_stats_soft_path_only():
    """R3: 软目标路径记录 pos_w (同 label 非自对中 w>0 的比例) 与 mean_t (这些 w>0 对的平均目标); 旧路径不产生。"""
    emb, sim = _setup()
    label = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2])
    day = [0.0, 300, 400, 0, 0, 10, 0, 0]
    fam = [1, 2, 3, 1, 1, 2, 1, 1]   # (0,3) 同 family -> w=0; (6,7) 同 family -> w=0
    aux = _aux(day, fam)
    G = 21
    curves = torch.stack([torch.ones(G), torch.linspace(1, 0, G)])
    for mode in ('window', 'kernel'):
        tk = TimeKernel(mode, window_days=365.0, curves=curves)
        a = dict(aux, curve=torch.ones(8, dtype=torch.int64))
        loss_mod = GatheredSigLIP()
        loss_mod(emb, label, sim, aux=a, kernel=tk)
        t, w = tk.pair_targets(label, label, a, a)
        n_same = n_pos = 0
        t_sum = 0.0
        for i in range(8):
            for j in range(8):
                if i != j and label[i] == label[j]:
                    n_same += 1
                    if w[i, j] > 0:
                        n_pos += 1
                        t_sum += t[i, j].item()
        st = loss_mod.stats
        assert set(st) == {'pos_w', 'mean_t'}
        assert abs(st['pos_w'].item() - n_pos / n_same) < 1e-6, mode
        assert abs(st['mean_t'].item() - t_sum / n_pos) < 1e-6, mode
        assert not st['pos_w'].requires_grad
    # window: 同 label 非自对 16 个; 屏蔽 (0,3)(3,0)(6,7)(7,6) 同 family, (0,2)(2,0)(2,3)(3,2) 差 400 -> 8/16
    m = GatheredSigLIP()
    m(emb, label, sim, aux=aux, kernel=TimeKernel('window'))
    assert abs(m.stats['pos_w'].item() - 0.5) < 1e-6 and abs(m.stats['mean_t'].item() - 1.0) < 1e-6
    m(emb, label, sim)   # 旧路径: 不产生统计
    assert m.stats is None
    m2 = GatheredSigLIP()
    m2(emb, label, sim, aux=aux, kernel=None)
    assert m2.stats is None
