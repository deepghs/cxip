"""时间核: 把 SigLIP 的 0/1 同画师目标变成随时间差变化的逐对 (target, weight)。

规则 (同 label = 同画师; 不同 label 恒为 t=0, w=1):
  none   : 同 label 一律 t=1, w=1 (含同 family, 与 v3 逐位一致)
  window : 同 family 的同画师对 w=0; 不同 family: |Δday| <= window_days 时 t=1, w=1, 否则 w=0
  period : 同 family 的同画师对 w=0; 不同 family: 同 period 时 t=1, w=1, 否则 w=0
  kernel : 同 family 的同画师对 w=0; 不同 family: t = interp(curve, |Δday| / 365.25 / grid_step), w=1
自对的权重由调用方清零。
"""
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

GRID_STEP = 0.05  # 漂移曲线的网格间隔 (年)
DAYS_PER_YEAR = 365.25
MODES = ('none', 'window', 'period', 'kernel')


def period_ids(labels: np.ndarray, day: np.ndarray, tau_years) -> np.ndarray:
    """每个画师从自己最早一天起, 按 tau_years 切 period: floor((day - 画师最早day) / (tau_years * 365.25))。

    tau_years: 标量, 或与样本对齐的数组 (同一画师内应一致)。返回 int64。
    """
    labels, day = np.asarray(labels), np.asarray(day, np.float64)
    tau = np.broadcast_to(np.asarray(tau_years, np.float64), day.shape)
    assert np.all(tau > 0), 'tau_years must be positive'
    _, inv = np.unique(labels, return_inverse=True)
    start = np.full(inv.max() + 1 if len(inv) else 0, np.inf)
    np.minimum.at(start, inv, day)
    return np.floor((day - start[inv]) / (tau * DAYS_PER_YEAR)).astype(np.int64)


class TimeKernel(nn.Module):
    """curves: [C, G] float32, 第 0 行是全体曲线; 仅 kernel 模式需要 (随 .to(device) 一起搬)。"""

    def __init__(self, mode: str, window_days: float = 365.0, curves: Optional[torch.Tensor] = None,
                 grid_step: float = GRID_STEP):
        super().__init__()
        assert mode in MODES, mode
        if mode == 'kernel':
            assert curves is not None and curves.ndim == 2, 'kernel mode needs curves [C, G]'
        self.mode, self.window_days, self.grid_step = mode, float(window_days), float(grid_step)
        self.register_buffer('curves', None if curves is None else curves.float(), persistent=False)

    @torch.no_grad()
    def pair_targets(self, y_i, y_j, a_i: Dict[str, torch.Tensor], a_j: Dict[str, torch.Tensor]
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
        """-> (target [n,m], weight [n,m]) float32。a_*: 'day', 'family'; period 模式另需 'period', kernel 另需 'curve'。"""
        same = y_i[:, None] == y_j[None]
        target = same.float()
        weight = torch.ones_like(target)
        if self.mode == 'none':
            return target, weight
        same_fam = a_i['family'][:, None] == a_j['family'][None]
        cross = same & ~same_fam  # 同画师、不同 family: 时间模型只作用于这些对
        dday = (a_i['day'][:, None].float() - a_j['day'][None].float()).abs()
        if self.mode == 'window':
            drop = cross & (dday > self.window_days)
        elif self.mode == 'period':
            drop = cross & (a_i['period'][:, None] != a_j['period'][None])
        else:
            drop = torch.zeros_like(same)
            target = torch.where(cross, self._interp(a_i['curve'], dday), target)
        weight = weight.masked_fill((same & same_fam) | drop, 0.0)
        return target, weight

    def _interp(self, curve_i: torch.Tensor, dday: torch.Tensor) -> torch.Tensor:
        cv = self.curves[curve_i]  # [n, G]
        g_max = cv.shape[1] - 1
        x = (dday / DAYS_PER_YEAR / self.grid_step).clamp(0, g_max)  # 超出网格 -> 最后一个值
        lo = x.floor().long()
        hi = (lo + 1).clamp(max=g_max)
        frac = x - lo.float()
        v = cv.gather(1, lo) * (1 - frac) + cv.gather(1, hi) * frac
        return v.clamp(0.0, 1.0)


def _tau_at_level(grid: np.ndarray, curves: np.ndarray, level: float) -> np.ndarray:
    """每条曲线上第一个 curve <= level 的网格点 (年); 没有则取网格最大值。curves: [..., G]。"""
    below = curves <= level
    first = below.argmax(-1)
    return np.where(below.any(-1), grid[first], grid[-1])


def sample_aux(df, labels: np.ndarray, time_cfg: dict, base_aux: dict) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    """在 base_aux (day float64, family int64) 上按模式补 'period' / 'curve'; 返回 (aux, curves)。

    只在 period / kernel 模式读 time_cfg['drift'] (npz: artists, grid, curves [A,G], global_curve [G])。
    表里没有的画师回退到全体曲线 (kernel: curve=0; period: 全体曲线的 tau)。
    """
    mode = time_cfg.get('mode', 'none')
    assert mode in MODES, mode
    aux = {'day': np.asarray(base_aux['day'], np.float32), 'family': np.asarray(base_aux['family'], np.int64)}
    if mode in ('none', 'window'):
        return aux, None
    z = np.load(time_cfg['drift'], allow_pickle=False)
    artists, grid = [str(a) for a in z['artists']], np.asarray(z['grid'], np.float64)
    curves, gcurve = np.asarray(z['curves'], np.float32), np.asarray(z['global_curve'], np.float32)
    assert np.allclose(np.diff(grid), GRID_STEP) and abs(grid[0]) < 1e-9, 'drift grid must start at 0 with step GRID_STEP'
    assert curves.shape == (len(artists), len(grid)) and gcurve.shape == (len(grid),)
    row = {a: i for i, a in enumerate(artists)}
    rows = np.array([row.get(str(a), -1) for a in df['artist']], np.int64)  # -1 = 表里没有
    if mode == 'kernel':
        aux['curve'] = (rows + 1 if time_cfg.get('curve', 'global') == 'artist' else np.zeros(len(df))).astype(np.int64)
        all_curves = gcurve[None] if time_cfg.get('curve', 'global') == 'global' else np.vstack([gcurve[None], curves])
        return aux, all_curves
    level = time_cfg.get('tau_level', 0.8)
    tau_art = _tau_at_level(grid, curves, level)
    tau_glob = float(_tau_at_level(grid, gcurve, level))
    tau = np.where(rows >= 0, tau_art[np.maximum(rows, 0)], tau_glob)
    aux['period'] = period_ids(labels, base_aux['day'], tau)
    return aux, None
