"""train_cxip 的 DDP 冒烟 (CSIP v4 时间核接线): 合成数据替换数据层, 依次跑 loss.time.mode = none / window / kernel。

CUDA_VISIBLE_DEVICES=<g1,g2> PYTHONPATH=. torchrun --nproc_per_node 2 --master_port 29641 -m v3.tests.smoke_train_cxip
成功时 rank 0 打印 "SMOKE OK none window kernel"。exp_dir = V4/exps/_smoke_<mode>, 已存在则先改名备份 (不删)。
window 一轮同时开 data.time_sample='near', kernel 一轮开 'spread', 顺带走通采样器的 time 参数。
(文件名不以 test_ 开头, pytest 不收集。)
"""
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

import v3.train_cxip as T
from v3.data.pk_sampler import PKBatchSampler
from v3.time_kernel import GRID_STEP

N_CLASSES, PER_CLASS, RES = 40, 8, 224
EXPS = Path('/scratch/cxip_v4/exps')
CONFIG = 'v3/configs/csip_v4_base.py'
COMMON = ['data.res=224', 'data.P=16', 'data.K=4', 'optim.total_samples=1280', 'optim.lp_samples=256',
          'optim.warmup_steps=2', 'eval.every_samples=640', 'log_every=2', 'debias.tag_weight=0']


class Synthetic(Dataset):
    def __init__(self, labels):
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(int(self.labels[i]))
        base = torch.randn(3, RES, RES, generator=g)
        return dict(image=base + 0.3 * torch.randn(3, RES, RES), label=int(self.labels[i]), index=int(i))


def fake_df(dc):
    """四元组 stub: aux 带随机 day (约 6 年跨度) 与 family (每类 4 个 family, 有同 family 对)。"""
    rng = np.random.RandomState(0)
    labels = np.repeat(np.arange(N_CLASSES), PER_CLASS)
    df = pd.DataFrame(dict(label=labels, artist=[f'art{c}' for c in labels]))
    aux = dict(day=rng.uniform(15000, 17200, len(df)).astype(np.float64),
               family=(labels * 100 + rng.randint(0, 4, len(df))).astype(np.int64))
    ids = dict(group=None, cross=None, avoid=None, spread=None)
    return df, N_CLASSES, ids, aux


def fake_loader(dc, df, ids, seed, steps, start_batch=0, time=None):
    """真实 PKBatchSampler (含 time 参数) + 合成图; 产出 train_collate 的 (x, y, idx)。"""
    if dc.get('time_sample'):
        assert time is not None and len(time) == len(df), 'main must pass per-sample time to the loader'
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    sampler = PKBatchSampler(df['label'].values, dc['P'], dc['K'], rank=rank, world_size=world, seed=seed,
                             num_batches=steps, start_batch=start_batch, time=time,
                             time_mode=dc.get('time_sample'), near_days=dc.get('near_days', 365.0))
    return DataLoader(Synthetic(df['label'].values), batch_sampler=sampler, collate_fn=T.train_collate, num_workers=2)


def fake_eval(ec, res, eval_tf='pad_resize'):
    labels = np.repeat(np.arange(N_CLASSES), 3)
    return [('synthetic', Synthetic(labels), labels)]


def write_drift(path):
    """2 个画师 + 全体, 线性曲线 (0..10 年)。"""
    G = 201
    grid = np.arange(G) * GRID_STEP
    curves = np.stack([np.linspace(1, 0, G), np.linspace(1, 0.5, G)]).astype(np.float32)
    np.savez(path, artists=np.array(['art0', 'art1']), grid=grid, curves=curves,
             global_curve=np.linspace(1, 0.2, G).astype(np.float32))


def backup_existing(d: Path):
    if d.exists():
        dst = d.with_name(f'{d.name}.{time.strftime("%Y%m%d_%H%M%S")}')
        assert not dst.exists(), dst
        d.rename(dst)
        print(f'moved existing {d} -> {dst}', flush=True)


def check(exp: Path, mode: str):
    recs = [json.loads(l) for l in (exp / 'train.jsonl').read_text().splitlines() if l.strip()]
    assert recs, f'{mode}: empty train.jsonl'
    for r in recs:
        assert math.isfinite(r['loss']), (mode, r)
        if mode == 'none':
            assert 'pos_w' not in r and 'mean_t' not in r, (mode, r)
        else:
            assert 0.0 <= r['pos_w'] <= 1.0 and math.isfinite(r['mean_t']), (mode, r)
    tail = {k: recs[-1][k] for k in ('step', 'loss', 'pos_w', 'mean_t') if k in recs[-1]}
    print(f'[{mode}] {len(recs)} log records, last {tail}', flush=True)


def main():
    rank = int(os.environ.get('RANK', 0))
    if 'RANK' in os.environ:  # 进程组只建一次; T.main 内的 init/destroy 换成空操作, 三轮共用
        dist.init_process_group('nccl')
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    init_pg, destroy_pg = dist.init_process_group, dist.destroy_process_group
    dist.init_process_group = dist.destroy_process_group = lambda *a, **k: None
    T.load_train_df, T.make_train_loader, T.load_eval_sets = fake_df, fake_loader, fake_eval

    tmp = Path(tempfile.mkdtemp(prefix='smoke_drift_')) if rank == 0 else None
    drift = [str(tmp / 'drift.npz') if tmp else None]
    if rank == 0:
        write_drift(drift[0])
    if dist.is_initialized():
        dist.broadcast_object_list(drift, 0)  # 各卡读同一个文件 (同机)
    runs = dict(
        none=[],
        window=['loss.time.mode=window', 'loss.time.window_days=365.0', 'data.time_sample=near'],
        kernel=['loss.time.mode=kernel', f'loss.time.drift={drift[0]}', 'loss.time.curve=artist',
                'data.time_sample=spread'],
    )
    try:
        for mode, extra in runs.items():
            exp = EXPS / f'_smoke_{mode}'
            if rank == 0:
                backup_existing(exp)
            if dist.is_initialized():
                dist.barrier()
            sys.argv = ['x', '--config', CONFIG, f'exp_dir={exp}', *COMMON, *extra]
            T.main()
            gc.collect()
            torch.cuda.empty_cache()
            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                check(exp, mode)
        if rank == 0:
            print('SMOKE OK ' + ' '.join(runs), flush=True)
    finally:
        dist.init_process_group, dist.destroy_process_group = init_pg, destroy_pg
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)  # 只含本脚本写的临时漂移表
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
