"""CSIP v4 基线 (Plan 2 消融的共同起点): danbooru-artist-v2 train_ge30, 全部写成字面量, 不依赖其他配置文件。

AnimeDINOv3 初始化 (init_ckpt=None), 1M 样本 @384, 无 EMA, 训练期 tag 擦除 λ=0.01, crossed 同角色 25%, 无事后擦除。
时间相关选项 (time_sample / loss.time) 默认关闭, 行为与 v3 一致。
"""
CFG = dict(
    exp_dir='/scratch/cxip_v4/exps/v4/base',
    seed=0,
    log_every=20,
    save_every_samples=None,
    save_final=True,
    save_dtype='bf16',
    analysis=False,
    init_ckpt=None,
    resume_every_samples=500_000,
    data=dict(
        root='/scratch/cxip_v4/data/danbooru-artist-v2',
        index='/scratch/cxip_v4/data/danbooru-artist-v2/index/train_ge30.parquet',
        exclude=None,
        transform='csip', eval_transform='native_crop',
        res=384, res_schedule=[], P=128, K=4, alpha=0.5,
        group_key=None,
        cross_key='characters', cross_frac=0.25, cross_size=4,
        avoid_key='characters',
        workers=16,
        aug=dict(zoom=(0.8, 1.25)),
        time_key='date_day', family_key='family', time_sample=None, near_days=365.0,
    ),
    model=dict(
        backbone='/data/neko/cxip_v3/models/AnimeDINOv3-timm',
        finetune='full', n_last=6, lora_rank=32,
        patch_drop=0.5, patch_drop_off_frac=0.1,
        compile=True, grad_ckpt=10,
        head='query', pool='query', num_queries=16,
        style_layers=(4, 8, 12, 16, 20, 24), style_stats='mean_std', token_dim=512,
        out_dim=768, matryoshka=(768, 512, 256, 128),
    ),
    loss=dict(
        arc_weight=0.0, siglip_weight=1.0,
        subcenters=3, scale=30.0,
        dynamic_margin=True, m_min=0.05, m_max=0.5,
        imprint=True,
        arc_negatives='batch',
        time=dict(mode='none', window_days=365.0, drift=None, curve='global', tau_level=0.8),
    ),
    optim=dict(
        lr_backbone=2e-5, lr_head=2e-4, layer_decay=0.9, weight_decay=0.05,
        warmup_steps=100, min_lr_ratio=0.01, grad_clip=1.0,
        total_samples=1_000_000, lp_samples=30_000,
        ema=None, lr_debias=1e-3,
    ),
    debias=dict(tag_weight=0.01, char_weight=0.0, char_min_count=20, hidden=1024),
    eval=dict(
        every_samples=250_000, res=384,
        sets=[
            dict(name='t100', root='/data/neko/cxip_v3/data/danbooru-artist-v1',
                 index='/data/neko/cxip_v3/data/danbooru-artist-v1/index/test100_0918.parquet', max_per_class=30),
        ],
    ),
)
