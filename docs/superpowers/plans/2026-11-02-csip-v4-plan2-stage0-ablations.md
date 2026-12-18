# CSIP v4 Plan 2：阶段 0 模型、漂移估计、年代工具雏形、P2 消融 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** 完成 spec §6 的 P1 和 P2：
- P1：训阶段 0 "同期画风" 模型；估出每画师漂移曲线并存成查找表；做出年代工具雏形 (`year` / `style_year` / `date_conflict`)；抽 8-10 个画师的接触表给用户看。
- P2：消融 A0、A1、A2、A3g、A3a、(A4)、A5、A6，每个约 1M 样本 @384；在 benchmark v2 dev 上按 G1-G5 选出配方。

最后停在用户检查点：选出的配方，加上 P3 扩量 / 长训的 GPU 窗口确认。P3-P5 不在本计划内。

**Architecture：**

训练侧有三处改动，都是在 v3 训练栈 (`v3/train_cxip.py`) 上加选项，默认值保持 v3 的行为不变：
1. **逐样本元数据通道**：`load_train_df` 额外返回 `date_day` / `family` 等逐样本数组 (`aux`)。训练循环按 batch 的 `idx` 取出这些数组，交给损失。
2. **时间核目标** (`v3/time_kernel.py`)：`GatheredSigLIP` 把每对的 0/1 目标换成 `(target, weight)`。模式有四种：
   - `none`：v3 原样；
   - `window`：|Δt| ≤ 1 年为 1，更远的对忽略；
   - `period`：硬时期，同期为 1，跨期忽略；
   - `kernel`：y = r(|Δt|)，查表得到。
   同族的对权重为 0。
3. **采样器时间模式**：`PKBatchSampler` 的 K 张图围绕锚点取。`near` 模式全在 1 年内；`spread` 模式一半在 1 年内、一半更远。

漂移估计是纯 CPU 计算 (`v3/eval/drift.py`)：
- 输入：阶段 0 模型在训练子集上的特征 (每画师 ≤96 张，在时间上均匀取)。
- 处理：同日合并 → 只用彩色 → 内容控制 → 分桶保持度 → 经验贝叶斯收缩 → 等渗回归。
- 输出：`drift_table.npz`，内含每画师曲线、全体曲线和 τ0.8。

评测全部复用 P0 的 `bench2_eval`。本计划只加两样：多参照配对差，以及一张 G1-G5 门槛表。

**Tech Stack：**
- Python 3 (`/home/rainbowneko/miniconda3/envs/cxip/bin/python`，下文记作 `$PY`)；
- torch / torchrun (DDP, NCCL)；
- numpy / pandas / pyarrow / scikit-learn (`IsotonicRegression`) / scipy；
- Pillow；
- pytest。

**Spec：** `docs/csip_next_plan_2026-10-27_zh.md` (已批准，含 2026-11-01 P0 检查点注记)。实施者要读 spec 的 §1 (G1-G5)、§4.2-4.6、§4.8、§6 和本计划。P0 结果在 `docs/csip_v4_p0_baseline_zh.md`。

**P0 之后的新增结论 (写进本计划的决定，2026-11-02)：**
- **事后擦除不进 v4 消融。** x4 + 事后擦除 (kc3/kh4) 的验证结果 (`/scratch/cxip_v4/eval/bench2_v1/results_x4erase_{test,dev}`)：
  - 代价：在 bench2 上让 PR-AUC 降 0.03-0.05；
  - 效果：B1 同角色误报 (`same_char_fpr@fpr1e-3`) 只降 0.004，B2 不降。
- **去偏只在训练中做** (tag λ 和 crossed 同角色难负)，A5 是重点消融。
- **G4 的同角色误报一律按 `same_char_fpr@fpr1e-3` 判**，B1 和 B2 都要看，不只看 I_char。

## Global Constraints

- **工作目录与分支：**
  - 所有命令在 worktree `/data/neko/cxip-wt/csip-v4-plan2` (分支 `csip-v4-plan2`，从 `csip-v4-p0` 分出) 里运行。
  - 训练和评测也从这里启动，不 `cd /data/neko/cxip`。
  - 命令前缀：`cd /data/neko/cxip-wt/csip-v4-plan2 && CUDA_VISIBLE_DEVICES=<...> PYTHONPATH=. $PY ...`。
  - 测试：`CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY -m pytest v3/tests/<file> -q`。
- **新配置文件全部写成字面量 dict**，不 `runpy` 到 `/data/neko/cxip/...` (那里的 `csip_final.py` / `csip_p2_base.py` 属于主 checkout，可能和本分支不一致)。
- **所有 python 命令都显式设 `CUDA_VISIBLE_DEVICES`：** CPU 任务设为空。
- **GPU 使用规则：**
  - 默认用 4-7 号卡。
  - 2026-11-02 起，任何**没有计算进程**的空闲卡都可以用。
  - 启动前先跑 `nvidia-smi`，把占用情况贴进运行报告。
  - 不抢占别人的任务。
- **存储与写入：**
  - checkpoint、特征、漂移表、接触表一律放 `/scratch/cxip_v4/` (下文记作 `V4`)。
  - 实验目录：`V4/exps/<name>`。
  - 不写大量小文件：特征每个分片一个 npz。
  - 任何输出已存在时拒绝覆盖。要重跑就换名字。
- **不删除任何已有数据。** 确实要删时，先列清单，得到用户确认后再删。
- **公开仓库：** `deepghs/cxip` 是公开仓库，仓库里不能放画师名、图片或来源链接。
  - 测试一律用合成数据。
  - 接触表和画师名映射只放 `V4` 下。
  - 报告里不写画师名。
- **接触表只放 Danbooru 分级 g / s 的图。**
- **git：**
  - 作者用 IrisRainbowNeko <rainbow-neko@outlook.com>，不加任何 AI 署名或 Co-authored-by。
  - 每个任务只 add 自己的文件。
  - 不 push，不 merge。
  - 不动 `v3/scripts/style_flow_sdxl_*.py`。
- **v3 行为不变：** 所有新选项的默认值必须让 `train_cxip` 的行为与改动前逐位一致 (损失值、batch 组成)。
- **[RUN] 任务由控制者直接执行，不派实现者。** 验收看产出文件和数字。长任务用 nohup 后台跑，日志放 `V4/logs/`。
- **评测口径：**
  - 调参和选配方只看 dev split。
  - bootstrap 按画师重采样 1000 次，种子 0 (沿用 P0 的 R22 加权)。
  - 差异小于种子噪声不下结论。种子噪声取 A0 两个种子在该指标上的差的绝对值，与 0.006 取较大者。
- **消融的统一设置：**
  - 从 AnimeDINOv3 初始化 (`init_ckpt=None`)；
  - 1,000,000 样本 @384，无 640 末段；
  - 不用 EMA；
  - 训练期 tag 擦除 λ = 0.01，crossed 同角色 25%；
  - 无事后擦除。
  - 以上除非该消融要改的正是这一项。

## Review Focus

1. **默认值回归：** 新代码路径在 `time=None` 且 `mode='none'` 时，batch 组成和损失要与旧代码逐位一致。由 Task 2 的 `test_none_mode_matches_v3` 和 Task 3 的 `test_time_none_unchanged` 覆盖。
2. **v2 的 `general` 格式：** v2 是空格分隔、带下划线的格式。tag 擦除在它上面不能静默得到全 0 目标。由 Task 1 的 `test_v2_general_format` 覆盖，另加一个断言：真实 v2 index 前 10 万行里，至少有一个 tag 的命中率 > 0.01。
3. **时间字段的类型：** `date_day` 必须按数值进损失和采样器，不能走 `_ids` 的 factorize (那样编号顺序与时间无关)。由 Task 1 的 `test_aux_day_is_numeric` 覆盖。
4. **画师在漂移表里缺失：** A6 的 ≥10 张画师、或曲线拟合失败的画师，要回退到全体曲线，不能报错或得到 NaN 目标。由 Task 2 的 `test_missing_curve_falls_back_global` 和 Task 6 的 `test_degenerate_artist_uses_global` 覆盖。
5. **时间池不足时的采样器回退：**
   - 画师所有图都在 1 年内时，`spread` 模式不能少给图或重复取同一张 (总数 ≥ K 时)；
   - 画师所有图都相隔很远时，`near` 模式也是同样要求。

   由 Task 3 的 `test_time_fallback_pools` 覆盖。

---

## 文件结构

| 文件 | 职责 | 任务 |
|-|-|-|
| `v3/debias.py` (改) | `parse_general` 兼容 v1 / v2 两种 `general` 格式 | 1 |
| `v3/train_cxip.py` (改) | `load_train_df` 返回 `aux`；训练循环把 batch 的 aux 交给损失；`make_train_loader` 把时间传给采样器 | 1, 4 |
| `v3/configs/csip_v4_base.py` (新) | v4 消融 / 阶段 0 的字面量基础配置 | 1 |
| `v3/time_kernel.py` (新) | `TimeKernel`、`sample_aux`：逐对 (target, weight) | 2 |
| `v3/losses.py` (改) | `GatheredSigLIP` / `MatryoshkaLoss` 接收 `aux` 和 `kernel` | 2 |
| `v3/data/pk_sampler.py` (改) | `time` / `time_mode` / `near_days` | 3 |
| `v3/tests/smoke_train_cxip.py` (新) | 针对 `train_cxip` 的 DDP 冒烟 (2 卡，合成数据) | 4 |
| `v3/scripts/run_v4.sh` (新) | 训练启动器：查空闲卡，拒绝已有实验，nohup torchrun | 4 |
| `v3/scripts/index_feats.py` (新) | 训练子集选择 (`select`)、分片多卡提特征 (`extract`)、合并 (`merge`) | 5 |
| `v3/eval/drift.py` (新) | 漂移估计：同日合并、彩色筛选、内容控制、收缩、等渗；`DriftFit`；`period_ids` | 6 |
| `v3/scripts/drift_cli.py` (新) | `fit` (训练子集 → 漂移表)；`speeds` (bench 集 → 每画师 τ0.8 与模型间 Spearman) | 6 |
| `v3/eval/bench2.py`、`v3/scripts/bench2_eval.py` (改) | `refs`：对多个参照模型输出配对差 | 7 |
| `v3/scripts/v4_gates.py` (新) | G1-G5 门槛表与消融对比表 (markdown) | 7 |
| `v3/scripts/v4_eval_exp.sh` (新) | 对一个实验：bench 特征 + crop 偏置探针 | 7 |
| `v3/eval/era.py`、`v3/scripts/era_tool.py` (新) | 年代工具雏形：逐图 / 逐画师输出 | 10 |
| `v3/scripts/era_sheets.py` (新) | 接触表 (只放 g / s，输出到 `V4`) | 10 |
| `docs/csip_v4_p2_ablation_zh.md` (新) | P1 / P2 报告 | 14 |

---

## P1：阶段 0 与漂移估计

### Task 1：v2 训练数据接入 (tag 解析、逐样本 aux、v4 基础配置)

**Files:**
- Modify: `v3/debias.py` (`build_tag_targets`，约 :44)
- Modify: `v3/train_cxip.py` (`load_train_df`，:75-110)
- Create: `v3/configs/csip_v4_base.py`
- Test: `v3/tests/test_debias.py`、`v3/tests/test_train_ids.py`、`v3/tests/test_v4_config.py` (新)

**Interfaces:**
- Produces:
  - `parse_general(s: str | None) -> list[str]`，返回下划线形式的 tag 列表。判断规则：含 `', '` 按 v1 处理 (逗号分隔，空格换成 `_`)；否则按空白切分 (v2)。空值或 None 返回 `[]`。
  - `load_train_df(dc) -> (df, num_classes, ids, aux)`。`aux: dict[str, np.ndarray]`，键：
    - `'day'`：float64，`df[dc['time_key']]`，没有该键时不出现；
    - `'family'`：int64，`df[dc['family_key']]`，没有该键时不出现。

    调用方 (`main`) 同步改成四元组。
  - `v3/configs/csip_v4_base.py` 里的 `CFG`，键和值见 Step 5。

- [ ] **Step 1：写失败的测试**

```python
# v3/tests/test_debias.py
def test_parse_general_formats():
    assert parse_general('1girl, black hair, smile') == ['1girl', 'black_hair', 'smile']
    assert parse_general('1boy blue_shirt  open_mouth') == ['1boy', 'blue_shirt', 'open_mouth']
    assert parse_general('') == [] and parse_general(None) == []

def test_v2_general_format(monkeypatch):
    # vocab 用空格形式 ('black hair')；df 的 general 用 v2 格式
    # → build_tag_targets 的 bits 在 'black hair' 列上，对含 black_hair 的行为 1，其余行为 0
    ...

# v3/tests/test_train_ids.py
def test_aux_day_is_numeric(tmp_path):
    # 写一个 6 行的小 parquet (date_day 乱序，family 整数)，dc 带 time_key='date_day', family_key='family'
    df, C, ids, aux = load_train_df(dc)
    assert aux['day'].dtype == np.float64 and np.array_equal(aux['day'], df['date_day'].to_numpy(np.float64))
    assert aux['family'].dtype == np.int64
    # 不给 time_key / family_key 时 aux == {}

# v3/tests/test_v4_config.py
def test_v4_base_is_literal():
    src = Path('v3/configs/csip_v4_base.py').read_text()
    assert 'runpy' not in src and '/data/neko/cxip/' not in src
    cfg = load_cfg('v3/configs/csip_v4_base.py', [])
    assert cfg['init_ckpt'] is None and cfg['optim']['ema'] is None
    assert cfg['loss']['time']['mode'] == 'none' and cfg['data']['time_sample'] is None
```

- [ ] **Step 2：运行测试，确认失败**

运行：`CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY -m pytest v3/tests/test_debias.py v3/tests/test_train_ids.py v3/tests/test_v4_config.py -q`
预期：FAIL (`parse_general` 不存在；`load_train_df` 返回三元组；配置文件不存在)

- [ ] **Step 3：实现**

- `build_tag_targets` 改用 `parse_general`。vocab 的 tag 名也统一转成下划线形式再匹配。
- `load_train_df` 按上面的接口加 `aux`。时间列不经过 `_ids`。

- [ ] **Step 4：在真实 v2 index 上加一个快速检查测试**

`test_v2_tag_hits_real`：没有 `train_ge30.parquet` 时 skip。读 `columns=['general']` 的前 100,000 行，用真实 vocab 跑 `build_tag_targets`，断言至少有一个 tag 的行命中率 > 0.01，且全部 tag 的命中率之和 > 1.0。

- [ ] **Step 5：写 `v3/configs/csip_v4_base.py`**

`CFG` 是字面量 dict，取值如下：
- 顶层：
  - `exp_dir='/scratch/cxip_v4/exps/v4/base'`，`seed=0`，`log_every=20`
  - `save_every_samples=None`，`save_final=True`，`save_dtype='bf16'`
  - `analysis=False`，`init_ckpt=None`，`resume_every_samples=500_000`
- `data`：
  - `root='/scratch/cxip_v4/data/danbooru-artist-v2'`
  - `index='/scratch/cxip_v4/data/danbooru-artist-v2/index/train_ge30.parquet'`，`exclude=None`
  - `transform='csip'`，`eval_transform='native_crop'`
  - `res=384`，`res_schedule=[]`，`P=128`，`K=4`，`alpha=0.5`
  - `group_key=None`，`cross_key='characters'`，`cross_frac=0.25`，`cross_size=4`
  - `avoid_key='characters'`，`workers=16`，`aug={'zoom': (0.8, 1.25)}`
  - `time_key='date_day'`，`family_key='family'`，`time_sample=None`，`near_days=365.0`
- `model`：
  - `backbone='/data/neko/cxip_v3/models/AnimeDINOv3-timm'`
  - `finetune='full'`，`n_last=6`，`lora_rank=32`
  - `patch_drop=0.5`，`patch_drop_off_frac=0.1`，`compile=True`，`grad_ckpt=10`
  - `head='query'`，`pool='query'`，`num_queries=16`
  - `style_layers=(4, 8, 12, 16, 20, 24)`，`style_stats='mean_std'`，`token_dim=512`
  - `out_dim=768`，`matryoshka=(768, 512, 256, 128)`
- `loss`：
  - `arc_weight=0.0`，`siglip_weight=1.0`，`subcenters=3`，`scale=30.0`
  - `dynamic_margin=True`，`m_min=0.05`，`m_max=0.5`，`imprint=True`，`arc_negatives='batch'`
  - `time={'mode': 'none', 'window_days': 365.0, 'drift': None, 'curve': 'global', 'tau_level': 0.8}`
- `optim`：
  - `lr_backbone=2e-5`，`lr_head=2e-4`，`layer_decay=0.9`，`weight_decay=0.05`
  - `warmup_steps=100`，`min_lr_ratio=0.01`，`grad_clip=1.0`
  - `total_samples=1_000_000`，`lp_samples=30_000`，`ema=None`，`lr_debias=1e-3`
- `debias`：`tag_weight=0.01`，`char_weight=0.0`，`char_min_count=20`，`hidden=1024`
- `eval`：
  - `every_samples=250_000`，`res=384`
  - `sets=[{'name': 't100', 'root': '/data/neko/cxip_v3/data/danbooru-artist-v1', 'index': '/data/neko/cxip_v3/data/danbooru-artist-v1/index/test100_0918.parquet', 'max_per_class': 30}]`

- [ ] **Step 6：运行测试，确认通过；再跑全套测试**

运行：
1. `... -m pytest v3/tests/test_debias.py v3/tests/test_train_ids.py v3/tests/test_v4_config.py -q`
2. `... -m pytest v3/tests -q -x --ignore=v3/tests/smoke_train.py`

预期：PASS

- [ ] **Step 7：Commit**

```bash
git add v3/debias.py v3/train_cxip.py v3/configs/csip_v4_base.py v3/tests/test_debias.py v3/tests/test_train_ids.py v3/tests/test_v4_config.py
git commit -m "v4 data plumbing: v1/v2 general parser, per-sample aux (date_day, family), literal v4 base config"
```

---

### Task 2：时间核目标与软目标 SigLIP

**Files:**
- Create: `v3/time_kernel.py`
- Modify: `v3/losses.py` (`GatheredSigLIP` :81，`MatryoshkaLoss` :110)
- Test: `v3/tests/test_time_kernel.py` (新)、`v3/tests/test_losses.py`

**Interfaces:**
- Consumes: Task 1 的 `aux` (`'day'`、`'family'`)。漂移表的格式见 Task 6 的 `DriftFit` (本任务只读 `artists`、`grid`、`curves`、`global_curve`、`tau`)。为了不依赖 Task 6，本任务的测试直接构造这些数组。
- Produces:
  - `GRID_STEP = 0.05` (年)。
  - `class TimeKernel(mode: str, window_days: float = 365.0, curves: torch.Tensor | None = None, grid_step: float = GRID_STEP)`：
    - `mode` 取 `'none' | 'window' | 'period' | 'kernel'`；
    - `curves` 形状 [C, G]，float32，第 0 行是全体曲线。
  - `TimeKernel.pair_targets(y_i, y_j, a_i: dict, a_j: dict) -> (target [n,m] float32, weight [n,m] float32)`：
    - `a_*` 的键：`'day'` (float32)、`'family'` (int64)，`period` 模式另需 `'period'` (int64)，`kernel` 模式另需 `'curve'` (int64)。
    - 自对的权重由调用方清零，本函数不处理。
  - `sample_aux(df, labels, time_cfg: dict, base_aux: dict) -> (aux: dict[str, np.ndarray], curves: np.ndarray | None)`：
    - 只在 `period` / `kernel` 模式下读 `time_cfg['drift']` (npz 路径)；
    - `kernel` 模式：`curve='global'` 时每个样本的 `curve` 为 0；`curve='artist'` 时按 `df['artist']` 查漂移表的行号 + 1，表里没有的画师为 0；
    - `period` 模式：用 Task 6 的 `period_ids(labels, day, tau_years)`，其中 `tau_years` 是每样本所属画师在 `tau_level` 下的 τ，表里没有的画师用全体曲线的 τ。为了不依赖 Task 6，本任务在 `time_kernel.py` 里自己实现同名同义的 `period_ids`，Task 6 从这里 import。
  - `GatheredSigLIP.forward(emb, label, sim_module, aux=None, kernel=None)`；`MatryoshkaLoss.forward(emb, label, sim_module, aux=None, kernel=None)` 原样往下传。`aux` 是本地 batch 的张量 dict，函数内部对每个键都做 `gather_nograd`。

**规则 (按 spec §4.4 和 §4.2)：**

| 对 | `none` | `window` | `period` | `kernel` |
|-|-|-|-|-|
| 不同 label | t=0, w=1 | t=0, w=1 | t=0, w=1 | t=0, w=1 |
| 同 label、同 family | t=1, w=0 | t=1, w=0 | t=1, w=0 | t=1, w=0 |
| 同 label、不同 family | t=1, w=1 | \|Δday\| ≤ window_days：t=1, w=1；否则 w=0 | 同 period：t=1, w=1；否则 w=0 | t = interp(curves[curve_i], \|Δday\|/365.25 / grid_step)，w=1 |

几点说明：
- `none` 模式下 family 也不屏蔽，与 v3 逐位一致 (Review Focus 1)。family 屏蔽只在另外三种模式下生效。
- `kernel` 的插值：网格点 g·grid_step，g = 0..G-1 之间做线性插值；超出网格取最后一个值；结果裁到 [0, 1]。
- 损失 = Σ w·BCE(logit, t) / Σ w，自对的 w = 0。

- [ ] **Step 1：写失败的测试** (`v3/tests/test_time_kernel.py`；单进程，gather 是恒等)

```python
def test_none_mode_matches_v3():           # 同一组 emb / label，new(aux=None) 与 new(kernel=TimeKernel('none')) 都等于旧公式 (逐位)
def test_window_ignores_far_pairs():       # 同 label：day 差 400 → w=0；差 300 → t=1, w=1；与暴力 loss 一致 (1e-6)
def test_family_pairs_ignored():           # 非 none 模式：同 family 的对 w=0
def test_period_mode():                    # 同 label 同 period → t=1；不同 period → w=0
def test_kernel_targets_interp():          # curves[1] = 线性 1→0 (0..10 年)；Δ=2.5 年 → t=0.75 (1e-5)；超出网格 → 最后一个值
def test_missing_curve_falls_back_global():# sample_aux(curve='artist')：表里没有的画师 curve==0
def test_sample_aux_period_ids():          # 两个画师，tau=1 年：天数 0、200、400、800 → period 0、0、1、2 (按画师各自从最早一天起算)
def test_soft_loss_grad_finite():          # kernel 模式下 loss.backward() 后，emb.grad 全部有限
```

- [ ] **Step 2：运行测试，确认失败**

运行：`CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY -m pytest v3/tests/test_time_kernel.py -q`
预期：FAIL (模块不存在)

- [ ] **Step 3：实现 `v3/time_kernel.py`，并修改 `v3/losses.py`**

`aux=None` 或 `kernel is None` 时，走原来的代码路径不变。

- [ ] **Step 4：运行测试，确认通过；再跑 `test_losses.py` 和全套测试**

预期：PASS

- [ ] **Step 5：Commit**

```bash
git add v3/time_kernel.py v3/losses.py v3/tests/test_time_kernel.py v3/tests/test_losses.py
git commit -m "time kernel: per-pair (target, weight) for window/period/kernel modes; soft-target GatheredSigLIP"
```

---

### Task 3：采样器时间模式

**Files:**
- Modify: `v3/data/pk_sampler.py` (`__init__` :86，`_sample_class` :241)
- Test: `v3/tests/test_pk_sampler.py`

**Interfaces:**
- Produces：`PKBatchSampler(..., time: np.ndarray | None = None, time_mode: str | None = None, near_days: float = 365.0)`。
  - `time` 是逐样本的 float (天)。
  - `time_mode` 取 `None | 'near' | 'spread'`。

**规则：**
- 在 `_sample_class` 里，avoid 重排之后、`spread` 分层之前生效。`time_mode` 与已有的 `spread` 参数不能同时设置，否则 `ValueError`。
- 锚点 = 候选的第一个。有 crossed 强制样本时，强制样本就是锚点。
- 其余候选按 |t − t_anchor| ≤ near_days 分成 near 池和 far 池，两个池内都保持 avoid 优先的顺序。
- `'near'`：先取 near 池，不够时用 far 池补。
- `'spread'`：取 `K//2 − 1` 张 near，`K − K//2` 张 far。某个池不够时用另一个池补。K=4 时就是锚点 + 1 张 near + 2 张 far。
- 大类的候选池仍然是 16K 张随机样本 (沿用现有逻辑)。

- [ ] **Step 1：写失败的测试**

```python
def test_time_none_unchanged():     # time=None：与改动前同种子下的全部 batch 逐位相同 (旧实现的输出先存成 fixture)
def test_time_near_all_within():    # 每类 40 张，天数在 0..3650 均匀分布；near：每类 K 张 |t - t_anchor| <= 365
def test_time_spread_split():       # spread、K=4：每类恰好 1 张 near (锚点之外) 和 2 张 far
def test_time_fallback_pools():     # 某类全部在 100 天内：spread 仍给出 K 张不同样本；某类全部相隔 > 2 年：near 同样
def test_time_forced_is_anchor():   # cross_ids + spread：强制样本在该类 K 张的第一位，其余按它分池
def test_time_rank_split_and_resume():  # 多 rank 拼起来等于全局 batch；start_batch 续跑一致
```

`test_time_none_unchanged` 要求实施者在修改前，用当前代码生成一个小 fixture：40 类、seed 0、5 个 batch 的索引数组，存成 `v3/tests/data/pk_none_fixture.npy`，然后断言修改后完全相同。

- [ ] **Step 2：运行测试，确认失败**

运行：`... -m pytest v3/tests/test_pk_sampler.py -q`
预期：新测试 FAIL

- [ ] **Step 3：按上面的规则实现**

- [ ] **Step 4：运行 `test_pk_sampler.py` 和全套测试，确认通过**

- [ ] **Step 5：Commit**

```bash
git add v3/data/pk_sampler.py v3/tests/test_pk_sampler.py v3/tests/data/pk_none_fixture.npy
git commit -m "PKBatchSampler: time-anchored near/spread modes"
```

---

### Task 4：训练接线、CSIP 冒烟、启动器

**Files:**
- Modify: `v3/train_cxip.py`
  - `make_train_loader` :112：`time` 和 `time_mode` 传给采样器；
  - `main` :313：构建 `TimeKernel` 和 aux 张量；
  - 训练循环 :442-493：按 `idx` 取出 aux，送进 `TrainWrapper.forward`；
  - `TrainWrapper.forward` :216：增加 `aux=None` 参数，传给损失。
- Create: `v3/tests/smoke_train_cxip.py`、`v3/scripts/run_v4.sh`

**Interfaces:**
- Consumes：
  - Task 1：`load_train_df` 的四元组；
  - Task 2：`TimeKernel`、`sample_aux`、损失的 `aux` / `kernel` 参数；
  - Task 3：采样器的 `time` / `time_mode` / `near_days`。
- Produces：
  - 配置键 `loss.time.*`、`data.time_sample`、`data.near_days` 生效。
  - 日志多两项：每步的 `pos_w` (本地 batch 中 w>0 的同 label 对的比例) 和 `mean_t` (这些对的平均目标)。
  - `run_v4.sh <gpus> <port> <name> [key=val ...]`。

**`run_v4.sh` 的行为：**
1. `cd` 到 worktree。
2. 若 `V4/exps/<name>` 已存在，退出码 1，拒绝启动。
3. 对 `<gpus>` 里每张卡运行 `nvidia-smi --query-compute-apps=pid --format=csv,noheader -i <g>`。有任何进程就退出码 2，并打印占用。
4. 打印 `nvidia-smi` 摘要。
5. `mkdir V4/exps/<name>`。
6. 用 nohup 运行：

```
CUDA_VISIBLE_DEVICES=<gpus> $PYDIR/torchrun --nproc_per_node <n> --master_port <port> -m v3.train_cxip --config v3/configs/csip_v4_base.py exp_dir=V4/exps/<name> <overrides>
```

   输出写到 `V4/exps/<name>/stdout.log`；结束后写 `DONE` 或 `FAILED`。
7. 打印 PID。

- [ ] **Step 1：写 `smoke_train_cxip.py`**

它 patch 的是 `v3.train_cxip`。旧的 `smoke_train.py` patch 的是 `train_ccip`，不要改它。具体做法：
- 合成数据 40 类 × 8 张，224²。
- `load_train_df` 换成返回四元组 (aux 带随机的 `day` / `family`) 的 stub。
- `make_train_loader` 返回 `(x, y, idx)` 三元组。
- 漂移表用临时 npz (2 个画师 + 全体，线性曲线)。
- 依次跑 `mode=none`、`window`、`kernel` 三次。每次的覆盖项：
  - `data.res=224`、`P=16`、`K=4`；
  - `optim.total_samples=1280`、`lp_samples=256`、`warmup_steps=2`；
  - `eval.every_samples=640`、`log_every=2`；
  - `debias.tag_weight=0`。

  每次的 exp_dir 都是 `V4/exps/_smoke_<mode>`，跑前若存在，先改名备份 (不删)。

断言：三次都正常结束，`train.jsonl` 里有有限的 `loss`；`window` / `kernel` 的日志里有 `pos_w` 和 `mean_t`。

- [ ] **Step 2：实现接线**

`main` 里，`mode != 'none'` 时：
1. `sample_aux` → 把 aux 转成 CPU 张量；
2. 每步取 `aux_b = {k: v[idx]}`，搬到 GPU；
3. 传给 `TrainWrapper`。

`TimeKernel.curves` 搬到 GPU。

- [ ] **Step 3：跑冒烟 (GPU)**

先 `nvidia-smi`，挑 2 张空闲卡。

运行：`CUDA_VISIBLE_DEVICES=<g1,g2> PYTHONPATH=. $PYDIR/torchrun --nproc_per_node 2 --master_port 29641 -m v3.tests.smoke_train_cxip`
预期：打印 `SMOKE OK none window kernel`

- [ ] **Step 4：检查 `run_v4.sh` 的拒绝路径**

1. 对一个已存在的实验名调用，确认退出码为 1；
2. 对一张有进程的卡调用 (挑一张被占用的卡)，确认退出码为 2，且没有启动任何训练。

- [ ] **Step 5：全套测试，然后 Commit**

```bash
git add v3/train_cxip.py v3/tests/smoke_train_cxip.py v3/scripts/run_v4.sh
git commit -m "train_cxip: wire time kernel + time sampler; CSIP DDP smoke; v4 launcher"
```

---

### Task 5：训练子集选择与多卡分片提特征

**Files:**
- Create: `v3/scripts/index_feats.py`
- Test: `v3/tests/test_index_feats.py` (新)

**Interfaces:**
- Produces：
  - CLI 1：`select --index <parquet> --per-artist 96 --min-color 20 --out <subset.parquet>`
    - 每个画师：彩色图 (`medium == 'color'`) ≥ `min_color` 时，只从彩色图里按 `bench2_sets.spread_pick(t_year, per_artist)` 取；否则从全部图里取，并在新列 `mono_flag=True` 上标记。
    - 输出保留列：index 的核心列 + `artist`、`label`、`date_day`、`t_year`、`family`、`medium`、`characters`、`copyrights`、`rating`、`mono_flag`。
    - 输出已存在时拒绝。
  - CLI 2：`extract --exp <exp> --subset <subset.parquet> --root <data root> --out <dir> --shard <r> --num-shards <n> [--bs 64]`
    - 处理第 r 片 (`np.array_split` 的第 r 段)。
    - 用 `load_exp_model` + `make_encode(…, NativeFullEval(short_side=640))` + `runner.extract_features(…, workers=16)` 提特征。
    - 写 `<dir>/part{r:02d}of{n:02d}.npz` (`feats` float16、`sample_key`) 和 `<dir>/meta.json` (scale, bias)。meta.json 只有 r=0 写。
    - 该分片已存在时跳过 (便于断点续跑)。
  - CLI 3：`merge --dir <dir> --subset <subset.parquet>`
    - 按 subset 的行序拼接，写 `<dir>/feats.npz` (`feats` float16、`sample_key`)。
    - 断言 sample_key 完全对齐，且特征全部有限。

- [ ] **Step 1：写失败的测试**

用合成 parquet，不读图片：

```python
def test_select_color_and_cap():    # 画师 A：50 彩色 + 10 黑白 → 取 ≤96 张，全是彩色，mono_flag False
                                    # 画师 B：5 彩色 + 40 comic → 取全部 45 张，mono_flag True
def test_select_spread_in_time():   # 300 张彩色、per-artist 96 → 选中样本的 t_year 覆盖首尾 (含最早和最晚)
def test_select_refuses_existing(tmp_path)
def test_merge_alignment(tmp_path): # 手写 3 个分片 npz (乱序 sample_key 会报错)；正常时 feats 顺序与 subset 一致
```

- [ ] **Step 2：确认失败 → Step 3：实现 → Step 4：确认通过**

- [ ] **Step 5：Commit**

```bash
git add v3/scripts/index_feats.py v3/tests/test_index_feats.py
git commit -m "index_feats: per-artist time-spread colour subset, sharded multi-GPU extraction, aligned merge"
```

---

### Task 6：漂移估计 `v3/eval/drift.py` 与 `drift_cli`

**Files:**
- Create: `v3/eval/drift.py`、`v3/scripts/drift_cli.py`
- Test: `v3/tests/test_drift.py` (新)

**Interfaces:**
- Consumes：Task 2 的 `time_kernel.GRID_STEP`、`period_ids`；`timestrata.tag_ids` (把角色 / 作品列表编码成定长 id)。
- Produces：
  - `GAP_EDGES = (0, .25, .5, 1, 2, 3, 4, 6, 10, 30)` (年)；`MIDS` 取每个桶的算术中点。
  - `GRID = np.arange(0, 30 + 1e-9, GRID_STEP)`，共 601 点。
  - `merge_days(z, day, chars, copys) -> (pz, pday, pchars, pcopys)`：单个画师内部，同一 `date_day` 的特征取均值后重新归一化，标签取并集。
  - `@dataclass DriftFit`，字段：
    - `artists: np.ndarray[str]`
    - `grid [G]`
    - `curves [A, G] float32`
    - `global_curve [G]`
    - `tau [A]` (默认 level 0.8；从未降到 0.8 时为 30.0)
    - `global_tau`
    - `n_points [A]`、`span_years [A]`、`mono_flag [A] bool`、`fallback [A] bool`
    - `raw [A, B]`、`n_pairs [A, B]`

    方法：
    - `save(path)`：npz，已存在时拒绝；
    - `load(path) -> DriftFit` (classmethod)；
    - `tau_at(level) -> np.ndarray`。
  - `fit_drift(z, artists, day, medium, chars, copys, mono_flag=None, n_ref=2000, min_pairs=5, seed=0) -> DriftFit`。
  - CLI：
    - `drift_cli fit --feats <dir>/feats.npz --subset <subset.parquet> --out <drift_table.npz>`；
    - `drift_cli speeds --set bench2_b1 --split dev --model NAME FEATS_DIR [--model ...] --out <json>`。后者对每个模型在该集合上跑 `fit_drift`，输出每画师 τ0.8，以及模型两两之间的 Spearman (只算 `span_years ≥ 4` 且 `fallback=False` 的画师)。

**算法 (spec §4.3；收缩强度和分桶是 spec 留给实施者的，这里定死)：**

1. **画师内预处理：** 用 `mono_flag` 或 `medium` 选图 (同 Task 5 的规则) → `merge_days`。
2. **基线：** `base_a` = 该画师各时间点与 `n_ref` 个随机其他画师时间点的平均 cos。全局取一次样，种子固定。
3. **成对统计：** 时间点对 (不同天) 中，只保留角色和作品标签都不相交的对 (内容控制)。按 |Δt| 落进 `GAP_EDGES` 分桶，得到每桶的平均 cos `m_ab`、方差 `s²_ab` 和对数 `n_ab`。
4. **归一化：** `ref_a` = Δt ≤ 0.5 年 (前两个桶合并) 的平均 cos，`d_a = ref_a − base_a`；`r_ab = (m_ab − base_a) / d_a`。以下两种情况该画师 `fallback=True`，曲线等于全体曲线：
   - 前两个桶合计少于 `min_pairs` 对；
   - `d_a ≤ 0.02`。
5. **全体曲线：** `R_b` = 非 fallback 画师中 `n_ab ≥ min_pairs` 的 `r_ab` 的中位数。前面接上 (0, 1.0)，在 `MIDS` 上做递减等渗回归 (权重 = 参与画师数)，再插值到 `GRID`。超过最后一个中点的部分取常数。
6. **收缩：**
   - `n_eff_ab = min(n_ab, n_points_a)`；
   - `v_ab = s²_ab / (n_eff_ab · d_a²)`；
   - `τ²_b = max(var_a(r_ab) − mean_a(v_ab), 1e-4)` (只在 `n_ab ≥ min_pairs` 的画师上算)；
   - `w_ab = τ²_b / (τ²_b + v_ab)`，`r̃_ab = w·r_ab + (1 − w)·R_b`；
   - 没有对的桶 (超出该画师的跨度)：`r̃_ab = R_b`。
7. **画师曲线：** 前面接上 (0, 1.0)，在 `MIDS` 上做递减等渗回归 (权重 `n_eff_ab + 1`) → 插值到 `GRID` → 裁到 [0, 1] → `np.minimum.accumulate`。
8. **τ：** 曲线第一次 ≤ level 的网格点。

- [ ] **Step 1：写失败的测试** (合成特征：每个画师在一个 2D 平面上以角速度 ω 随时间旋转，再加噪声；嵌入 32 维)

```python
def test_fast_vs_slow_tau():               # ω 大的画师 tau 明显更小 (快画师 tau < 慢画师 tau / 2)
def test_curve_monotone_bounded():         # 所有 curves[a] 单调不增、curves[a][0] == 1、取值 ∈ [0,1]
def test_merge_days():                     # 同一天 3 张 → 1 个点，特征 = 归一化均值，标签取并集
def test_color_only_and_mono_flag():       # 黑白图被加上大偏移：结果不受影响；彩色 < 20 的画师 mono_flag True
def test_content_control():                # 共享角色的对被人为抬高 cos：raw 与没有这些对时相同
def test_shrinkage():                      # 3 个时间点的画师曲线接近全体曲线 (max |Δ| < 0.05)；400 个点的画师接近自己的 raw
def test_degenerate_artist_uses_global():  # 全部同一天的画师：fallback True，curve == global_curve
def test_save_load_roundtrip_refuses_overwrite(tmp_path)
def test_period_ids_from_tau():            # 由 tau 推出的 period 与 time_kernel.period_ids 一致
```

- [ ] **Step 2：确认失败 → Step 3：实现 → Step 4：确认通过 (全套测试)**

- [ ] **Step 5：在真实数据上做冒烟 (CPU)**

用 P0 已有的 v3_x4 特征和 Kaloscope 特征跑：

```
drift_cli speeds --set bench2_b1 --split dev --model v3_x4 /scratch/cxip_v4/eval/bench2_v1/v3_x4/feats --model kaloscope /data/neko/cxip_v3/eval/kaloscope3/proj256/feats --out V4/drift/smoke_speeds_x4_kal.json
```

预期：两个模型间的 Spearman 在 0.6-0.85 之间 (spec §0.3 在 test100 上测得 0.76)，τ0.8 的中位数在 2-6 年之间。数值写进报告。如果超出范围，先查实现，不能调参凑数。

- [ ] **Step 6：Commit**

```bash
git add v3/eval/drift.py v3/scripts/drift_cli.py v3/tests/test_drift.py
git commit -m "drift estimation: day-merge, colour-only, content-controlled retention, EB shrinkage, isotonic curves; CLI"
```

---

### Task 7：评测接入 (多参照配对差、G1-G5 表、单实验评测脚本)

**Files:**
- Modify: `v3/eval/bench2.py` (`evaluate_set`、`threshold_transfer`、`run`)、`v3/scripts/bench2_eval.py`
- Create: `v3/scripts/v4_gates.py`、`v3/scripts/v4_eval_exp.sh`
- Test: `v3/tests/test_eval_bench2.py`、`v3/tests/test_v4_gates.py` (新)

**Interfaces:**
- Produces：
  - `bench2.run(..., refs: list[str] | None = None)`，CLI 参数 `--refs NAME ...`。默认是 `[第一个模型]`，与旧行为一致。
    - 每个参照 r，输出 `diff['{m}-vs-{r}']`，覆盖所有 m ≠ r。
    - threshold_transfer 同样输出 `diff['{m}-vs-{r}']`。
    - 同一集合的所有参照共用同一个 W。
  - `v4_gates.py --results <dev.json> --ref A0 [--bias NAME=<suite.json|const:Ic,Ichar> ...] [--seed-pair A0 A0s1] --out <md>`，输出两张表：
    - **门槛表** (每个模型一行，对照 spec §1)：
      - G1：B1 上 `pr_auc/<1y`、`pr_auc/1-3y`、`map_at_r/1y` 相对 v3_release 的差 [lo, hi]；B2 上相同三项相对 kaloscope 的差。
      - G2：`max_cross_f1_loss`，以及相对 kaloscope 的配对差。
      - G3：B1 `date_mae` 相对 v3_release 和 kaloscope 的差；B1 `inject_auroc/bad_date` 与 0.8 比较。
      - G4：B1 / B2 `same_char_fpr@fpr1e-3` 相对 v3_release 的差；I_content ≤ 0.09；I_char ≤ 0.035。
      - G5：B1 `recall@1e-3/>=6y` 相对 v3_release 的差 ≥ −0.05。

      每格标 ✓ / ✗ / ~。~ 表示 CI 跨 0。
    - **消融对比表** (相对 `--ref`)：`S = mean(B1, B2 的 Δpr_auc/<1y 与 Δpr_auc/1-3y)`，加上 G4 / G5 的关键差。给了 `--seed-pair` 时，另输出种子噪声 = max(|A0 − A0s1|, 0.006)，并把绝对值小于它的差标为 "≈"。
  - `v4_eval_exp.sh <gpuA> <gpuB> <exp_dir> <name>`：
    - 在 gpuA 上跑 `gap_feats exp <exp> V4/eval/bench2_v1/<name> --sets bench2_b1 bench2_b2 csip_eval_public`；
    - 同时在 gpuB 上跑 `v3.eval_exp <exp> --sets test100_0918` (crop 协议，含偏置探针，结果在 `<exp>/eval/suite.json`)；
    - 两个都结束后打印路径。
    - 任一输出已存在就跳过该步。

- [ ] **Step 1：写失败的测试**

```python
# test_eval_bench2.py
def test_multi_ref_diffs():  # 3 个模型、refs=['a','b']：diff 里有 b-vs-a、c-vs-a、a-vs-b、c-vs-b；
                             # c-vs-a 与 refs=None 时的结果逐位相同
# test_v4_gates.py
def test_gate_marks():       # 手写一份最小 results dict：CI 全 > 0 → ✓；跨 0 → ~；G5 差 = -0.06 → ✗
def test_seed_noise():       # seed-pair 差 0.004 → 噪声取 0.006；|Δ| = 0.005 → '≈'
```

- [ ] **Step 2：确认失败 → Step 3：实现 → Step 4：确认通过**

- [ ] **Step 5：用 P0 结果复现一张门槛表 (CPU)**

```
bench2_eval --split dev --refs v3_release kaloscope ...
```

模型同 P0 (v3_release, v3_x4, kaloscope)，输出 `V4/eval/bench2_v1/results_v4ref_dev.json`；再跑 `v4_gates.py --ref v3_x4`。

核对：同一模型对 v3_release 的差，与 `results_v2n_dev.json` 里 `v3_x4-vs-v3_release` 的值逐位相同。

- [ ] **Step 6：Commit**

```bash
git add v3/eval/bench2.py v3/scripts/bench2_eval.py v3/scripts/v4_gates.py v3/scripts/v4_eval_exp.sh v3/tests/test_eval_bench2.py v3/tests/test_v4_gates.py
git commit -m "bench2: multi-reference paired diffs; v4 G1-G5 gate table; per-exp eval script"
```

---

### Task 8 [RUN]：阶段 0 训练与验收

**产出：**
- `V4/exps/v4/stage0` (2.5M 样本 @384，约 1.6 小时)；
- bench 特征 `V4/eval/bench2_v1/v4_stage0/`；
- `V4/eval/bench2_v1/results_stage0_dev.{json,md}`；
- `V4/drift/stage0_speeds_b1dev.json`。

- [ ] **Step 1：查卡后启动**

```
nvidia-smi
run_v4.sh <4 张空闲卡> 29650 v4/stage0 loss.time.mode=window data.time_sample=near optim.total_samples=2500000
```

- [ ] **Step 2：确认训练正常**

前 200 步内检查：`pos_w` > 0.2，`loss` 下降，吞吐 ≥ 400 img/s。任何一项不满足就停下 (按 PID kill)，查原因。

- [ ] **Step 3：评测**

1. 训练结束后运行 `v4_eval_exp.sh <gA> <gB> V4/exps/v4/stage0 v4_stage0`。
2. 再运行 bench2_eval：

```
bench2_eval --split dev --model v4_stage0 V4/eval/bench2_v1/v4_stage0/feats <scale> <bias> 0 --model v3_release ... --model kaloscope ... --refs v3_release kaloscope --out .../results_stage0_dev.json --md ...md
```

   scale / bias 取 `meta.json`；v3_release 和 kaloscope 的参数见 P0 报告 §8。

- [ ] **Step 4：漂移速度一致性**

```
drift_cli speeds --set bench2_b1 --split dev --model v4_stage0 ... --model kaloscope ... --out V4/drift/stage0_speeds_b1dev.json
```

- [ ] **Step 5：验收 (spec §4.2)**

- (a) B1 dev 的 `pr_auc/<1y`：v4_stage0 − v3_release 的配对差，点估计 ≥ 0。
- (b) 漂移速度排名与 Kaloscope 的 Spearman ≥ 0.7。

处理规则：
- (a) 不满足：用同样的配方训一个 5M 的版本 (`v4/stage0_5m`)，只此一次。结果仍不满足的话，用 5M 版本继续，并在报告里注明。
- (b) 不满足：**停下，向用户报告**。漂移标签不可信时，后面的 A2 / A3 失去意义，所有路线都只能靠猜。

- [ ] **Step 6：把数字写进账本 (ledger)**

---

### Task 9 [RUN]：训练集漂移表

**产出：**
- `V4/drift/v1/subset.parquet`；
- `V4/drift/v1/feats/{part*.npz, feats.npz, meta.json}`；
- `V4/drift/v1/drift_table.npz`；
- `V4/drift/v1/summary.json`。

- [ ] **Step 1：选子集**

```
index_feats select --index V4/data/danbooru-artist-v2/index/train_ge30.parquet --per-artist 96 --min-color 20 --out V4/drift/v1/subset.parquet
```

记下行数和画师数。

- [ ] **Step 2：测吞吐**

先在单卡上对前 20,000 行跑一次 `extract` (用一个单独的输出目录 `V4/drift/v1_tp/`)，量出 img/s。

用可用卡数估总时长。超过 4 小时就把 `--per-artist` 降到 64，用新目录 `V4/drift/v1b` 重新 select，并在账本记一条 Ruling。

- [ ] **Step 3：提特征**

在 n 张空闲卡上各起一个 `extract --shard r --num-shards n` (每张卡一个进程，nohup，日志写 `V4/logs/drift_v1_r.log`)，全部完成后 `merge`。

- [ ] **Step 4：拟合漂移表**

```
drift_cli fit --feats V4/drift/v1/feats/feats.npz --subset V4/drift/v1/subset.parquet --out V4/drift/v1/drift_table.npz
```

`summary.json` 记录：
- τ0.8 的 p10 / p50 / p90；
- fallback 比例、mono 比例；
- 全体曲线在 1、2、4、6、10 年处的值。

对照 spec §0.3：1-2 年约 0.90，3-4 年约 0.80，6-10 年约 0.65。量级明显不一致时，在报告里写出来，但不调参凑数。

- [ ] **Step 5：用真实数据检查 `sample_aux`**

分别以 `mode=kernel, curve=artist` 和 `mode=period` 跑 `sample_aux`。

断言：
- 两种模式都不产生 NaN；
- `curve > 0` 的样本占比 ≥ 95%；
- 每个画师的 period 数的中位数在 1-6 之间。

把数字写进账本。

---

### Task 10：年代工具雏形与接触表

**Files:**
- Create: `v3/eval/era.py`、`v3/scripts/era_tool.py`、`v3/scripts/era_sheets.py`
- Test: `v3/tests/test_era.py` (新)

**Interfaces:**
- Consumes：
  - `dateest.style_dates(feats, labels, t_year, day, family, k=5, temp=10.0, min_candidates=10, block=None, ...)`；
  - `dateest.conflict_scores(est, t_claimed, labels, floor=0.25)`；
  - Task 6 的 `fit_drift` 和 `DriftFit`。
- Produces：
  - `annotate(df, feats, k=5, temp=10.0, conflict_thr: float | None = None) -> pd.DataFrame`
    - 输出列：`sample_key`、`year` (= `t_year`)、`date_source`、`medium`、`style_year`、`conflict_score`、`date_conflict` (bool；`conflict_thr` 为 None 时全为 False)。
    - `block` = 角色 / 作品标签 (content-controlled 版本)，用来避免 "画同一部作品" 帮忙估年份。
  - `calibrate_conflict_thr(scores) -> float`：取非 NaN 值的第 99 百分位 (即 1% 标记率；spec §8 留给实施者的值)。
  - `artist_summary(fit: DriftFit) -> pd.DataFrame`：列 `artist`、`n_points`、`span_years`、`tau08`、`mono_flag`、`fallback`。
  - CLI：`era_tool --set bench2_b1 --split dev --feats <dir> --out V4/era_v0/b1dev/`
    - 写 `images.parquet`、`artists.parquet`、`config.json` (k、temp、conflict_thr 和它的来源)。
  - CLI：`era_sheets --era V4/era_v0/b1dev --set bench2_b1 --n 9 --out V4/era_v0/sheets/`
    - 选 9 个画师：跨度 ≥ 6 年、非 fallback；按 τ0.8 的三分位各取 3 个 (快 / 中 / 慢)，种子 0。
    - 只放 rating ∈ {g, s} 的图，按年份排行，每行一个年份，每格 160px。
    - 格子下方标 `year / style_year`；`date_conflict` 的图加红框。
    - 每个画师一张 jpg，文件名用匿名编号 `artist_{i}.jpg`；编号 → 画师名的映射写 `V4/era_v0/sheets/names_private.json`。

- [ ] **Step 1：写失败的测试**

```python
def test_annotate_columns_and_nan():   # 只有 3 张图的画师 style_year 为 NaN；列齐全
def test_conflict_threshold():         # 合成分数 0..99 → 第 99 百分位
def test_conflict_flags_injected():    # 合成画师：特征随时间旋转；把 1 张图的日期改错 6 年 → 它的 conflict_score 最高并被标记
def test_sheet_rating_filter(tmp_path):# 合成 4 张 (g, s, q, e) 小图 → 接触表只排了 g、s 两张 (检查选择函数，不检查像素)
```

- [ ] **Step 2：确认失败 → Step 3：实现 → Step 4：确认通过**

- [ ] **Step 5：用阶段 0 特征运行 (CPU)**

先跑 `era_tool`，再跑 `era_sheets`。然后把 9 张 jpg 复制到 worktree 中被 git 忽略的 `.superpowers/sdd/<plan>/sheets/`，用 SendUserFile 发给用户 (status proactive)，**不等回复，继续 P2**。

`config.json` 里的 `date_mae` 和 `inject_auroc/bad_date` 抄进账本，与 Task 8 的 bench2 数字对照。

- [ ] **Step 6：Commit** (只提交代码和测试；图片和名单不进仓库)

```bash
git add v3/eval/era.py v3/scripts/era_tool.py v3/scripts/era_sheets.py v3/tests/test_era.py
git commit -m "era tool prototype: year/style_year/date_conflict, per-artist drift summary, g/s-only contact sheets"
```

---

## P2：消融

**统一流程：** 每个消融按以下步骤跑：
1. `run_v4.sh` 启动；
2. `v4_eval_exp.sh` 评测；
3. 加进同一个 bench2_eval 调用：模型顺序为 A0 在前，参照为 `--refs A0 v3_release kaloscope`，输出 `V4/eval/bench2_v1/results_p2_dev.{json,md}`。每加一批模型就整体重跑一次，旧文件改名为 `results_p2_dev.<n>.json`，不覆盖。
4. 跑 `v4_gates.py --ref A0 --seed-pair A0 A0s1`。

**并行：** 有 8 张空闲卡时，两个实验并行 (4+4，端口 29650 / 29660)；否则排队。

**`<drift>`：** 下文中指 `V4/drift/v1/drift_table.npz`。

### Task 11 [RUN]：时间目标消融 A0、A0s1、A1、A2、A3g、A3a

| 实验名 (`V4/exps/v4/p2/…`) | 覆盖项 |
|-|-|
| A0 | (无；v3 配方 + v2 数据) |
| A0s1 | `seed=1` |
| A1 | `loss.time.mode=window data.time_sample=near` |
| A2 | `loss.time.mode=period loss.time.drift=<drift> data.time_sample=spread` |
| A3g | `loss.time.mode=kernel loss.time.curve=global loss.time.drift=<drift> data.time_sample=spread` |
| A3a | `loss.time.mode=kernel loss.time.curve=artist loss.time.drift=<drift> data.time_sample=spread` |

- [ ] **Step 1：按表依次启动**，每个实验先 `nvidia-smi`，再训练、评测。

- [ ] **Step 2：重跑 bench2_eval 和 gates，生成合并后的结果和门槛表**

- [ ] **Step 3：按以下规则选时间配方 `T*`，把 Ruling 写进账本**

1. 候选：A1、A2、A3g、A3a。约束 (相对 A0，点估计)：
   - G5 的 `recall@1e-3/>=6y` 差 ≥ −0.05；
   - B1 和 B2 的 `same_char_fpr@fpr1e-3` 差都不显著变差 (CI 下界 ≤ 0)。
2. 在满足约束的候选里取 S 最大的。如果与次优的差 ≤ 种子噪声，取更简单的那个。简单程度从高到低：A1 > A2 > A3g > A3a。spec 明确规定：A3a 没有显著好于 A3g 就用 A3g。
3. 如果没有候选的 S 超过种子噪声，`T*` = A0。在报告里写明 "时间核在 1M 预算下无收益"，继续后面的消融。

- [ ] **Step 4：判断是否需要 A4**

`T*` 是 A3g 或 A3a，且它的 G5 差 < −0.05 时，触发 Task 12；否则跳过 Task 12，在账本记 "A4 not triggered"。

---

### Task 12 (条件触发)：A4 双头

仅在 Task 11 Step 4 触发时执行。此时由控制者把本任务细化成一个代码任务 (以下是已经定下的决定)，再派给实现者：

- 模型增加第二个 head 和第二个 `CalibratedSim`：`model.head2`、`model.sim2`。结构与 `head` 相同，共享骨干。
  - 画风头用 `T*` 的时间目标；
  - 身份头用 `mode='none'` (全时期正样本)。
  - 两个损失权重都是 1.0。
- 导出时两个 768 维向量都保留，默认读出用画风头。
- 评测：画风头走完整的 bench2；身份头只报 `recall@1e-3/>=6y` 和 `map_at_r/any`。
- 测试：
  - 两个 head 的梯度都流到骨干；
  - `head2` 不存在时，与单头模型的状态字典逐键相同。
- 运行：`v4/p2/A4`，其余覆盖项同 `T*`，再加 `model.dual_head=True`。

---

### Task 13 [RUN]：去偏 (A5)、类范围 (A6)、最佳配方第二种子

| 实验名 | 覆盖项 (在 `T*` 的覆盖项之上) |
|-|-|
| A5x | `data.cross_frac=0.5` (tag λ + crossed 50%) |
| A5n | `debias.tag_weight=0.0` (不去偏，crossed 25% 保留) |
| A6 | `data.index=/scratch/cxip_v4/data/danbooru-artist-v2/index/train_ge10.parquet` (≥10 张的画师中，不在漂移表里的回退到全体曲线) |
| Ts1 | `seed=1` (`T*` = A0 时省略，复用 A0s1) |

`T*` 本身就是 A5 里 "仅 tag λ" 那个变体，不重复跑。

- [ ] **Step 1：按表依次启动，评测，重跑 bench2_eval 和 gates**

- [ ] **Step 2：选去偏方案 `D*`，写进账本**

候选：`T*`、A5x、A5n。按以下顺序比较：
1. B1 和 B2 的 `same_char_fpr@fpr1e-3`；
2. I_char、I_content。

前提是 S 的代价 (相对 `T*`) 不超过种子噪声。都不好于 `T*` 时取 `T*`。G4 是否达标照实报告。

- [ ] **Step 3：判断类范围**

A6 相对 `T*` 的 S 超过种子噪声，且 G4 / G5 不变差时，推荐 ≥10。否则保持 ≥30。

---

### Task 14：P2 报告与用户检查点

**Files:**
- Create: `docs/csip_v4_p2_ablation_zh.md`

**内容 (不写画师名；每张表注明来源文件)：**
1. 阶段 0 验收数字 (Task 8)。
2. 漂移表摘要 (Task 9 的 `summary.json`)，并与 spec §0.3 对照。
3. 年代工具雏形在 B1 dev 上的数字 (Task 10)。
4. 门槛表和消融对比表 (`results_p2_dev`)，以及种子噪声。
5. 每一条选择 Ruling (`T*`、A4 是否触发、`D*`、类范围) 和依据。
6. 对 spec §4.4 "连续核可能自然降低内容偏置" 这一假设的验证结果 (A3 相对 A0 的 I_content / I_char 和 `same_char_fpr@fpr1e-3`)。
7. P3 建议：
   - 扩量曲线：最佳配方 1M / 3M / 10M，A0 1M / 3M；
   - 最终长训预算 (20-30M @384 + 3M @640)；
   - 所需 GPU 窗口 (按实测吞吐算)。

- [ ] **Step 1：写报告**

- [ ] **Step 2：Commit**

```bash
git add docs/csip_v4_p2_ablation_zh.md
git commit -m "P2 report: stage-0 acceptance, drift table, ablation gates, recipe selection"
```

- [ ] **Step 3：在检查点停下**

向用户报告：选出的配方、关键数字、P3 所需的 GPU 窗口。请用户确认后再开始 P3 (P3 另写计划)。不 push。
