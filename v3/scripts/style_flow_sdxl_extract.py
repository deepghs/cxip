"""SDXL 画师集 (dghs-wip/SDXL_large_modified_private) 流式提 CSIP v3 特征: 按 tar 索引 Range 下载 (含前 512B tar 头
取 mtime), 内存里解码, 不落盘图片。同时记一个廉价的彩色度 (Hasler-Süsstrunk, 128px 缩略图), 给非 Danbooru 图过滤黑白稿用。

用法 (每张卡一个分片):
  CUDA_VISIBLE_DEVICES=4 python -m v3.scripts.style_flow_sdxl_extract --manifest /scratch/sdxl_flow/manifest_v1.parquet \\
      --part 0 --nparts 3 --out /scratch/sdxl_flow/feats_v1
token 只从 ~/.config/cxip/env.sh 读, 经 curl --config - 的 stdin 传, 不进 argv。
"""
import argparse
import io
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

Image.MAX_IMAGE_PIXELS = None
REPO = 'dghs-wip/SDXL_large_modified_private'


def load_env():
    # env.sh 里有 $VAR 引用, 交给 bash 展开; 值只进内存
    r = subprocess.run(['bash', '-c', 'source ~/.config/cxip/env.sh && printf "%s\\0%s" "$HF_TOKEN" "$HF_ENDPOINT"'],
                       capture_output=True, check=True)
    tok, ep = r.stdout.decode().split('\0')
    return dict(HF_TOKEN=tok, HF_ENDPOINT=ep)


ENV = load_env()


def fetch(shard, offset, size, tries=5):
    """返回 (tar 头 mtime, 图片字节)。范围 = [offset-512, offset+size)。"""
    cfg = (f'header = "Authorization: Bearer {ENV["HF_TOKEN"]}"\n'
           f'header = "Range: bytes={offset - 512}-{offset + size - 1}"\n')
    url = f'{ENV["HF_ENDPOINT"]}/datasets/{REPO}/resolve/main/{shard}.tar'
    for k in range(tries):
        r = subprocess.run(['curl', '-sL', '--fail', '--config', '-', url], input=cfg.encode(), capture_output=True)
        b = r.stdout
        if r.returncode == 0 and len(b) == size + 512:
            mt = int(b[136:148].strip(b'\0 ') or b'0', 8)
            return mt, b[512:]
        time.sleep(1 + 2 * k)
    raise IOError(f'fetch failed {shard}@{offset} rc={r.returncode} got={len(b)}')


def colorfulness(img):
    a = np.asarray(img.resize((128, 128)), dtype=np.float32)
    rg = a[..., 0] - a[..., 1]
    yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def load_one(row):
    try:
        mt, b = fetch(row.shard, row.offset, row.size)
        im = Image.open(io.BytesIO(b))
        im.draft('RGB', (1280, 1280))
        if im.mode in ('RGBA', 'LA', 'P'):
            rgba = im.convert('RGBA')
            canvas = Image.new('RGB', rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.split()[-1])
            im = canvas
        else:
            im = im.convert('RGB')
        if max(im.size) > 1600:
            s = 1600 / max(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BICUBIC)
        return mt, colorfulness(im), im
    except Exception as e:  # 坏图记下, 不中断
        print('ERR', row.path, repr(e)[:200], flush=True)
        return -1, np.nan, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--part', type=int, required=True)
    ap.add_argument('--nparts', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='/data/neko/cxip_v3/release/AnimeCSIP-v3')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=8000)
    ap.add_argument('--threads', type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(4)  # 否则 OMP 线程池按 224 核开, 空转把整机拖慢
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.manifest)
    df = df.iloc[args.part::args.nparts].reset_index(drop=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    proc = AutoImageProcessor.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        for c0 in range(0, len(df), args.chunk):
            fn = out / f'part{args.part}_{c0 // args.chunk:03d}.npz'
            if fn.exists():
                continue
            sub = df.iloc[c0:c0 + args.chunk]
            feats, mts, cols, ok = [], [], [], []
            it = ex.map(load_one, sub.itertuples())
            batch, bidx = [], []
            for i, (mt, cf, im) in enumerate(it):
                mts.append(mt)
                cols.append(cf)
                if im is not None:
                    batch.append(im)
                    bidx.append(i)
                if len(batch) == args.batch_size or (i == len(sub) - 1 and batch):
                    with torch.no_grad():
                        f = model.get_image_features(proc(batch)['pixel_values'], normalize=False).float().cpu().numpy()
                    feats.append(f)
                    ok.extend(bidx)
                    batch, bidx = [], []
            F = np.zeros((len(sub), feats[0].shape[1]), np.float16)
            F[ok] = np.concatenate(feats).astype(np.float16)
            valid = np.zeros(len(sub), bool)
            valid[ok] = True
            np.savez(fn, feats=F, valid=valid, path=sub.path.values.astype(str), mtime=np.array(mts, np.int64),
                     colorfulness=np.array(cols, np.float32))
            n = c0 + len(sub)
            print(f'part{args.part} {n}/{len(df)} {n / (time.time() - t0):.1f} img/s', flush=True)


if __name__ == '__main__':
    main()
