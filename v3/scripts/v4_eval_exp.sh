#!/bin/bash
# CSIP v4 单实验评测: v4_eval_exp.sh <gpuA> <gpuB> <exp_dir> <name>
#   gpuA: 特征提取 gap_feats exp <exp> V4/eval/bench2_v1/<name> --sets bench2_b1 bench2_b2 csip_eval_public
#         (native 全图协议; 供 bench2_eval 读 V4/eval/bench2_v1/<name>/feats, 缩放 / 偏置在 <name>/meta.json)
#   gpuB: 偏置探针 v3.eval_exp <exp> --sets test100_0918 (crop 协议, 含 I_content / I_char, 结果 <exp>/eval/suite.json)
#   两步在两张卡上同时跑, 都结束后打印输出路径。
# 任一输出已存在就跳过该步 (不覆盖; 要重跑就换 name / 实验目录); 两步都跳过时不看 GPU。
# 要跑的步骤用到的卡上有计算进程 -> 退出码 2 (不抢占, 与 run_v4.sh 一致); 任一步失败 -> 退出码 1。
# 环境变量 V4_EVAL_ROOT 可改特征根目录 (默认 /scratch/cxip_v4/eval/bench2_v1), V4_LOGS 可改日志目录。
set -u
if [[ $# -ne 4 ]]; then
  echo "usage: $0 <gpuA> <gpuB> <exp_dir> <name>" >&2; exit 64
fi
GA=$1; GB=$2; EXP=${3%/}; NAME=$4
WT=/data/neko/cxip-wt/csip-v4-plan2
PY=/home/rainbowneko/miniconda3/envs/cxip/bin/python
ROOT=${V4_EVAL_ROOT:-/scratch/cxip_v4/eval/bench2_v1}
LOGS=${V4_LOGS:-/scratch/cxip_v4/logs}
OUT="$ROOT/$NAME"
SUITE="$EXP/eval/suite.json"
SETS="bench2_b1 bench2_b2 csip_eval_public"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [[ "$GA" == "$GB" ]]; then echo "gpuA and gpuB must differ" >&2; exit 64; fi
[[ -d "$EXP" ]] || { echo "no such exp dir: $EXP" >&2; exit 1; }

run_a=1; run_b=1
if [[ -e "$OUT/meta.json" || -e "$OUT/feats" ]]; then
  echo "skip feats: $OUT already exists"; run_a=0
fi
if [[ -e "$SUITE" ]]; then
  echo "skip bias probe: $SUITE already exists"; run_b=0
fi

busy=0
check_gpu() {   # <gpu>
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$1") || { echo "nvidia-smi failed on GPU $1" >&2; busy=1; return; }
  if [[ -n "$pids" ]]; then
    echo "refuse: GPU $1 has compute processes: $(echo $pids | tr '\n' ' ')" >&2
    ps -o pid,user,etime,args -p "$(echo $pids | tr ' \n' ',,' | sed 's/,*$//')" >&2 2>/dev/null
    busy=1
  fi
}
[[ $run_a -eq 1 ]] && check_gpu "$GA"
[[ $run_b -eq 1 ]] && check_gpu "$GB"
[[ $busy -eq 1 ]] && exit 2
if [[ $run_a -eq 0 && $run_b -eq 0 ]]; then
  echo "feats: $OUT/feats"; echo "bias:  $SUITE"; exit 0
fi

cd "$WT" || exit 1
mkdir -p "$LOGS"
pa=""; pb=""
if [[ $run_a -eq 1 ]]; then
  echo "$(date '+%F %T') feats on GPU $GA -> $OUT (log $LOGS/v4_eval_${NAME//\//_}_feats.log)"
  CUDA_VISIBLE_DEVICES=$GA PYTHONPATH=. $PY -m v3.scripts.gap_feats exp "$EXP" "$OUT" --sets $SETS \
    >> "$LOGS/v4_eval_${NAME//\//_}_feats.log" 2>&1 &
  pa=$!
fi
if [[ $run_b -eq 1 ]]; then
  echo "$(date '+%F %T') bias probe on GPU $GB -> $SUITE (log $LOGS/v4_eval_${NAME//\//_}_bias.log)"
  CUDA_VISIBLE_DEVICES=$GB PYTHONPATH=. $PY -m v3.eval_exp "$EXP" --sets test100_0918 \
    >> "$LOGS/v4_eval_${NAME//\//_}_bias.log" 2>&1 &
  pb=$!
fi
rc=0
if [[ -n "$pa" ]]; then wait "$pa" || { echo "feats FAILED (see $LOGS/v4_eval_${NAME//\//_}_feats.log)" >&2; rc=1; }; fi
if [[ -n "$pb" ]]; then wait "$pb" || { echo "bias probe FAILED (see $LOGS/v4_eval_${NAME//\//_}_bias.log)" >&2; rc=1; }; fi
echo "feats: $OUT/feats"
echo "bias:  $SUITE"
exit $rc
