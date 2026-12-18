#!/bin/bash
# CSIP v4 实验启动器: run_v4.sh <gpus> <port> <name> [key=val ...]
#   gpus: 逗号分隔的卡号 (如 4,5,6,7); name: 实验名, 可含 / (如 v4/stage0), 目录为 /scratch/cxip_v4/exps/<name>。
# 实验目录已存在 -> 退出码 1 (不覆盖, 重跑请换名); 任一卡有计算进程 -> 退出码 2 (不抢占)。
# 后台 nohup 运行 v3.train_cxip (配置 v3/configs/csip_v4_base.py + 覆盖项), 输出 <exp>/stdout.log,
# 结束后写 DONE (成功) 或 FAILED (失败)。打印后台 PID。
set -u
if [[ $# -lt 3 ]]; then
  echo "usage: $0 <gpus> <port> <name> [key=val ...]" >&2; exit 64
fi
GPUS=$1; PORT=$2; NAME=$3; shift 3
WT=/data/neko/cxip-wt/csip-v4-plan2
EXPS=/scratch/cxip_v4/exps
PY=/home/rainbowneko/miniconda3/envs/cxip/bin
CFG=v3/configs/csip_v4_base.py
cd "$WT" || exit 1

d="$EXPS/$NAME"
if [[ -e "$d" ]]; then
  echo "refuse: $d already exists (pick a new name)" >&2; exit 1
fi

busy=0
for g in ${GPUS//,/ }; do
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g") || { echo "nvidia-smi failed on GPU $g" >&2; exit 2; }
  if [[ -n "$pids" ]]; then
    echo "refuse: GPU $g has compute processes: $(echo $pids | tr '\n' ' ')" >&2
    ps -o pid,user,etime,args -p "$(echo $pids | tr ' \n' ',,' | sed 's/,*$//')" >&2 2>/dev/null
    busy=1
  fi
done
[[ $busy -eq 1 ]] && exit 2

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
NP=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
mkdir -p "$d"
echo "$(date '+%F %T') start $NAME gpus=$GPUS port=$PORT cfg=$CFG overrides: $*"
nohup bash -c 'CUDA_VISIBLE_DEVICES="$1" "$2/torchrun" --nproc_per_node "$3" --master_port "$4" -m v3.train_cxip \
    --config "$5" exp_dir="$6" "${@:7}" > "$6/stdout.log" 2>&1 && touch "$6/DONE" || touch "$6/FAILED"' \
  _ "$GPUS" "$PY" "$NP" "$PORT" "$CFG" "$d" "$@" > /dev/null 2>&1 &
echo "PID $!"
