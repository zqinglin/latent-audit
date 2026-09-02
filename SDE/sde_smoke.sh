#!/bin/bash
SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 等空卡 -> 跑 SDE smoke (gsm8k, method=sde, 5题) -> 报结果
B=${SDE_DIR}
SDE=$B
L=$SDE/sde_smoke.log; : > $L
echo "=== $(date +%H:%M) 等空卡 ===" >> $L
G=""
for i in $(seq 1 120); do
  for g in $(seq 0 9); do
    np=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g 2>/dev/null|grep -c "[0-9]")
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null)
    if [ "$np" -eq 0 ] && [ "${m:-99999}" -lt 5000 ]; then G=$g; break; fi
  done
  [ -n "$G" ] && break
  sleep 30
done
[ -z "$G" ] && { echo "NO_FREE_CARD_2H" >> $L; exit 1; }
echo "=== $(date +%H:%M) 用卡 $G 跑 SDE smoke ===" >> $L
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sde
export TOKENIZERS_PARALLELISM=false
cd $SDE
CUDA_VISIBLE_DEVICES=$G python -m src.main --config_file configs/debate.json \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct --dataset gsm8k --method sde --sample 5 >> $L 2>&1
echo "=== smoke rc=$? ===" >> $L
echo SDE_SMOKE_DONE >> $L
tail -15 $L
