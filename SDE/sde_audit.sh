#!/bin/bash
SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# SDE 审计: gsm8k 上 single/nl/sde 三方法对照 (Qwen2.5-7B-Instruct, debate)
# 等空卡 -> 跑三方法 -> 结果在 output/.../result.json
B=${SDE_DIR}; SDE=$B; L=$SDE/sde_audit.log; : > $L
NS=${NS:-150}
echo "=== $(date +%H:%M) SDE audit gsm8k sample=$NS 等空卡 ===" >> $L
G=""
for i in $(seq 1 160); do
  for g in $(seq 0 9); do
    np=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g 2>/dev/null|grep -c "[0-9]")
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null)
    [ "$np" -eq 0 ] && [ "${m:-99999}" -lt 5000 ] && { G=$g; break; }
  done
  [ -n "$G" ] && break; sleep 30
done
[ -z "$G" ] && { echo NO_FREE_CARD >> $L; exit 1; }
echo "=== $(date +%H:%M) 用卡 $G ===" >> $L
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sde
export TOKENIZERS_PARALLELISM=false
cd $SDE
for METHOD in single nl sde; do
  echo "=== $(date +%H:%M) method=$METHOD ===" >> $L
  CUDA_VISIBLE_DEVICES=$G python -m src.main --config_file configs/debate.json \
    --model_name_or_path Qwen/Qwen2.5-7B-Instruct --dataset gsm8k --method $METHOD --sample $NS >> $L 2>&1
  r=$(grep -aoE "\"em\": [0-9.]+" $(ls -t output/debate/gsm8k/Qwen2.5-7B-Instruct/$METHOD/*/run_0/result.json 2>/dev/null|head -1) 2>/dev/null|tail -1)
  echo "RESULT $METHOD : $r" >> $L
done
echo SDE_AUDIT_DONE >> $L
grep "^RESULT" $L
