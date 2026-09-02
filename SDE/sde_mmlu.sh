#!/bin/bash
SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=${SDE_DIR}; SDE=$B; L=$SDE/sde_mmlu.log; : > $L; G=${G:-9}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sde
export TOKENIZERS_PARALLELISM=false
cd $SDE
for FIELD in high_school_mathematics professional_psychology; do
  for METHOD in single nl sde; do
    echo "=== $(date +%H:%M) mmlu_$FIELD $METHOD ===" >> $L
    CUDA_VISIBLE_DEVICES=$G python -m src.main --config_file configs/debate.json --model_name_or_path Qwen/Qwen2.5-7B-Instruct --dataset mmlu_$FIELD --method $METHOD --sample 100 >> $L 2>&1
    r=$(grep -aoE "\"em\": [0-9.]+" $(ls -t output/debate/mmlu_$FIELD/Qwen2.5-7B-Instruct/$METHOD/*/run_0/result.json 2>/dev/null|head -1) 2>/dev/null|tail -1)
    echo "RESULT mmlu_$FIELD $METHOD : $r" >> $L
  done
done
echo SDE_MMLU_DONE >> $L; grep "^RESULT" $L
