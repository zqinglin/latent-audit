#!/bin/bash
SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=${SDE_DIR}; SDE=$B; L=$SDE/sde_mmlu_ablate.log; : > $L; G=${G:-8}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sde
export TOKENIZERS_PARALLELISM=false SDE_ABLATE=1
cd $SDE
for FIELD in high_school_mathematics professional_psychology; do
  CUDA_VISIBLE_DEVICES=$G python -m src.main --config_file configs/debate.json --model_name_or_path Qwen/Qwen2.5-7B-Instruct --dataset mmlu_$FIELD --method sde --sample 100 --output_dir output_mmlu_ablate >> $L 2>&1
  r=$(grep -aoE "\"em\": [0-9.]+" $(ls -t output_mmlu_ablate/debate/mmlu_$FIELD/Qwen2.5-7B-Instruct/sde/*/run_0/result.json 2>/dev/null|head -1) 2>/dev/null|tail -1)
  echo "RESULT mmlu_$FIELD sde_ablate : $r" >> $L
done
echo SDE_MMLU_ABLATE_DONE >> $L; grep "^RESULT" $L
