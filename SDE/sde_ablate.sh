#!/bin/bash
SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=${SDE_DIR}; SDE=$B; L=$SDE/sde_ablate.log; : > $L
G=""
for i in $(seq 1 160); do for g in $(seq 0 9); do np=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g 2>/dev/null|grep -c "[0-9]"); m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null); [ "$np" -eq 0 ] && [ "${m:-99999}" -lt 5000 ] && { G=$g; break; }; done; [ -n "$G" ] && break; sleep 30; done
[ -z "$G" ] && { echo NO_FREE >> $L; exit 1; }
echo "用卡 $G 跑 SDE_ABLATE" >> $L
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sde
export TOKENIZERS_PARALLELISM=false SDE_ABLATE=1
cd $SDE
CUDA_VISIBLE_DEVICES=$G python -m src.main --config_file configs/debate.json --model_name_or_path Qwen/Qwen2.5-7B-Instruct --dataset gsm8k --method sde --sample 150 --output_dir output_ablate >> $L 2>&1
r=$(grep -aoE "\"em\": [0-9.]+" $(ls -t output_ablate/debate/gsm8k/Qwen2.5-7B-Instruct/sde/*/run_0/result.json 2>/dev/null|head -1) 2>/dev/null|tail -1)
echo "RESULT sde_ablate : $r" >> $L; echo SDE_ABLATE_DONE >> $L; cat $L|grep RESULT
