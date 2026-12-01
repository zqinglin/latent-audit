#!/bin/bash
# One maj@K shard: K, question offset OFF, count N, on card G. bs=2 (OOM-safe for 14B aime mnt20000).
G=${1:?card}; K=${2:?K}; OFF=${3:?offset}; N=${4:?n}
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source ~/anaconda3/etc/profile.d/conda.sh && conda activate latentmas
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $B/systems/LatentMAS || exit 1
mkdir -p $B/.majk_shards
done="$B/.majk_shards/K${K}_off${OFF}.done"
out="$B/.majk_shards/K${K}_off${OFF}.out"
[ -f "$done" ] && exit 0
CUDA_VISIBLE_DEVICES=$G python "$B/experiments/self_consistency.py" --model_name Qwen/Qwen3-14B --task aime2024 --K $K \
  --max_samples $N --offset $OFF --max_new_tokens 20000 --generate_bs 2 > "$out" 2>>$B/majk_shard_err.log
grep -q "maj_acc" "$out" && touch "$done"
echo "[shard card$G K=$K off=$OFF n=$N $(date +%H:%M)] $(grep -aoE "\"correct\": [0-9]+|\"total\": [0-9]+" "$out" | tr '\n' ' ')" >> $B/majk_shard.log
