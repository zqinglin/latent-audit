#!/bin/bash
# Fill E-efficiency ACC gap: text_mas full-eval 3-seed (base+latent already have full-3seed).
# text_mas passes TEXT between agents -> NOT affected by latent bs bug -> normal bs OK. 3 models x 7 tasks x 3 seeds = 63.
# per-task prompt (sequential/hierarchical) as in author config. Arg: <gpu>.
G=${1:?usage: authorcfg_text.sh <gpu>}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate latentmas
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$B/systems/LatentMAS" || exit 1
R=$B/authorcfg_text_results.tsv; LOCK=$B/.actext_locks; mkdir -p "$LOCK"; touch "$R"; mkdir -p "$B/.actext_tmp"
declare -a MODELS=("4B|Qwen/Qwen3-4B" "14B|Qwen/Qwen3-14B" "DS|deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
# task|mnt|prompt
declare -a TASKS=("medqa|4096|sequential" "gsm8k|2048|sequential" "humanevalplus|4096|hierarchical" "aime2024|20000|sequential" "gpqa|8000|sequential" "mbppplus|4096|hierarchical" "arc_challenge|2048|sequential")
bs_for(){ local mt=$1 mnt=$2
  if [ "$mnt" -ge 8000 ]; then case $mt in 4B) echo 4;; 14B) echo 2;; DS) echo 2;; esac
  elif [ "$mnt" -ge 4096 ]; then case $mt in 4B) echo 6;; 14B) echo 3;; DS) echo 3;; esac
  else case $mt in 4B) echo 8;; 14B) echo 4;; DS) echo 4;; esac; fi; }
declare -a JOBS
for s in 1 2 3; do for mo in "${MODELS[@]}"; do for ts in "${TASKS[@]}"; do JOBS+=("$mo|$ts|$s"); done; done; done
for job in "${JOBS[@]}"; do
  IFS='|' read mt model task mnt prompt s <<< "$job"
  tag="${mt}_text_${task}_s${s}"
  [ -f "$LOCK/$tag.done" ] && continue
  mkdir "$LOCK/$tag.lock" 2>/dev/null || continue
  bs=1; of="$B/.actext_tmp/${tag}.out"
  CUDA_VISIBLE_DEVICES=$G python run.py --method text_mas --model_name "$model" --task "$task" \
     --max_samples -1 --max_new_tokens "$mnt" --generate_bs "$bs" --seed "$s" --prompt "$prompt" >"$of" 2>>"$B/authorcfg_text_err.log"
  acc=$(grep -aoE '"accuracy": [0-9.]+' "$of" | tail -1 | grep -oE '[0-9.]+$'); rm -f "$of"
  if [ -n "$acc" ]; then echo -e "${tag}\t${acc}\t${prompt}_mnt${mnt}" >> "$R"; touch "$LOCK/$tag.done"
    echo "[actext $mt card$G $(date +%H:%M)] $tag=$acc" >> "$B/authorcfg_text_run.log"
  else rmdir "$LOCK/$tag.lock" 2>/dev/null; echo "[actext $mt card$G $(date +%H:%M)] FAIL $tag" >> "$B/authorcfg_text_run.log"; fi
done
echo "[actext card$G DONE $(date +%H:%M)]" >> "$B/authorcfg_text_run.log"
