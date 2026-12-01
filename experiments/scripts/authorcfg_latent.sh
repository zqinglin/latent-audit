#!/bin/bash
# Latent_mas re-run at AUTHOR's recommended per-task configs (GitHub issue #9, Gen-Verse/LatentMAS).
# steps/mnt/prompt per task; latent only; 3 models x 3 seeds x 7 tasks = 63 cells. Atomic lock. Arg: <gpu>.
# stdout->file (DS BrokenPipe guard). NOTE: gpqa steps=10 (author cmd omitted --latent_step; we use 10 + flag ambiguity).
G=${1:?usage: authorcfg_latent.sh <gpu>}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate latentmas
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$B/systems/LatentMAS" || exit 1
R=$B/authorcfg_results.tsv; LOCK=$B/.authorcfg_locks; mkdir -p "$LOCK"; touch "$R"; mkdir -p "$B/.authorcfg_tmp"
declare -a MODELS=("4B|Qwen/Qwen3-4B" "14B|Qwen/Qwen3-14B" "DS|deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
# task|steps|mnt|prompt
declare -a TASKS=(
  "medqa|10|4096|sequential" "gsm8k|20|2048|sequential" "humanevalplus|10|4096|hierarchical"
  "aime2024|10|20000|sequential" "gpqa|10|8000|sequential" "mbppplus|10|4096|hierarchical" "arc_challenge|10|2048|sequential")
bs_for(){ # model_tag mnt -> bs (long mnt = smaller bs)
  local mt=$1 mnt=$2
  if [ "$mnt" -ge 8000 ]; then case $mt in 4B) echo 8;; 14B) echo 4;; DS) echo 4;; esac
  elif [ "$mnt" -ge 4096 ]; then case $mt in 4B) echo 10;; 14B) echo 6;; DS) echo 6;; esac
  else case $mt in 4B) echo 12;; 14B) echo 8;; DS) echo 8;; esac; fi; }
declare -a JOBS
for mo in "${MODELS[@]}"; do for ts in "${TASKS[@]}"; do for s in 1 2 3; do JOBS+=("$mo|$ts|$s"); done; done; done
for job in "${JOBS[@]}"; do
  IFS='|' read mt model task steps mnt prompt s <<< "$job"
  tag="${mt}_latent_${task}_s${s}"
  [ -f "$LOCK/$tag.done" ] && continue
  mkdir "$LOCK/$tag.lock" 2>/dev/null || continue
  bs=$(bs_for "$mt" "$mnt")
  of="$B/.authorcfg_tmp/${tag}.out"
  CUDA_VISIBLE_DEVICES=$G python run.py --method latent_mas --model_name "$model" --task "$task" \
     --max_samples -1 --max_new_tokens "$mnt" --generate_bs "$bs" --seed "$s" \
     --prompt "$prompt" --think --latent_steps "$steps" >"$of" 2>>"$B/authorcfg_err.log"
  acc=$(grep -aoE '"accuracy": [0-9.]+' "$of" | tail -1 | grep -oE '[0-9.]+$'); rm -f "$of"
  if [ -n "$acc" ]; then echo -e "${tag}\t${acc}\tsteps${steps}_${prompt}_mnt${mnt}" >> "$R"; touch "$LOCK/$tag.done"
    echo "[authorcfg card$G $(date +%H:%M)] $tag=$acc (s${steps} $prompt mnt${mnt})" >> "$B/authorcfg_run.log"
  else rmdir "$LOCK/$tag.lock" 2>/dev/null; echo "[authorcfg card$G $(date +%H:%M)] FAIL $tag" >> "$B/authorcfg_run.log"; fi
done
echo "[authorcfg card$G DONE $(date +%H:%M)]" >> "$B/authorcfg_run.log"
