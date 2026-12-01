#!/bin/bash
# Single-agent BASELINE at author per-task mnt, full eval, 3 seeds. Matches A latent table for latent-vs-baseline.
# 3 models x 7 tasks x 3 seeds = 63. Atomic lock. stdout->file. Arg: <gpu>.
G=${1:?usage: authorcfg_baseline.sh <gpu>}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate latentmas
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$B/systems/LatentMAS" || exit 1
R=$B/authorcfg_baseline_results.tsv; LOCK=$B/.acbase_locks; mkdir -p "$LOCK"; touch "$R"; mkdir -p "$B/.acbase_tmp"
declare -a MODELS=("4B|Qwen/Qwen3-4B" "14B|Qwen/Qwen3-14B" "DS|deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
# task|mnt  (baseline: no steps/prompt)
declare -a TASKS=("medqa|4096" "gsm8k|2048" "humanevalplus|4096" "aime2024|20000" "gpqa|8000" "mbppplus|4096" "arc_challenge|2048")
bs_for(){ local mt=$1 mnt=$2
  if [ "$mnt" -ge 8000 ]; then case $mt in 4B) echo 8;; 14B) echo 4;; DS) echo 4;; esac
  elif [ "$mnt" -ge 4096 ]; then case $mt in 4B) echo 12;; 14B) echo 6;; DS) echo 6;; esac
  else case $mt in 4B) echo 16;; 14B) echo 8;; DS) echo 8;; esac; fi; }
declare -a JOBS
for mo in "${MODELS[@]}"; do for ts in "${TASKS[@]}"; do for s in 1 2 3; do JOBS+=("$mo|$ts|$s"); done; done; done
for job in "${JOBS[@]}"; do
  IFS='|' read mt model task mnt s <<< "$job"
  tag="${mt}_baseline_${task}_s${s}"
  [ -f "$LOCK/$tag.done" ] && continue
  mkdir "$LOCK/$tag.lock" 2>/dev/null || continue
  bs=$(bs_for "$mt" "$mnt")
  of="$B/.acbase_tmp/${tag}.out"
  CUDA_VISIBLE_DEVICES=$G python run.py --method baseline --model_name "$model" --task "$task" \
     --max_samples -1 --max_new_tokens "$mnt" --generate_bs "$bs" --seed "$s" >"$of" 2>>"$B/authorcfg_baseline_err.log"
  acc=$(grep -aoE '"accuracy": [0-9.]+' "$of" | tail -1 | grep -oE '[0-9.]+$'); rm -f "$of"
  if [ -n "$acc" ]; then echo -e "${tag}\t${acc}\tmnt${mnt}" >> "$R"; touch "$LOCK/$tag.done"
    echo "[acbase card$G $(date +%H:%M)] $tag=$acc" >> "$B/authorcfg_baseline_run.log"
  else rmdir "$LOCK/$tag.lock" 2>/dev/null; echo "[acbase card$G $(date +%H:%M)] FAIL $tag" >> "$B/authorcfg_baseline_run.log"; fi
done
echo "[acbase card$G DONE $(date +%H:%M)]" >> "$B/authorcfg_baseline_run.log"
