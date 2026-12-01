#!/bin/bash
# C: E1 causal ablation at AUTHOR steps. gpqa(s10,mnt8000) + gsm8k(s20,mnt2048), on/off, 3 models x 3 seeds = 36.
# stdout->file. Atomic lock. Arg: <gpu>.
G=${1:?usage: <gpu>}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate latentmas
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$B/systems/LatentMAS" || exit 1
R=$B/authorcfg_ablate_results.tsv; LOCK=$B/.acab_locks; mkdir -p "$LOCK"; touch "$R"; mkdir -p "$B/.acab_tmp"
declare -a MODELS=("4B|Qwen/Qwen3-4B" "14B|Qwen/Qwen3-14B" "DS|deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
# task|steps|mnt
declare -a TS=("gpqa|10|8000" "gsm8k|20|2048")
declare -a JOBS
for mo in "${MODELS[@]}"; do for t in "${TS[@]}"; do for cond in on off; do for s in 1 2 3; do JOBS+=("$mo|$t|$cond|$s"); done; done; done; done
for job in "${JOBS[@]}"; do
  IFS='|' read mt model task steps mnt cond s <<< "$job"
  tag="${mt}_${cond}_${task}_s${s}"
  [ -f "$LOCK/$tag.done" ] && continue
  mkdir "$LOCK/$tag.lock" 2>/dev/null || continue
  bs=4; [ "$mnt" -lt 4096 ] && bs=8; [ "$mt" = 14B ] && bs=$((bs/2)); [ "$mt" = DS ] && bs=$((bs/2)); [ "$bs" -lt 1 ] && bs=1
  ab=""; [ "$cond" = off ] && ab="--ablate_channel"
  of="$B/.acab_tmp/${tag}.out"
  CUDA_VISIBLE_DEVICES=$G python run.py --method latent_mas --model_name "$model" --task "$task" \
     --max_samples -1 --max_new_tokens "$mnt" --generate_bs "$bs" --seed "$s" \
     --prompt sequential --think --latent_steps "$steps" $ab >"$of" 2>>"$B/authorcfg_ablate_err.log"
  acc=$(grep -aoE '"accuracy": [0-9.]+' "$of" | tail -1 | grep -oE '[0-9.]+$'); rm -f "$of"
  if [ -n "$acc" ]; then echo -e "${tag}\t${acc}\ts${steps}" >> "$R"; touch "$LOCK/$tag.done"
    echo "[acab card$G $(date +%H:%M)] $tag=$acc" >> "$B/authorcfg_ablate_run.log"
  else rmdir "$LOCK/$tag.lock" 2>/dev/null; echo "[acab card$G $(date +%H:%M)] FAIL $tag" >> "$B/authorcfg_ablate_run.log"; fi
done
echo "[acab card$G DONE $(date +%H:%M)]" >> "$B/authorcfg_ablate_run.log"
