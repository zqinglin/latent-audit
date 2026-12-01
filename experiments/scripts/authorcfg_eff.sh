#!/bin/bash
# E: efficiency at AUTHOR configs. base/text/latent x 7 tasks x 3 models. FLOPs via short-mnt(1024) FlopCounter
# calibration (avoid eager OOM at long mnt), scaled by actual tokens; wall+tok measured at author mnt (bs1, small N). Arg:<gpu>
G=${1:?usage: <gpu>}
source ~/anaconda3/etc/profile.d/conda.sh && conda activate latentmas
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
B="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$B/systems/LatentMAS" || exit 1
R=$B/authorcfg_eff_results.tsv; LOCK=$B/.aceff_locks; mkdir -p "$LOCK"; touch "$R"
declare -a MODELS=("4B|Qwen/Qwen3-4B" "14B|Qwen/Qwen3-14B" "DS|deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
# task|steps|mnt|prompt  (steps used only for latent_mas)
declare -a TASKS=("medqa|10|4096|sequential" "gsm8k|20|2048|sequential" "humanevalplus|10|4096|hierarchical" "aime2024|10|20000|sequential" "gpqa|10|8000|sequential" "mbppplus|10|4096|hierarchical" "arc_challenge|10|2048|sequential")
get(){ grep -aoE "\"$2\": [0-9.]+" <<<"$1" | tail -1 | grep -oE "[0-9.]+"; }
for MO in "${MODELS[@]}"; do IFS='|' read mt model <<< "$MO"
 for TK in "${TASKS[@]}"; do IFS='|' read task steps mnt prompt <<< "$TK"
  for m in baseline text_mas latent_mas; do
   tag="${mt}_${m}_${task}"
   grep -q "^${tag}	" "$R" && continue
   mkdir "$LOCK/$tag" 2>/dev/null || continue
   ex="--prompt $prompt"; [ "$m" = latent_mas ] && ex="--prompt $prompt --think --latent_steps $steps"
   [ "$m" = baseline ] && ex=""
   # FLOP calibration at mnt=1024 (feasible eager)
   fo=$(MEASURE_FLOPS=1 CUDA_VISIBLE_DEVICES=$G timeout 3600 python run.py --method "$m" --model_name "$model" --task "$task" --max_samples 2 --max_new_tokens 1024 --generate_bs 1 $ex 2>/dev/null)
   fl=$(get "$fo" flops_per_sample); ft=$(get "$fo" tokens_per_sample)
   # wall+tokens at author mnt
   co=$(CUDA_VISIBLE_DEVICES=$G timeout 14400 python run.py --method "$m" --model_name "$model" --task "$task" --max_samples 15 --max_new_tokens "$mnt" --generate_bs 1 $ex 2>/dev/null)
   wall=$(get "$co" time_per_sample_sec); ctok=$(get "$co" tokens_per_sample); acc=$(get "$co" accuracy)
   flops=NA; [ -n "$fl" ] && [ -n "$ft" ] && [ -n "$ctok" ] && flops=$(awk -v f=$fl -v t=$ft -v a=$ctok 'BEGIN{if(t>0)printf "%.0f",f/t*a; else print "NA"}')
   echo -e "${tag}\tflops=${flops}\ttok=${ctok:-NA}\twall=${wall:-NA}\tacc=${acc:-NA}\tcfg=s${steps}_${prompt}_mnt${mnt}" >> "$R"
   echo "[aceff $mt card$G $(date +%H:%M)] $tag flops=$flops wall=${wall:-NA}" >> "$B/authorcfg_eff_run.log"
  done; done; done
echo "[aceff $mt card$G DONE]" >> "$B/authorcfg_eff_run.log"
