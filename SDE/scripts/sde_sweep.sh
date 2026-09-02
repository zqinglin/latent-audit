#!/bin/bash
SDE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# SDE channel-utility sweep: 12 fields x {sde, sde-ablate} x 5 reps.
# resumable via atomic locks; 1 job/card; records acc(em) + wall-clock.
# CRITICAL: SDE_ABLATE is a truthy env check (src/models/agents/sde_agent.py:60),
#           so normal 'sde' runs must NOT set it at all; only ablate sets =1.
G=${1:?usage: sde_sweep.sh <gpu>}
B=${SDE_DIR}; S=$B
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sde
export TOKENIZERS_PARALLELISM=false
cd "$S" || exit 1
R=$B/sde_sweep_results.tsv; LOCK=$B/.sde_sweep_locks; OUT=$S/output_sweep
mkdir -p "$LOCK" "$OUT"; touch "$R"

# 12 fields (4 strata x 3): "dataset|sample"
declare -a FIELDS=(
 "gsm8k|150" "mmlu_elementary_mathematics|100" "mmlu_high_school_mathematics|100"
 "mmlu_formal_logic|100" "mmlu_abstract_algebra|100" "mmlu_logical_fallacies|100"
 "mmlu_college_physics|100" "mmlu_college_chemistry|100" "mmlu_machine_learning|100"
 "mmlu_professional_psychology|100" "mmlu_marketing|100" "mmlu_world_religions|100"
)

for fs in "${FIELDS[@]}"; do
  IFS='|' read ds sample <<< "$fs"
  for variant in sde sde_ablate; do
    for rep in 1 2 3 4 5; do
      tag="${ds}__${variant}__rep${rep}"
      [ -f "$LOCK/$tag.done" ] && continue
      mkdir "$LOCK/$tag.lock" 2>/dev/null || continue
      odir="$OUT/$tag"
      t0=$(date +%s)
      if [ "$variant" = "sde_ablate" ]; then ABL="SDE_ABLATE=1"; else ABL=""; fi
      env $ABL CUDA_VISIBLE_DEVICES=$G python -m src.main \
        --config_file configs/debate.json --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
        --dataset "$ds" --method sde --sample "$sample" --output_dir "$odir" \
        >"$B/.sde_sweep_tmp_${tag}.out" 2>>"$B/sde_sweep_err.log"
      t1=$(date +%s); wall=$((t1-t0))
      rj=$(ls -t "$odir"/debate/"$ds"/Qwen2.5-7B-Instruct/sde/*/run_0/result.json 2>/dev/null | head -1)
      acc=$(grep -aoE '"em": [0-9.]+' "$rj" 2>/dev/null | tail -1 | grep -oE '[0-9.]+$')
      if [ -n "$acc" ]; then
        echo -e "${tag}\t${acc}\twall${wall}s" >> "$R"; touch "$LOCK/$tag.done"
        echo "[sde_sweep card$G $(date +%H:%M)] $tag=$acc (${wall}s)" >> "$B/sde_sweep_run.log"
      else
        rmdir "$LOCK/$tag.lock" 2>/dev/null
        echo "[sde_sweep card$G $(date +%H:%M)] FAIL $tag" >> "$B/sde_sweep_run.log"
      fi
      rm -f "$B/.sde_sweep_tmp_${tag}.out"
    done
  done
done
echo "[sde_sweep card$G ALL DONE $(date +%H:%M)]" >> "$B/sde_sweep_run.log"
