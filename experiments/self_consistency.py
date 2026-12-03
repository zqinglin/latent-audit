"""Exp-A: single-agent self-consistency maj@K + token counting.
FIX(2026-06-21): per-task scoring now MIRRORS methods/baseline.py EXACTLY
(AIME -> int compare; gsm8k/gpqa/medqa/arc -> string compare). Generation path
is identical to baseline (same prompt/prepare_chat_batch/generate_text_batch),
using the same scoring and generation helpers. Added medqa/arc loaders.
Old buggy version (string-compare for AIME, no medqa loader) saved as .bug_20260621.
"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[1]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import argparse, time, json
from collections import Counter
from types import SimpleNamespace
import torch
from models import ModelWrapper
from prompts import build_agent_messages_single_agent
from utils import extract_gsm8k_answer, normalize_answer, set_seed
from data import load_gsm8k, load_gpqa_diamond, load_aime2024, load_medqa, load_arc_challenge


def score(task, pred, gold):
    # mirrors methods/baseline.py run_batch scoring (non-code tasks)
    if task in ("aime2024", "aime2025"):
        try:
            return int(pred) == int(str(gold).strip())
        except Exception:
            return False
    return (pred == gold) if (pred and gold) else False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--generate_bs", type=int, default=16)
    ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)
    args = SimpleNamespace(model_name=a.model_name, device="cuda", method="baseline", task=a.task,
        latent_space_realign=False, use_vllm=False, use_second_HF_model=False, device2="cuda",
        max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_p=a.top_p, seed=a.seed)
    mw = ModelWrapper(a.model_name, torch.device("cuda"), use_vllm=False, args=args)
    tok = mw.tokenizer
    _loader = {"gsm8k": load_gsm8k, "gpqa": load_gpqa_diamond, "aime2024": load_aime2024,
               "medqa": load_medqa, "arc_challenge": load_arc_challenge}[a.task]
    _split = "train" if a.task == "aime2024" else "test"
    data = list(_loader(split=_split))[a.offset:a.offset+a.max_samples]
    correct = 0
    tot = 0
    tok_sum = 0
    t0 = time.time()
    for i in range(0, len(data), a.generate_bs):
        batch = data[i:i + a.generate_bs]
        msgs = [build_agent_messages_single_agent(question=it["question"], args=args) for it in batch]
        prompts, input_ids, attn, _ = mw.prepare_chat_batch(msgs, add_generation_prompt=True)
        per_q = [[] for _ in batch]
        for k in range(a.K):
            gens, _ = mw.generate_text_batch(input_ids, attn, max_new_tokens=a.max_new_tokens,
                                             temperature=a.temperature, top_p=a.top_p)
            for j, g in enumerate(gens):
                per_q[j].append(g)
                tok_sum += len(tok(g, add_special_tokens=False).input_ids)
        for j, it in enumerate(batch):
            preds = [normalize_answer(extract_gsm8k_answer(g)) for g in per_q[j]]
            preds = [x for x in preds if x]
            maj = Counter(preds).most_common(1)[0][0] if preds else None
            correct += int(score(a.task, maj, it["gold"]))
            tot += 1
        name = a.model_name.split("/")[-1]
        print(f"[{name} {a.task} maj@{a.K}] {tot}/{len(data)} acc={correct / tot:.4f} tok/q={tok_sum / max(tot, 1):.0f}", flush=True)
    print(json.dumps({"model": a.model_name, "task": a.task, "K": a.K, "maj_acc": correct / tot,
        "correct": correct, "total": tot, "mean_tokens_per_q": round(tok_sum / tot, 1),
        "total_time_sec": round(time.time() - t0, 1), "seed": a.seed}), flush=True)


if __name__ == "__main__":
    main()
