"""E4 cross-model (heterogeneous) LCU probe for LatentMAS.

Pair (same as ac_xmodel.py cross-model ablation, Δ≈0.01):
  donor   A = deepseek-ai/DeepSeek-R1-Distill-Llama-8B   (handoff produced at layer LA)
  receiver B = Qwen/Qwen3-8B                              (decodes / attends to handoff)
Both hidden_size=4096 so the raw last-token hidden handoff transfers without a translator.

Two probes (cross-model analogs of e2_decode.py / e3_attention.py):
  1. decode_sim : donor A generates STEPS latent thoughts (sequential latent_mas loop, last-layer
                  last-token hidden per step). The FIRST handoff vector per question is projected
                  through receiver B's unembedding (B.lm_head) -> [V] logits. Cross-question cosine
                  of those B-vocab logit vectors. High => B "reads" the same thing regardless of the
                  question => placeholder => channel inert.
  2. attn_share : receiver B runs its own prompt, then the donor's STEPS handoff vectors are injected
                  as extra KV positions (fed as inputs_embeds, exactly like e3 builds latent KV) and
                  B re-attends to its prompt with those handoff keys present. Fraction of B's attention
                  mass on the handoff positions vs the uniform baseline (STEPS / total_keys).
                  attn_share <= uniform => B ignores the channel => inert.
"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import torch, statistics, json, sys
from types import SimpleNamespace
import torch.nn.functional as F
from models import ModelWrapper
from prompts import build_agent_message_sequential_latent_mas
from data import load_gpqa_diamond, load_gsm8k

MODEL_A = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"   # donor
MODEL_B = "Qwen/Qwen3-8B"                              # receiver
TASK = "gsm8k"; STEPS = 8; NQ = 8

def mkargs(m):
    return SimpleNamespace(model_name=m, device="cuda", method="latent_mas", task=TASK,
        latent_space_realign=False, use_vllm=False, use_second_HF_model=False, device2="cuda",
        max_new_tokens=2048, temperature=0.6, top_p=0.95, seed=42, think=False, prompt="sequential")

argsA = mkargs(MODEL_A); argsB = mkargs(MODEL_B)
mwA = ModelWrapper(MODEL_A, torch.device("cuda"), use_vllm=False, args=argsA)
# receiver needs eager attn to read attentions
mwB = ModelWrapper(MODEL_B, torch.device("cuda"), use_vllm=False, args=argsB)
modelA, tokA = mwA.model, mwA.tokenizer
modelB, tokB = mwB.model, mwB.tokenizer
modelB.config._attn_implementation = "eager"
for m in modelB.modules():
    if hasattr(m, "config"): m.config._attn_implementation = "eager"
lmB = modelB.get_output_embeddings()   # receiver unembedding
assert modelA.config.hidden_size == modelB.config.hidden_size, "hidden dim mismatch"
print(f"[E4-xmodel] donor A={MODEL_A} -> receiver B={MODEL_B} hid={modelB.config.hidden_size} task={TASK} STEPS={STEPS} NQ={NQ}", flush=True)

data = list({"gpqa": load_gpqa_diamond, "gsm8k": load_gsm8k}[TASK]("test"))[:NQ]

def donor_handoff(question):
    """Donor A produces STEPS latent thoughts; return list of last-layer last-token hidden vecs [1,H]."""
    msgs = build_agent_message_sequential_latent_mas(role="planner", question=question, context="",
                                                     method="latent_mas", args=argsA)
    _, ids, mask, _ = mwA.prepare_chat_batch([msgs], add_generation_prompt=True)
    ids = ids.to(modelA.device); mask = mask.to(modelA.device)
    vecs = []
    with torch.no_grad():
        out = modelA(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)
        past = out.past_key_values; lh = out.hidden_states[-1][:, -1, :]
        for s in range(STEPS):
            vecs.append(lh.detach().float().clone())
            o = modelA(inputs_embeds=lh.unsqueeze(1), past_key_values=past, use_cache=True,
                       output_hidden_states=True, return_dict=True)
            past = o.past_key_values; lh = o.hidden_states[-1][:, -1, :]
    return vecs

# ---------- collect donor handoffs ----------
handoffs = []   # per question: list of STEPS vecs [1,H]
for qi, it in enumerate(data):
    handoffs.append(donor_handoff(it["question"]))
    print(f"  donor handoff {qi+1}/{NQ} done", flush=True)

# ---------- PROBE 1: decode_sim (project donor handoff through receiver B unembedding) ----------
proj_first = []   # B-vocab logit vec for step-0 handoff, per question
for qi in range(NQ):
    v = handoffs[qi][0].to(lmB.weight.dtype).to(lmB.weight.device)   # [1,H]
    with torch.no_grad():
        logits = lmB(v)[0].float()    # [V]  donor handoff read by receiver vocab
    proj_first.append(logits)
P = torch.stack(proj_first, 0); P = F.normalize(P, dim=1); S = P @ P.T
decode_sim = ((S.sum() - S.diag().sum()) / (NQ * NQ - NQ)).item()
print("\n=== PROBE1 decode_sim (cross-question cosine of donor-handoff projected via B.lm_head) ===")
for r in S.tolist(): print("  " + " ".join(f"{x:.2f}" for x in r))
print(f"decode_sim = {decode_sim:.4f}  (->1 = same B-vocab reading regardless of question = placeholder/inert)", flush=True)

# ---------- PROBE 2: attn_share (receiver B attends to donor handoff KV positions) ----------
fracs = []; uniforms = []
for qi, it in enumerate(data):
    msgs = build_agent_message_sequential_latent_mas(role="planner", question=it["question"], context="",
                                                     method="latent_mas", args=argsB)
    _, ids, mask, _ = mwB.prepare_chat_batch([msgs], add_generation_prompt=True)
    ids = ids.to(modelB.device); mask = mask.to(modelB.device)
    with torch.no_grad():
        out = modelB(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)
        past = out.past_key_values; prompt_len = ids.shape[1]
        # inject donor handoff vecs as STEPS extra KV positions (feed through B as inputs_embeds)
        for s in range(STEPS):
            hv = handoffs[qi][s].to(modelB.dtype).to(modelB.device)   # [1,H] donor vec
            o = modelB(inputs_embeds=hv.unsqueeze(1), past_key_values=past, use_cache=True, return_dict=True)
            past = o.past_key_values
        past_len = prompt_len + STEPS
        rmask = torch.ones((1, past_len + ids.shape[1]), dtype=torch.long, device=modelB.device)
        ro = modelB(input_ids=ids, attention_mask=rmask, past_key_values=past,
                    output_attentions=True, use_cache=False, return_dict=True)
        if ro.attentions is None:
            print("attentions None!"); sys.exit(1)
        lf = []
        for att in ro.attentions:
            a = att[0]   # [h,q,k]
            lat = a[:, :, prompt_len:past_len].sum(dim=-1); tot = a.sum(dim=-1).clamp(min=1e-9)
            lf.append((lat / tot).mean().item())
        f = sum(lf) / len(lf); fracs.append(f); uniforms.append(STEPS / past_len)
        print(f"[Q{qi}] receiver-B attn on donor-handoff({STEPS}/{past_len}keys)={f:.4f} uniform={STEPS/past_len:.4f}", flush=True)

attn_share = statistics.mean(fracs); uniform = statistics.mean(uniforms)
print(f"\n=== PROBE2 attn_share ===  attn_share={attn_share:.4f}  uniform={uniform:.4f}")
print("-> attn_share <= uniform = B ignores the cross-model handoff (inert)", flush=True)

print("\n" + json.dumps({"probe": "E4-crossmodel", "pair": f"{MODEL_A}+{MODEL_B}", "task": TASK,
    "STEPS": STEPS, "NQ": NQ, "decode_sim": decode_sim, "attn_share": attn_share, "uniform": uniform}), flush=True)
