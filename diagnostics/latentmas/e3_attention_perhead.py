"""E3: receiver对latent handoff KV的attention占比(预测≈0=通道被无视)。eager注意力以拿attentions。"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import torch, statistics
from types import SimpleNamespace
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompts import build_agent_message_sequential_latent_mas
from data import load_gpqa_diamond
MODEL="Qwen/Qwen3-14B"; STEPS=8; NQ=8
args=SimpleNamespace(model_name=MODEL, method="latent_mas", task="gpqa", think=False, prompt="sequential", max_new_tokens=2048, temperature=0.6, top_p=0.95)
tok=AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True, device_map={"":0}).eval()
print(f"[E3] {MODEL} eager attn loaded", flush=True)
data=list(load_gpqa_diamond("test"))[:NQ]
fracs=[]; maxheads=[]
for qi,it in enumerate(data):
    msgs=build_agent_message_sequential_latent_mas(role="planner", question=it["question"], context="", method="latent_mas", args=args)
    text=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc=tok(text, return_tensors="pt").to(model.device); ids=enc.input_ids; mask=enc.attention_mask
    with torch.no_grad():
        out=model(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)
        past=out.past_key_values; lh=out.hidden_states[-1][:,-1,:]; prompt_len=ids.shape[1]
        for s in range(STEPS):
            o=model(inputs_embeds=lh.unsqueeze(1), past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
            past=o.past_key_values; lh=o.hidden_states[-1][:,-1,:]
        past_len=prompt_len+STEPS
        rmask=torch.ones((1, past_len+ids.shape[1]), dtype=torch.long, device=model.device)
        ro=model(input_ids=ids, attention_mask=rmask, past_key_values=past, output_attentions=True, use_cache=False, return_dict=True)
        if ro.attentions is None: print("attentions None!"); break
        lf=[]; head_shares=[]
        for att in ro.attentions:
            a=att[0]  # [h,q,k]
            lat=a[:,:,prompt_len:past_len].sum(dim=-1); tot=a.sum(dim=-1).clamp(min=1e-9)
            share=(lat/tot)                       # [h,q] per head, per query
            lf.append(share.mean().item())        # mean over heads & queries (existing metric)
            head_shares.append(share.mean(dim=1)) # [h] mean over queries, per head
        f=sum(lf)/len(lf); fracs.append(f)
        allh=torch.stack(head_shares)             # [L, H]
        qmax=allh.max().item(); maxheads.append(qmax)
        print(f"[Q{qi}] mean={f:.4f}  max-head={qmax:.4f}  (uniform={STEPS/past_len:.4f})", flush=True)
uni=STEPS/past_len
print(f"\n=== E3 per-head ===  mean={statistics.mean(fracs):.4f}  mean-of-max-head={statistics.mean(maxheads):.4f}  overall-max-head={max(maxheads):.4f}  (uniform={uni:.4f})")
print("→ 连 max-head 都 ≈ 或 < uniform = 没有任何 head 专门关注 latent(惰性更强)", flush=True)
