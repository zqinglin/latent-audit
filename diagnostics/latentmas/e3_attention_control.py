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
fracs=[]; maxheads=[]; maxctl=[]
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
        # CONTROL: same heads, attention on a matched recency block of STEPS *text* positions
        # (the STEPS prompt tokens immediately preceding the latent block). If max-head-LATENT
        # ≈ max-head-CONTROL, the high max is just recency/concentration (order-statistic artifact),
        # NOT latent-specific routing. If LATENT >> CONTROL, it's a real latent-routing head.
        ctl_lo=max(0, prompt_len-STEPS); ctl_hi=prompt_len
        lf=[]; head_lat=[]; head_ctl=[]
        for att in ro.attentions:
            a=att[0]  # [h,q,k]
            tot=a.sum(dim=-1).clamp(min=1e-9)
            lat=a[:,:,prompt_len:past_len].sum(dim=-1)/tot   # [h,q] latent block share
            ctl=a[:,:,ctl_lo:ctl_hi].sum(dim=-1)/tot         # [h,q] matched control block share
            lf.append(lat.mean().item())
            head_lat.append(lat.mean(dim=1))                 # [h] per-head, mean over queries
            head_ctl.append(ctl.mean(dim=1))
        f=sum(lf)/len(lf); fracs.append(f)
        L=torch.stack(head_lat); C=torch.stack(head_ctl)     # [layers, heads]
        ml=L.max().item(); mc=C.max().item()
        maxheads.append(ml); maxctl.append(mc)
        print(f"[Q{qi}] mean={f:.4f}  max-head-LATENT={ml:.4f}  max-head-CONTROL={mc:.4f}  (uniform={STEPS/past_len:.4f})", flush=True)
uni=STEPS/past_len
print(f"\n=== E3 per-head LATENT-vs-CONTROL (matched {STEPS}-token recency block) ===")
print(f"mean(latent share)      = {statistics.mean(fracs):.4f}   (uniform={uni:.4f})")
print(f"max-head LATENT  mean/peak = {statistics.mean(maxheads):.4f} / {max(maxheads):.4f}")
print(f"max-head CONTROL mean/peak = {statistics.mean(maxctl):.4f} / {max(maxctl):.4f}")
ratio=statistics.mean(maxheads)/max(statistics.mean(maxctl),1e-9)
print(f"ratio (latent/control max-head) = {ratio:.2f}x")
print("→ ratio≈1 = max-head 只是 recency/集中度(噪声头同样高)= 非 latent 特异；ratio>>1 = 真有 latent-routing head", flush=True)
