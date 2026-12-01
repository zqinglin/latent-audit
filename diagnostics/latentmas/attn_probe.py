
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT)

import sys, torch, numpy as np
import data
from transformers import AutoModelForCausalLM, AutoTokenizer
mid="Qwen/Qwen3-14B"; tok=AutoTokenizer.from_pretrained(mid)
model=AutoModelForCausalLM.from_pretrained(mid,torch_dtype=torch.bfloat16,attn_implementation="eager").cuda().eval()
def gq(it):
    for k in ("question","prompt","problem","query"):
        if k in it and isinstance(it[k],str): return it[k]
    for v in it.values():
        if isinstance(v,str) and len(v)>20: return v
    return str(it)
QS=[gq(x) for x in list(data.load_gsm8k(split="test"))[:16]]
K=10
@torch.no_grad()
def prompt_ids(q):
    p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    if not p.rstrip().endswith("<think>"): p+="<think>"
    return tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
@torch.no_grad()
def latent_handoff(ids):
    out=model(ids,use_cache=True,output_hidden_states=True);past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
    P=ids.shape[1]
    for _ in range(K):
        out=model(inputs_embeds=last.unsqueeze(1),past_key_values=past,use_cache=True,output_hidden_states=True)
        past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
    return past,P  # handoff key positions = [P, P+K)
@torch.no_grad()
def text_handoff(ids):
    # worker generates K text tokens; build KV of prompt+those, handoff = the K text positions
    g=model.generate(ids,max_new_tokens=K,do_sample=False,pad_token_id=tok.eos_token_id)
    full=g[0:1]; out=model(full,use_cache=True); P=ids.shape[1]
    return out.past_key_values, P, full
@torch.no_grad()
def attn_on_slots(ids,past,slot_lo,slot_hi):
    # receiver forward: judger reuses prompt ids with the handoff past; measure attn to slots [lo,hi)
    plen=slot_hi if past is not None else 0
    Lp=past[0][0].shape[2] if not hasattr(past,"key_cache") else past.key_cache[0].shape[2]
    am=torch.ones((1,Lp+ids.shape[1]),dtype=torch.long,device="cuda")
    cp=torch.arange(Lp,Lp+ids.shape[1],device="cuda")
    out=model(input_ids=ids,attention_mask=am,past_key_values=past,cache_position=cp,output_attentions=True,use_cache=False)
    A=out.attentions  # tuple[layer] [1,heads,q,kv]
    res=[]
    for a in A:
        a=a[0]  # heads,q,kv
        share=a[:,:,slot_lo:slot_hi].sum(-1).mean(-1)  # per head: mean over q of attn mass on slots
        res.append(share.float().cpu().numpy())
    return np.array(res)  # [layers, heads]
LAT=[];TXT=[]
for q in QS:
    ids=prompt_ids(q)
    pL,P=latent_handoff(ids); LAT.append(attn_on_slots(ids,pL,P,P+K))
    pT,P2,full=text_handoff(ids); TXT.append(attn_on_slots(full,pT,P2,P2+K))
LAT=np.mean(LAT,0); TXT=np.mean(TXT,0)
np.savez("attn_probe.npz",LAT=LAT,TXT=TXT)
print(f"saved. latent mean attn-on-slots={LAT.mean()*100:.2f}%  text={TXT.mean()*100:.2f}%  shape={LAT.shape}")
print("DONE")
