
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
from collections import Counter
mid="deepseek-ai/DeepSeek-R1-Distill-Llama-8B"; tok=AutoTokenizer.from_pretrained(mid)
model=AutoModelForCausalLM.from_pretrained(mid,torch_dtype=torch.bfloat16).cuda().eval()
def gq(it):
    for k in ("question","prompt","problem","query"):
        if k in it and isinstance(it[k],str): return it[k]
    for v in it.values():
        if isinstance(v,str) and len(v)>20: return v
    return str(it)
QS=[]
for dn,fn in [("GSM8K","load_gsm8k"),("GPQA","load_gpqa_diamond"),("ARC","load_arc_challenge")]:
    for x in list(getattr(data,fn)(split="test"))[:30]: QS.append((dn,gq(x)))
K=10
@torch.no_grad()
def run(q):
    p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    print("PROMPT_END:",repr(p[-40:]),flush=True) if len(STEP[0])==0 else None
    if not p.rstrip().endswith("<think>"): p+="<think>"
    ids=tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
    out=model(ids,output_hidden_states=True,use_cache=True);past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
    S=[last[0].float().cpu().numpy()];D=[tok.decode([model.lm_head(last[0]).argmax().item()])]
    for _ in range(K):
        out=model(inputs_embeds=last.unsqueeze(1),past_key_values=past,output_hidden_states=True,use_cache=True)
        past=out.past_key_values;last=out.hidden_states[-1][:,-1,:];S.append(last[0].float().cpu().numpy());D.append(tok.decode([model.lm_head(last[0]).argmax().item()]))
    g=model.generate(ids,max_new_tokens=32,do_sample=False,pad_token_id=tok.eos_token_id)
    o2=model(g[0].unsqueeze(0),output_hidden_states=True)
    vt=o2.hidden_states[-1][0,ids.shape[1]:,:].float().mean(0).cpu().numpy()
    return S,vt,D
STEP=[[] for _ in range(K+1)];TXT=[];DEC=[[] for _ in range(K+1)]
for dn,q in QS:
    S,vt,D=run(q)
    for k in range(K+1): STEP[k].append(S[k]);DEC[k].append(D[k])
    TXT.append(vt)
TXT=np.array(TXT)
def l2n(X):X=np.array(X);return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top1(A,B):A,B=l2n(A),l2n(B);Sm=A@B.T;return float((Sm.argmax(1)==np.arange(len(A))).mean())
print("DS retrieval per step (latent_k -> text):")
for k in range(K+1):
    A=np.array(STEP[k]); nrm=np.linalg.norm(A,axis=1)
    print(f"  step{k:2d}: retr={top1(A,TXT):.3f}  norm={nrm.mean():.1f}+-{nrm.std():.2f}  decode_top={Counter(DEC[k]).most_common(2)}")
