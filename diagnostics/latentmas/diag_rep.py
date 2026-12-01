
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
mid="Qwen/Qwen3-4B"; tok=AutoTokenizer.from_pretrained(mid)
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
    if not p.rstrip().endswith("<think>"): p+="<think>"
    ids=tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda(); L=ids.shape[1]
    out=model(ids,output_hidden_states=True,use_cache=True);past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
    v0=last[0].float().cpu().numpy()
    for _ in range(K):
        out=model(inputs_embeds=last.unsqueeze(1),past_key_values=past,output_hidden_states=True,use_cache=True)
        past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
    v10=last[0].float().cpu().numpy()
    g=model.generate(ids,max_new_tokens=40,do_sample=False,pad_token_id=tok.eos_token_id)
    o2=model(g[0].unsqueeze(0),output_hidden_states=True)
    vt=o2.hidden_states[-1][0,ids.shape[1]:,:].float().mean(0).cpu().numpy()
    return v0,v10,vt,L
V0=[];V10=[];VT=[];LEN=[];DOM=[]
for dn,q in QS:
    try: v0,v10,vt,L=run(q);V0.append(v0);V10.append(v10);VT.append(vt);LEN.append(L);DOM.append(dn)
    except Exception as e:print("skip",e)
V0=np.array(V0);V10=np.array(V10);VT=np.array(VT);LEN=np.array(LEN).reshape(-1,1);DOM=np.array(DOM)
def l2n(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
chance=1/len(set(DOM))
# TEST1: domain from LENGTH only
acc_len=cross_val_score(LogisticRegression(max_iter=2000),LEN,DOM,cv=5).mean()
print(f"[T1] domain from PROMPT-LENGTH only = {acc_len:.3f} (chance {chance:.3f})  <- if ~probe, probe is a length artifact")
# TEST2: cross-modal question retrieval latent->text (top1 = same question?)
def retrieval(A,B):
    An,Bn=l2n(A),l2n(B); S=An@Bn.T; n=len(A)
    top1=(S.argmax(1)==np.arange(n)).mean()
    ranks=np.array([ (S[i]>S[i,i]).sum() for i in range(n)])  # how many rank above self
    return top1, ranks.mean()
for name,V in [("latent-step0",V0),("latent-step10",V10),("text",VT)]:
    t1,mr=retrieval(V,VT)
    print(f"[T2] {name}->text same-question retrieval: top1={t1:.3f} (chance {1/len(VT):.3f}), mean#above-self={mr:.1f}/{len(VT)-1}")
# TEST3: within-GSM8K, can latent distinguish individual questions? (retrieval within domain)
mask=DOM=="GSM8K"
if mask.sum()>5:
    for name,V in [("latent-step0",V0),("latent-step10",V10),("text",VT)]:
        t1,mr=retrieval(V[mask],VT[mask])
        print(f"[T3 within-GSM8K] {name}->text: top1={t1:.3f} (chance {1/mask.sum():.3f})")
