
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT)

import sys, torch, numpy as np, gc
import data
from transformers import AutoModelForCausalLM, AutoTokenizer
MODELS=[("Qwen3-14B","Qwen/Qwen3-14B"),("DeepSeek-8B","deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        ("Meta-Llama-3.1","NousResearch/Meta-Llama-3.1-8B-Instruct")]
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
def l2n(X):X=np.array(X);return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top1(A,B):A,B=l2n(A),l2n(B);S=A@B.T;return float((S.argmax(1)==np.arange(len(A))).mean())
def get_kv(past,layer):
    # support DynamicCache and legacy tuple
    if hasattr(past,"key_cache"): return past.key_cache[layer], past.value_cache[layer]
    return past[layer][0], past[layer][1]
def nlayers(past):
    if hasattr(past,"key_cache"): return len(past.key_cache)
    return len(past)
for tag,mid in MODELS:
    try:
        tok=AutoTokenizer.from_pretrained(mid);model=AutoModelForCausalLM.from_pretrained(mid,torch_dtype=torch.bfloat16).cuda().eval()
        @torch.no_grad()
        def run(q):
            p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
            if not p.rstrip().endswith("<think>"): p+="<think>"
            ids=tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
            out=model(ids,output_hidden_states=True,use_cache=True);past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
            for _ in range(K):
                out=model(inputs_embeds=last.unsqueeze(1),past_key_values=past,output_hidden_states=True,use_cache=True)
                past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
            # transmitted KV = last K positions across all layers, pooled over K positions
            vecs=[]
            for L in range(nlayers(past)):
                kk,vv=get_kv(past,L)  # [1, heads, seq, dim]
                kk=kk[0,:,-K:,:].float().mean(1).flatten()  # mean over K positions -> heads*dim
                vv=vv[0,:,-K:,:].float().mean(1).flatten()
                vecs.append(kk);vecs.append(vv)
            kvvec=torch.cat(vecs).cpu().numpy()
            g=model.generate(ids,max_new_tokens=32,do_sample=False,pad_token_id=tok.eos_token_id)
            o2=model(g[0].unsqueeze(0),output_hidden_states=True)
            vt=o2.hidden_states[-1][0,ids.shape[1]:,:].float().mean(0).cpu().numpy()
            return kvvec,vt
        KV=[];TXT=[];DOM=[]
        for dn,q in QS: kv,vt=run(q);KV.append(kv);TXT.append(vt);DOM.append(dn)
        KV=np.array(KV);TXT=np.array(TXT);DOM=np.array(DOM)
        idx=np.random.RandomState(0).permutation(len(TXT))
        wd=[]
        for dn in ["GSM8K","GPQA","ARC"]:
            m=DOM==dn; wd.append(dn+"="+format(top1(KV[m],TXT[m]),".2f"))
        wds=" ".join(wd)
        print(f"{tag} KV-cache probe: KV->text retr={top1(KV,TXT):.3f} (chance {1/len(KV):.3f}) | within[{wds}] | shuffle={top1(KV,TXT[idx]):.3f} | dim={KV.shape[1]}",flush=True)
        del model,tok;gc.collect();torch.cuda.empty_cache()
    except Exception as e:
        import traceback; print(f"{tag}: FAILED {type(e).__name__} {str(e)[:100]}",flush=True); gc.collect();torch.cuda.empty_cache()
print("DONE")
