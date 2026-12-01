
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT)

import sys, torch, numpy as np, gc, random, json
import data
from transformers import AutoModelForCausalLM, AutoTokenizer
MODELS=[("Qwen3-4B","Qwen/Qwen3-4B"),("Qwen3-8B","Qwen/Qwen3-8B"),("Qwen3-14B","Qwen/Qwen3-14B"),
        ("DeepSeek-8B","deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),("Meta-Llama-3.1","NousResearch/Meta-Llama-3.1-8B-Instruct")]
def gq(it):
    for k in ("question","prompt","problem","query"):
        if k in it and isinstance(it[k],str): return it[k]
    for v in it.values():
        if isinstance(v,str) and len(v)>20: return v
    return str(it)
QS=[]; DOM=[]
for dn,fn in [("GSM8K","load_gsm8k"),("GPQA","load_gpqa_diamond"),("ARC","load_arc_challenge")]:
    for x in list(getattr(data,fn)(split="test"))[:30]: QS.append(gq(x)); DOM.append(dn)
rng=random.Random(0)
def shuf(q):
    w=q.split(); w2=w[:]; rng.shuffle(w2); return " ".join(w2)
QSHUF=[shuf(q) for q in QS]
K=10
def l2n(X):X=np.array(X);return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top1(A,B):A,B=l2n(A),l2n(B);S=A@B.T;return float((S.argmax(1)==np.arange(len(A))).mean())
RES={}
for tag,mid in MODELS:
    try:
        tok=AutoTokenizer.from_pretrained(mid);model=AutoModelForCausalLM.from_pretrained(mid,torch_dtype=torch.bfloat16).cuda().eval()
        @torch.no_grad()
        def lat(q):
            p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
            if not p.rstrip().endswith("<think>"): p+="<think>"
            ids=tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
            out=model(ids,output_hidden_states=True,use_cache=True);past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
            for _ in range(K):
                out=model(inputs_embeds=last.unsqueeze(1),past_key_values=past,output_hidden_states=True,use_cache=True)
                past=out.past_key_values;last=out.hidden_states[-1][:,-1,:]
            return last[0].float().cpu().numpy()
        @torch.no_grad()
        def txt(q):
            p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
            if not p.rstrip().endswith("<think>"): p+="<think>"
            ids=tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
            g=model.generate(ids,max_new_tokens=32,do_sample=False,pad_token_id=tok.eos_token_id)
            o2=model(g[0].unsqueeze(0),output_hidden_states=True)
            return o2.hidden_states[-1][0,ids.shape[1]:,:].float().mean(0).cpu().numpy()
        LO=np.array([lat(q) for q in QS]); LS=np.array([lat(q) for q in QSHUF]); TO=np.array([txt(q) for q in QS])
        np.savez("lexsem_"+tag+".npz",LO=LO,LS=LS,TO=TO,DOM=np.array(DOM))
        r_orig=top1(LO,TO); r_shuf=top1(LS,TO)
        RES[tag]={"r_orig":r_orig,"r_shuf":r_shuf,"chance":1/len(QS)}
        print(f"{tag}: R_orig(latent->text)={r_orig:.3f}  R_shuf(shuflatent->text)={r_shuf:.3f}  chance={1/len(QS):.3f}",flush=True)
        del model,tok;gc.collect();torch.cuda.empty_cache()
    except Exception as e:
        print(f"{tag}: FAILED {str(e)[:80]}",flush=True);gc.collect();torch.cuda.empty_cache()
json.dump(RES,open("lex_sem.json","w"),indent=2)
print("DONE")
