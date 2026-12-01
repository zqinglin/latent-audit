
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

# 跨模型 training-free 激活注入: A(donor)的layer激活 raw注入 B(receiver), 验证无训练翻译器时跨模型latent是否惰性/有害。
import argparse, torch, json
from types import SimpleNamespace
from models import ModelWrapper
from prompts import build_agent_messages_single_agent
from utils import extract_gsm8k_answer, normalize_answer
from data import load_gsm8k, load_gpqa_diamond
ap=argparse.ArgumentParser()
ap.add_argument("--model_A", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
ap.add_argument("--model_B", default="Qwen/Qwen3-8B")
ap.add_argument("--task", default="gsm8k"); ap.add_argument("--layer_frac", type=float, default=0.65)
ap.add_argument("--max_samples", type=int, default=150); ap.add_argument("--ablate", action="store_true")
ap.add_argument("--combine", default="replace"); ap.add_argument("--a_max_new", type=int, default=1024); ap.add_argument("--b_max_new", type=int, default=2048)
a=ap.parse_args()
def mkargs(m,mnt): return SimpleNamespace(model_name=m,device="cuda",method="baseline",task=a.task,latent_space_realign=False,use_vllm=False,use_second_HF_model=False,device2="cuda",max_new_tokens=mnt,temperature=0.6,top_p=0.95,seed=42)
argsA=mkargs(a.model_A,a.a_max_new); argsB=mkargs(a.model_B,a.b_max_new)
mwA=ModelWrapper(a.model_A, torch.device("cuda"), use_vllm=False, args=argsA)
mwB=ModelWrapper(a.model_B, torch.device("cuda"), use_vllm=False, args=argsB)
NLA=mwA.model.config.num_hidden_layers; LA=max(1,min(NLA-1,int(a.layer_frac*NLA)))
NLB=mwB.model.config.num_hidden_layers; LB=max(1,min(NLB-1,int(a.layer_frac*NLB)))
assert mwA.model.config.hidden_size==mwB.model.config.hidden_size, "hidden dim mismatch"
print(f"[AC-xmodel] A={a.model_A}(L{LA}) -> B={a.model_B}(L{LB}) hid={mwB.model.config.hidden_size} ablate={a.ablate} combine={a.combine}",flush=True)
data={"gpqa":load_gpqa_diamond,"gsm8k":load_gsm8k}[a.task]; data=list(data(split="test"))[:a.max_samples]
inj={"h":None,"on":False}
def hook(module,inp,out):
    if not inj["on"] or inj["h"] is None: return out
    h=out[0] if isinstance(out,tuple) else out
    if h.shape[1]>1:
        ha=inj["h"].to(h.dtype).to(h.device)
        if a.combine=="replace": h[:,-1,:]=ha
        elif a.combine=="mean": h[:,-1,:]=0.5*(h[:,-1,:]+ha)
        else: h[:,-1,:]=h[:,-1,:]+ha
    return (h,)+out[1:] if isinstance(out,tuple) else h
mwB.model.model.layers[LB].register_forward_hook(hook)
correct=tot=0
for it in data:
    msgsA=build_agent_messages_single_agent(question=it["question"], args=argsA)
    _,idsA,maskA,_=mwA.prepare_chat_batch([msgsA], add_generation_prompt=True)
    msgsB=build_agent_messages_single_agent(question=it["question"], args=argsB)
    _,idsB,maskB,_=mwB.prepare_chat_batch([msgsB], add_generation_prompt=True)
    h_A=None
    if not a.ablate:
        with torch.no_grad(): genA,_=mwA.generate_text_batch(idsA,maskA,max_new_tokens=a.a_max_new,temperature=0.6,top_p=0.95)
        fullA=mwA.tokenizer(mwA.tokenizer.batch_decode(idsA,skip_special_tokens=True)[0]+genA[0], return_tensors="pt").to(mwA.model.device)
        with torch.no_grad(): oA=mwA.model(**fullA, output_hidden_states=True, use_cache=False)
        h_A=oA.hidden_states[LA][:,-1,:].detach().clone()
    inj["h"]=h_A; inj["on"]=(not a.ablate)
    with torch.no_grad(): genB,_=mwB.generate_text_batch(idsB,maskB,max_new_tokens=a.b_max_new,temperature=0.6,top_p=0.95)
    inj["on"]=False
    pred=normalize_answer(extract_gsm8k_answer(genB[0])); gold=it["gold"]
    correct+= (pred==gold) if (pred and gold) else False; tot+=1
    if tot%20==0: print(f"  {tot}/{len(data)} acc={correct/tot:.4f}",flush=True)
print(json.dumps({"method":"AC-xmodel","ablate":a.ablate,"A":a.model_A,"B":a.model_B,"task":a.task,"LA":LA,"LB":LB,"combine":a.combine,"accuracy":correct/tot,"correct":correct,"total":tot}),flush=True)
