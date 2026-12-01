"""AC (Communicating Activations) 重实现 v1 (同模型版, in our framework)。
A 先生成解答 -> 取 A 末token的 layer-k 隐状态 h_A -> 注入 B 的 layer-k 末token -> B 生成答案。
--ablate: 不注入(B 单干)= E1 通道消融对照。机制审计: 注入是否改变 B 输出(惰性?)。
usage: python ac_run.py --model Qwen/Qwen3-14B --task gpqa --layer_frac 0.65 --max_samples 100 [--ablate]
"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import argparse, torch
from types import SimpleNamespace
from models import ModelWrapper
from prompts import build_agent_messages_single_agent
from utils import extract_gsm8k_answer, normalize_answer
from data import load_gsm8k, load_gpqa_diamond

ap=argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-14B"); ap.add_argument("--task", default="gpqa")
ap.add_argument("--layer_frac", type=float, default=0.65); ap.add_argument("--max_samples", type=int, default=100)
ap.add_argument("--ablate", action="store_true"); ap.add_argument("--num_shards",type=int,default=1); ap.add_argument("--shard_id",type=int,default=0); ap.add_argument("--combine", default="replace", choices=["replace","mean","sum"])
ap.add_argument("--a_max_new", type=int, default=1024); ap.add_argument("--b_max_new", type=int, default=2048)
a=ap.parse_args()
args=SimpleNamespace(model_name=a.model, device="cuda", method="baseline", task=a.task,
    latent_space_realign=False, use_vllm=False, use_second_HF_model=False, device2="cuda",
    max_new_tokens=a.b_max_new, temperature=0.6, top_p=0.95, seed=42)
mw=ModelWrapper(a.model, torch.device("cuda"), use_vllm=False, args=args)
model=mw.model; tok=mw.tokenizer
NL=model.config.num_hidden_layers; LAYER=max(1,min(NL-1,int(a.layer_frac*NL)))
print(f"[AC] model={a.model} layers={NL} inject_layer={LAYER} ablate={a.ablate} combine={a.combine}",flush=True)
data={"gpqa":load_gpqa_diamond,"gsm8k":load_gsm8k}[a.task]
data=list(data(split="test"))[:a.max_samples]
if a.num_shards>1: data=data[a.shard_id::a.num_shards]

inj={"h":None,"on":False}
def hook(module,inp,out):
    if not inj["on"] or inj["h"] is None: return out
    h=out[0] if isinstance(out,tuple) else out
    if h.shape[1]>1:  # 仅 prefill(seq>1) 注入末token
        ha=inj["h"].to(h.dtype).to(h.device)
        if a.combine=="replace": h[:, -1, :]=ha
        elif a.combine=="mean": h[:, -1, :]=0.5*(h[:,-1,:]+ha)
        else: h[:, -1, :]=h[:,-1,:]+ha
    return (h,)+out[1:] if isinstance(out,tuple) else h
model.model.layers[LAYER].register_forward_hook(hook)

correct=tot=0
for it in data:
    msgs=build_agent_messages_single_agent(question=it["question"], args=args)
    _,ids,mask,_=mw.prepare_chat_batch([msgs], add_generation_prompt=True)
    h_A=None
    if not a.ablate:
        # A 生成解答
        with torch.no_grad():
            genA,_=mw.generate_text_batch(ids,mask,max_new_tokens=a.a_max_new,temperature=0.6,top_p=0.95)
        fullA=tok(tok.batch_decode(ids,skip_special_tokens=True)[0]+genA[0], return_tensors="pt").to(model.device)
        with torch.no_grad():
            oA=model(**fullA, output_hidden_states=True, use_cache=False)
        h_A=oA.hidden_states[LAYER][:, -1, :].detach().clone()
    # B 生成(注入 or 单干)
    inj["h"]=h_A; inj["on"]=(not a.ablate)
    with torch.no_grad():
        genB,_=mw.generate_text_batch(ids,mask,max_new_tokens=a.b_max_new,temperature=0.6,top_p=0.95)
    inj["on"]=False
    pred=normalize_answer(extract_gsm8k_answer(genB[0])); gold=it["gold"]
    correct+= (pred==gold) if (pred and gold) else False; tot+=1
    if tot%20==0: print(f"  {tot}/{len(data)} acc={correct/tot:.4f}",flush=True)
import json
print(json.dumps({"method":"AC","ablate":a.ablate,"model":a.model,"task":a.task,"layer":LAYER,"combine":a.combine,"accuracy":correct/tot,"correct":correct,"total":tot}),flush=True)
