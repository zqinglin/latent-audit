"""E2: 解码 latent thought —— 看 latent 交互了个啥。
对几道题, 生成 latent thoughts(强制 steps>0), 把每个 latent 向量过 lm_head 取最近 token。
连贯推理→latent载信息; 乱码/泛化/跨题趋同→占位符(支撑"通道低带宽")。
"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import torch, sys
from types import SimpleNamespace
import torch.nn.functional as F
from models import ModelWrapper
from prompts import build_agent_message_sequential_latent_mas
from data import load_gpqa_diamond, load_gsm8k

MODEL="deepseek-ai/DeepSeek-R1-Distill-Llama-8B"; STEPS=40; NQ=5
args=SimpleNamespace(model_name=MODEL, device="cuda", method="latent_mas", task="gpqa",
    latent_space_realign=False, use_vllm=False, use_second_HF_model=False, device2="cuda",
    max_new_tokens=2048, temperature=0.6, top_p=0.95, seed=42, think=False, prompt="sequential")
mw=ModelWrapper(MODEL, torch.device("cuda"), use_vllm=False, args=args)
model=mw.model; tok=mw.tokenizer; lm=model.get_output_embeddings()
data=list(load_gpqa_diamond("test"))[:NQ]
first_vecs=[]
for qi,it in enumerate(data):
    msgs=build_agent_message_sequential_latent_mas(role="planner", question=it["question"], context="", method="latent_mas", args=args)
    _,ids,mask,_=mw.prepare_chat_batch([msgs], add_generation_prompt=True)
    with torch.no_grad():
        out=model(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)
        past=out.past_key_values; lh=out.hidden_states[-1][:,-1,:]
        toks=[]
        for s in range(STEPS):
            logits=lm(lh.to(lm.weight.dtype))            # [1,V]
            top=logits[0].topk(4).indices.tolist()
            toks.append("|".join(tok.decode([t]).strip() for t in top))
            if s==0: first_vecs.append(lh.detach().float().clone())
            o=model(inputs_embeds=lh.unsqueeze(1), past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
            past=o.past_key_values; lh=o.hidden_states[-1][:,-1,:]
    print(f"[Q{qi}] {it['question'][:70].strip()!r}")
    print(f"   latent thoughts → top-tokens/step: {toks}", flush=True)
# 跨题 latent 是否趋同(占位符=高相似)
print("\n=== 跨题 latent(step0)余弦相似度矩阵 ===")
V=torch.cat(first_vecs,0); V=F.normalize(V,dim=1); S=(V@V.T)
for r in S.tolist(): print("  "+" ".join(f"{x:.2f}" for x in r))
print(f"平均非对角相似度: {((S.sum()-S.diag().sum())/(NQ*NQ-NQ)).item():.3f}  (越接近1=越趋同=越像占位符)", flush=True)
