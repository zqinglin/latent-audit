"""AC-E2: 解码"被注入的激活" h_A(donor A 在 layer-k 的末token隐状态)。
对比 LatentMAS E2(占位符 0.98): 若 AC 的 h_A 是真任务内容(低跨题相似/任务token)→ AC惰性在"接收方无视真内容"层(utilization), 非内容层。"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import torch, statistics
import torch.nn.functional as F
from types import SimpleNamespace
from models import ModelWrapper
from prompts import build_agent_messages_single_agent
from data import load_gpqa_diamond
MODEL="Qwen/Qwen3-14B"; LAYER_FRAC=0.65; NQ=8
args=SimpleNamespace(model_name=MODEL, device="cuda", method="baseline", task="gpqa", latent_space_realign=False, use_vllm=False, use_second_HF_model=False, device2="cuda", max_new_tokens=512, temperature=0.6, top_p=0.95, seed=42)
mw=ModelWrapper(MODEL, torch.device("cuda"), use_vllm=False, args=args)
model=mw.model; tok=mw.tokenizer; lm=model.get_output_embeddings()
NL=model.config.num_hidden_layers; LAYER=max(1,min(NL-1,int(LAYER_FRAC*NL)))
print(f"[AC-E2] {MODEL} layer{LAYER}/{NL}", flush=True)
data=list(load_gpqa_diamond("test"))[:NQ]
hAs=[]
for qi,it in enumerate(data):
    msgs=build_agent_messages_single_agent(question=it["question"], args=args)
    _,ids,mask,_=mw.prepare_chat_batch([msgs], add_generation_prompt=True)
    with torch.no_grad():
        o=model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    hA=o.hidden_states[LAYER][:,-1,:]
    logits=lm(hA.to(lm.weight.dtype)); top=logits[0].topk(6).indices.tolist()
    print(f"[Q{qi}] h_A top-tokens: {[tok.decode([t]).strip() for t in top]}", flush=True)
    hAs.append(hA.detach().float())
V=F.normalize(torch.cat(hAs,0),dim=1); S=V@V.T
sim=((S.sum()-S.diag().sum())/(NQ*NQ-NQ)).item()
print(f"\n=== AC-E2 === 注入激活跨题相似度 mean={sim:.3f} (对比LatentMAS latent 0.98占位符; 低=有内容→惰性在utilization层)", flush=True)
