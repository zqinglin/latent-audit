
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import numpy as np
"""E3 position-matched control: 同一槽位 [prompt_len:prompt_len+STEPS],
唯一变量 = 槽内容是 latent 回灌(hidden states) 还是真实解码的 text token。
位置/数量/recency/receiver query 全锁死。eager 取 attentions。"""
import os, torch, statistics
from types import SimpleNamespace
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompts import build_agent_message_sequential_latent_mas
from data import load_gpqa_diamond
MODEL=os.environ.get("MODEL","Qwen/Qwen3-14B"); STEPS=8; NQ=int(os.environ.get("NQ","-1"))  # -1 = 全量
args=SimpleNamespace(model_name=MODEL, method="latent_mas", task="gpqa", think=False, prompt="sequential", max_new_tokens=2048, temperature=0.6, top_p=0.95)
tok=AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True, device_map={"":0}).eval()
data=list(load_gpqa_diamond("test")); data = data if NQ < 0 else data[:NQ]
print(f"[E3-matched] {MODEL} eager attn loaded, N={len(data)}", flush=True)

NL=model.config.num_hidden_layers; NH=model.config.num_attention_heads; CH=int(os.environ.get("CH","48"))

def recv_blockshare(past, prompt_len, past_len, ids):
    """receiver 重读 prompt(按 query 分块以省显存, 数学上与整段等价: softmax 对 key 归一化,
    causal 缓存顺延)。返回 (block 均值占比, block per-head 最大占比)。
    注: softmax 已对全部 key 归一化(sum=1), 故 share = block 列之和, 无需再除 tot。"""
    cur_past=past; n=ids.shape[1]
    hsum=[torch.zeros(NH, device=model.device, dtype=torch.float32) for _ in range(NL)]
    mean_acc=0.0; q_total=0
    for st in range(0, n, CH):
        chunk=ids[:, st:st+CH]; cur_len=past_len+st
        amask=torch.ones((1, cur_len+chunk.shape[1]), dtype=torch.long, device=model.device)
        ro=model(input_ids=chunk, attention_mask=amask, past_key_values=cur_past, output_attentions=True, use_cache=True, return_dict=True)
        cur_past=ro.past_key_values
        for li,att in enumerate(ro.attentions):
            blk=att[0][:,:,prompt_len:past_len].sum(dim=-1).float()   # [H, chunk] block 列之和
            hsum[li]+=blk.sum(dim=1)                                  # 累加(对 query 求和)
            mean_acc+=blk.sum().item()
        q_total+=chunk.shape[1]
        del ro
    H=torch.stack([h/q_total for h in hsum])                          # [L,H] per-head mean over queries
    mean_share=mean_acc/(q_total*NL*NH)
    return mean_share, H.max().item(), H.detach().cpu().numpy()

lat_mean=[]; lat_max=[]; txt_mean=[]; txt_max=[]; latH=[]; txtH=[]
for qi,it in enumerate(data):
    msgs=build_agent_message_sequential_latent_mas(role="planner", question=it["question"], context="", method="latent_mas", args=args)
    text=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc=tok(text, return_tensors="pt").to(model.device); ids=enc.input_ids; mask=enc.attention_mask
    prompt_len=ids.shape[1]; past_len=prompt_len+STEPS
    with torch.no_grad():
        # --- LATENT fill: 回灌 last-hidden STEPS 次(LatentMAS 机制) ---
        out=model(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)
        past=out.past_key_values; lh=out.hidden_states[-1][:,-1,:]
        for s in range(STEPS):
            o=model(inputs_embeds=lh.unsqueeze(1), past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
            past=o.past_key_values; lh=o.hidden_states[-1][:,-1,:]
        lm, lx, Hlat = recv_blockshare(past, prompt_len, past_len, ids)
        # --- TEXT fill: 同样槽位, 真实贪心解码 STEPS 个 token ---
        out2=model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True)
        past_t=out2.past_key_values
        nxt=out2.logits[:,-1,:].argmax(-1, keepdim=True)
        for s in range(STEPS):
            o=model(input_ids=nxt, past_key_values=past_t, use_cache=True, return_dict=True)
            past_t=o.past_key_values; nxt=o.logits[:,-1,:].argmax(-1, keepdim=True)
        tm, tx, Htxt = recv_blockshare(past_t, prompt_len, past_len, ids)
    lat_mean.append(lm); lat_max.append(lx); txt_mean.append(tm); txt_max.append(tx); latH.append(Hlat); txtH.append(Htxt)
    print(f"[Q{qi}] LATENT mean={lm:.4f} max-head={lx:.4f}  |  TEXT mean={tm:.4f} max-head={tx:.4f}  (uniform={STEPS/past_len:.4f})", flush=True)

print(f"\n=== E3 position-matched control (slots [prompt_len:prompt_len+{STEPS}], latent-fill vs real-text-fill, NQ={NQ}) ===")
print(f"LATENT  mean={statistics.mean(lat_mean):.4f}  max-head mean/peak={statistics.mean(lat_max):.4f}/{max(lat_max):.4f}")
print(f"TEXT    mean={statistics.mean(txt_mean):.4f}  max-head mean/peak={statistics.mean(txt_max):.4f}/{max(txt_max):.4f}")
rm=statistics.mean(lat_mean)/max(statistics.mean(txt_mean),1e-9)
rx=statistics.mean(lat_max)/max(statistics.mean(txt_max),1e-9)
print(f"ratio LATENT/TEXT  mean={rm:.2f}x  max-head={rx:.2f}x")
print("→ ≈1 = latent 被当作等价文本一样关注; <<1 = 同位置 latent 被显著少关注(通道惰性,且已控位置/recency)", flush=True)

np.savez("e3_heatmap.npz", LAT=np.mean(latH,0), TXT=np.mean(txtH,0))
print("[saved e3_heatmap.npz] shape", np.mean(latH,0).shape)
