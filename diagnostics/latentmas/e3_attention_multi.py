"""E3 multi-condition control: 同槽位 [pl:pl+STEPS]、同 receiver,只变槽内容。
LATENT(回灌) / NOISE-embed(匹配范数高斯,走inputs_embeds=latent同机制噪声) /
TEXT-greedy / TEXT-sampled(T0.6) / TEXT-shuffled(贪心token打乱) / TEXT-random(随机词表).
receiver 按 query 分块(数学等价整段)。eager 取 attentions。"""

# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_sys.path.insert(0, str(_REPO_ROOT / "systems/LatentMAS"))
_repo_os.chdir(_REPO_ROOT / "systems/LatentMAS")

import os, torch, statistics, random
from types import SimpleNamespace
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompts import build_agent_message_sequential_latent_mas
from data import load_gpqa_diamond
torch.manual_seed(0); random.seed(0)
MODEL=os.environ.get("MODEL","Qwen/Qwen3-14B"); STEPS=8
NQ=int(os.environ.get("NQ","-1")); CH=int(os.environ.get("CH","48"))
args=SimpleNamespace(model_name=MODEL, method="latent_mas", task="gpqa", think=False, prompt="sequential", max_new_tokens=2048, temperature=0.6, top_p=0.95)
tok=AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True, device_map={"":0}).eval()
VOCAB=model.config.vocab_size; NL=model.config.num_hidden_layers; NH=model.config.num_attention_heads
data=list(load_gpqa_diamond("test")); data=data if NQ<0 else data[:NQ]
CONDS=["LATENT","NOISE-embed","TEXT-greedy","TEXT-sampled","TEXT-shuffled","TEXT-random"]
print(f"[E3-multi] {MODEL} N={len(data)} conds={CONDS}", flush=True)

def prompt_pass(ids,mask):
    return model(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)

def recv_blockshare(past, pl, past_len, ids):
    cur=past; n=ids.shape[1]
    hsum=[torch.zeros(NH,device=model.device,dtype=torch.float32) for _ in range(NL)]
    macc=0.0; qt=0
    for st in range(0,n,CH):
        chunk=ids[:,st:st+CH]; cl=past_len+st
        am=torch.ones((1,cl+chunk.shape[1]),dtype=torch.long,device=model.device)
        ro=model(input_ids=chunk, attention_mask=am, past_key_values=cur, output_attentions=True, use_cache=True, return_dict=True)
        cur=ro.past_key_values
        for li,att in enumerate(ro.attentions):
            blk=att[0][:,:,pl:past_len].sum(dim=-1).float()
            hsum[li]+=blk.sum(dim=1); macc+=blk.sum().item()
        qt+=chunk.shape[1]; del ro
    H=torch.stack([h/qt for h in hsum])
    return macc/(qt*NL*NH), H.max().item()

def fill_latent(op):
    past=op.past_key_values; lh=op.hidden_states[-1][:,-1,:]
    for s in range(STEPS):
        o=model(inputs_embeds=lh.unsqueeze(1), past_key_values=past, use_cache=True, output_hidden_states=True, return_dict=True)
        past=o.past_key_values; lh=o.hidden_states[-1][:,-1,:]
    return past
def fill_noise_embed(op):
    past=op.past_key_values; lh=op.hidden_states[-1][:,-1,:]; nrm=lh.norm().item()
    for s in range(STEPS):
        v=torch.randn_like(lh); v=v/v.norm()*nrm
        o=model(inputs_embeds=v.unsqueeze(1), past_key_values=past, use_cache=True, return_dict=True)
        past=o.past_key_values
    return past
def decode(op, sample):
    past=op.past_key_values; logits=op.logits[:,-1,:]; toks=[]
    for s in range(STEPS):
        nxt=torch.multinomial(torch.softmax(logits/0.6,dim=-1),1) if sample else logits.argmax(-1,keepdim=True)
        toks.append(nxt.item()); o=model(input_ids=nxt, past_key_values=past, use_cache=True, return_dict=True)
        past=o.past_key_values; logits=o.logits[:,-1,:]
    return past, toks
def fill_seq(op, idlist):
    past=op.past_key_values
    for t in idlist:
        o=model(input_ids=torch.tensor([[t]],device=model.device), past_key_values=past, use_cache=True, return_dict=True)
        past=o.past_key_values
    return past

res={c:{"mean":[],"max":[]} for c in CONDS}
_tag=os.environ.get("MTAG","14B")
perq=open(f"e3_multi_perq_{_tag}.tsv","w"); perq.write("qi\t"+"\t".join(f"{c}_mean\t{c}_max" for c in CONDS)+"\n")
for qi,it in enumerate(data):
    msgs=build_agent_message_sequential_latent_mas(role="planner", question=it["question"], context="", method="latent_mas", args=args)
    text=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc=tok(text, return_tensors="pt").to(model.device); ids=enc.input_ids; mask=enc.attention_mask
    pl=ids.shape[1]; past_len=pl+STEPS; row={}
    with torch.no_grad():
        pg,toks_g=decode(prompt_pass(ids,mask), False); row["TEXT-greedy"]=recv_blockshare(pg,pl,past_len,ids)
        ps,_=decode(prompt_pass(ids,mask), True);        row["TEXT-sampled"]=recv_blockshare(ps,pl,past_len,ids)
        sh=toks_g[:]; random.shuffle(sh)
        row["TEXT-shuffled"]=recv_blockshare(fill_seq(prompt_pass(ids,mask),sh),pl,past_len,ids)
        rt=[random.randrange(VOCAB) for _ in range(STEPS)]
        row["TEXT-random"]=recv_blockshare(fill_seq(prompt_pass(ids,mask),rt),pl,past_len,ids)
        row["LATENT"]=recv_blockshare(fill_latent(prompt_pass(ids,mask)),pl,past_len,ids)
        row["NOISE-embed"]=recv_blockshare(fill_noise_embed(prompt_pass(ids,mask)),pl,past_len,ids)
    for c in CONDS: res[c]["mean"].append(row[c][0]); res[c]["max"].append(row[c][1])
    perq.write(f"{qi}\t"+"\t".join(f"{row[c][0]:.5f}\t{row[c][1]:.5f}" for c in CONDS)+"\n"); perq.flush()
    if qi%20==0: print(f"  ..Q{qi} done", flush=True)
perq.close()
print(f"\n=== E3 multi-condition (slots [pl:pl+{STEPS}], same receiver, N={len(data)}) ===")
print(f"{'cond':14s}  {'mean-attn mean/med':22s}  {'max-head mean/med':22s}")
for c in CONDS:
    M=res[c]["mean"]; X=res[c]["max"]
    print(f"{c:14s}  {statistics.mean(M):.4f}/{statistics.median(M):.4f}{'':10s}{statistics.mean(X):.4f}/{statistics.median(X):.4f}")
# 关键配对(逐题 median ratio,稳健)
def med_ratio(a,b):
    rr=[x/y for x,y in zip(res[a]["max"],res[b]["max"]) if y>0]; return statistics.median(rr)
print(f"\nmax-head per-Q median ratio:  LATENT/NOISE-embed={med_ratio('LATENT','NOISE-embed'):.2f}x  LATENT/TEXT-greedy={med_ratio('LATENT','TEXT-greedy'):.2f}x  TEXT-greedy/TEXT-random={med_ratio('TEXT-greedy','TEXT-random'):.2f}x", flush=True)
