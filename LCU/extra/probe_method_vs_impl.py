import torch, os
from transformers import AutoModelForCausalLM, AutoTokenizer
os.environ["HF_HUB_OFFLINE"]="1"
mid="NousResearch/Meta-Llama-3.1-8B-Instruct"
tok=AutoTokenizer.from_pretrained(mid, local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
Q=["Natalia sold clips to 48 friends in April, then half as many in May. How many total?",
   "Weng earns 12 dollars per hour babysitting. Yesterday she did 50 minutes. How much did she earn?",
   "Betty needs 100 dollars for a wallet, has half, parents give 15, grandparents give twice the parents. How much more does she need?",
   "A robe takes 2 bolts of blue fiber and half that of white. How many bolts total?",
   "James writes a 3-page letter to 2 friends twice a week. How many pages a year?",
   "Mark has 3 tanks, each with 4 pregnant fish having 20 young each. How many young total?",
   "A store sells 20 apples and 30 oranges daily. How many fruits in a week?",
   "Tom buys 5 books at 8 dollars each and pays with 50. How much change?"]

@torch.no_grad()
def run(q, mode, steps=20):
    prompt=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)+"<think>"
    ids=tok(prompt,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
    out=model(ids,output_hidden_states=True,use_cache=True,return_dict=True)
    past=out.past_key_values; last=out.hidden_states[-1][:,-1,:]
    emb_norm=out.hidden_states[0][:,-1,:].norm().item()
    for _ in range(steps):
        vec=last
        if mode=="norm": vec=last/(last.norm()+1e-6)*emb_norm
        out=model(inputs_embeds=vec.unsqueeze(1),past_key_values=past,output_hidden_states=True,use_cache=True,return_dict=True)
        past=out.past_key_values; last=out.hidden_states[-1][:,-1,:]
    plen=past[0][0].shape[2]
    am=torch.ones((1,plen+ids.shape[1]),dtype=torch.long,device="cuda")
    cp=torch.arange(plen,plen+ids.shape[1],device="cuda")
    g=model.generate(input_ids=ids,attention_mask=am,past_key_values=past,cache_position=cp,max_new_tokens=100,do_sample=False,pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][ids.shape[1]:],skip_special_tokens=True).strip()

for mode in ["raw","norm"]:
    empty=0; sample=""
    for q in Q:
        o=run(q,mode)
        if len(o)==0: empty+=1
        elif not sample: sample=o[:120]
    print(f"Llama-Inst mode={mode}: empty {empty}/8 | sample_nonempty={sample!r}")
