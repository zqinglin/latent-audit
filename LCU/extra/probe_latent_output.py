import torch, sys, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
os.environ["HF_HUB_OFFLINE"]="1"
mid=sys.argv[1]
tok=AutoTokenizer.from_pretrained(mid, local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
name=mid.split("/")[-1]
msgs=[{"role":"user","content":"Natalia sold clips to 48 friends in April, then half as many in May. How many total?"}]
prompt=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
if not prompt.rstrip().endswith("<think>"): prompt+="<think>"
ids=tok(prompt,return_tensors="pt",add_special_tokens=False).input_ids.cuda()

@torch.no_grad()
def worker_latent_kv(steps=10):
    out=model(ids,output_hidden_states=True,use_cache=True,return_dict=True)
    past=out.past_key_values; last=out.hidden_states[-1][:,-1,:]
    for _ in range(steps):
        out=model(inputs_embeds=last.unsqueeze(1),past_key_values=past,output_hidden_states=True,use_cache=True,return_dict=True)
        past=out.past_key_values; last=out.hidden_states[-1][:,-1,:]
    return past

@torch.no_grad()
def judge(with_latent):
    past=worker_latent_kv() if with_latent else None
    plen=past[0][0].shape[2] if past is not None else 0
    am=torch.ones((1,plen+ids.shape[1]),dtype=torch.long,device="cuda")
    cp=torch.arange(plen,plen+ids.shape[1],device="cuda")
    out=model.generate(input_ids=ids,attention_mask=am,past_key_values=past,cache_position=cp,
                       max_new_tokens=80,do_sample=False,pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:],skip_special_tokens=True)

print(f"===== {name} =====")
print("OFF(无latent KV):", repr(judge(False)[:250]))
print("ON (注入latent KV):", repr(judge(True)[:250]))
