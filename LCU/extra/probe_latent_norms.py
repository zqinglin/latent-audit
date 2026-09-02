import torch, sys, os
from transformers import AutoModelForCausalLM, AutoTokenizer
os.environ["HF_HUB_OFFLINE"]="1"
mid = sys.argv[1]
tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
msgs=[{"role":"user","content":"A robe takes 2 bolts of blue fiber and half that of white. How many bolts total?"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
if not prompt.rstrip().endswith("<think>"): prompt += "<think>"
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
name = mid.split("/")[-1]
with torch.no_grad():
    out = model(ids, output_hidden_states=True, use_cache=True, return_dict=True)
    past = out.past_key_values
    inp_emb = out.hidden_states[0][:,-1,:]           # what a normal input embedding looks like
    last_hidden = out.hidden_states[-1][:,-1,:]      # what gets fed back as "embedding"
    print(f"[{name}] input_embed: norm={inp_emb.norm().item():.1f} maxabs={inp_emb.abs().max().item():.1f}")
    print(f"[{name}] step-1 last_hidden(fed as embed): norm={last_hidden.norm().item():.1f} maxabs={last_hidden.abs().max().item():.1f}  <-- mismatch vs input_embed?")
    for step in range(8):
        latent_embed = last_hidden.unsqueeze(1)      # realign OFF = feed raw hidden as embedding
        out = model(inputs_embeds=latent_embed, past_key_values=past, output_hidden_states=True, use_cache=True, return_dict=True)
        past = out.past_key_values
        last_hidden = out.hidden_states[-1][:,-1,:]
        print(f"[{name}] latent step {step}: last_hidden norm={last_hidden.norm().item():.1f} maxabs={last_hidden.abs().max().item():.1f}")
