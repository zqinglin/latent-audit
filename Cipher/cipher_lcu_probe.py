"""
LCU probe for the CIPHER latent channel (embedding-level debate).

CIPHER channel recap (models/agent.py:_generate_embs, line ~784):
    next_token_emb = einsum("b v, v d -> b d", probs, emb_table.weight)
i.e. the message a debater emits is a SEQUENCE of probability-weighted
expectations over the vocabulary embeddings -- the continuous "ciphered"
vectors that replace sampled tokens. generate_output_embs(...)["emb"] returns
exactly this per-question message (a [T, d] tensor).

Probe 1 (decode_sim): cross-question cosine similarity of the channel's
    message vectors (we use the mean message vector per question; also report
    first-vector variant a la LatentMAS/e2_decode.py). high ~1 => the message
    is question-independent (placeholder) => inert.

Probe 2 (attn_share): the round-1 message embeddings are spliced verbatim into
    the RECEIVER's round-2 debate prompt (models/agent.py:_get_debate_prompt_embs,
    the `_other_sol_emb` slot fed via inputs_embeds). We run the receiver forward
    over that debate prompt with output_attentions and measure the fraction of
    attention mass landing on the message-embedding positions, vs the uniform
    baseline (message_len / total_len). low (<= uniform) => channel ignored.
"""
import os, sys, statistics
import torch
import torch.nn.functional as F
from einops import rearrange

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.chdir(_HERE)

from models.agent import Agent
from models.utils import read_jsonl

ENGINE = "llama-2-7b-hf"
MODEL_PATH = "cipher_models/Llama-2-7b-hf"
DATASET = "gsm"
INIT_PROMPT = "prompts_v2/gsm8k/init_question_3shot_v3.txt"
DEBATE_PROMPT = "prompts_v2/gsm8k/debate_2debaters_vector_language_v1.txt"
DATA = "data/gsm/gsm8k_split_test200ques.jsonl"
NQ = 8
MAX_NEW_TOKENS = 60          # message length cap; keep modest for speed
TEMPERATURE = 0.01           # CIPHER default-ish; near-greedy expectation

torch.manual_seed(42)

# ---- GPU guard (card 4 only; CUDA_VISIBLE_DEVICES=4 => device 0 here) ----
free, total = torch.cuda.mem_get_info(0)
print(f"[gpu] free={free/1e9:.1f}GB total={total/1e9:.1f}GB", flush=True)
assert free / 1e9 >= 16, "less than 16GB free on card 4"

agent = Agent(
    initial_prompt_path=INIT_PROMPT,
    debate_prompt_path=DEBATE_PROMPT,
    engine=ENGINE,
    agent_path=MODEL_PATH,
    dataset=DATASET,
    no_convert_ans_choice=True,
    max_new_tokens=MAX_NEW_TOKENS,
    debug=False,
)
model = agent.agent
emb_table = agent.emb_table

data = read_jsonl(DATA)[:NQ]
questions = [d["question"] for d in data]

# ============ Generate the CIPHER message (embedding-level) per question ============
print(f"[gen] generating CIPHER embedding-messages for {NQ} questions...", flush=True)
msg_embs = []   # list of [T_i, d] tensors -- the ciphered message
for qi, q in enumerate(questions):
    out = agent.give_first_solutions(
        questions=[q],
        temperature=TEMPERATURE,
        top_p=1.0,
        vector_language=True,   # << emits the continuous ciphered embedding message
        top_p_emb=1.0,
        top_k_emb=-1,
        l2_norm=False,
        early_stop=True,
        convert_to_cpu=False,
    )
    e = out["emb"][0]           # [T_i, d]
    msg_embs.append(e.detach().float())
    print(f"  [Q{qi}] msg_len={e.shape[0]} nn_text={out['nearest_neighbor_texts'][0][:60]!r}", flush=True)

# ============ Probe 1: cross-question cosine of message vectors ============
def offdiag_mean(vecs):
    V = F.normalize(torch.stack(vecs, 0), dim=1)   # [N, d]
    S = V @ V.T
    n = V.shape[0]
    return ((S.sum() - S.diag().sum()) / (n * n - n)).item(), S

mean_vecs = [e.mean(0) for e in msg_embs]          # mean ciphered vector per question
first_vecs = [e[0] for e in msg_embs]              # first ciphered vector per question

decode_sim_mean, S_mean = offdiag_mean(mean_vecs)
decode_sim_first, _ = offdiag_mean(first_vecs)

print("\n=== Probe 1: cross-question cosine (mean message vector) ===")
for r in S_mean.tolist():
    print("  " + " ".join(f"{x:.3f}" for x in r))
print(f"decode_sim (mean-vec, off-diag) = {decode_sim_mean:.4f}")
print(f"decode_sim (first-vec, off-diag) = {decode_sim_first:.4f}  (e2-style)")
print("  (closer to 1 => more question-independent => more placeholder-like)", flush=True)

# ============ Probe 2: receiver attention share on message positions ============
# Build a round-2 debate prompt embedding for a 2-debater debate, where the
# sender's round-1 message (msg_embs) is spliced in as the "other agent's solution".
# Then run the receiver forward (output_attentions) and measure attention on the
# message positions vs uniform.
print("\n=== Probe 2: receiver attention share on message-embedding positions ===", flush=True)

# helpers to mirror _get_debate_prompt_embs splicing, but track message span
def text_emb(s, is_bos):
    toks = agent._prompts_to_tokens([s], is_bos=is_bos)[0]
    return emb_table(toks.to(agent.device))

sep = agent.sep_token_ids
backtick_start_emb = emb_table(torch.tensor([sep["backtick_start"]], device=agent.device))
backtick_end_emb = emb_table(torch.tensor([sep["backtick_end"]], device=agent.device))
double_enters_emb = emb_table(sep["double_enters"])
your_solution_emb = emb_table(sep["your_solution"])
correct_solution_emb = emb_table(sep["correct_solution"])
lets_emb = emb_table(sep["lets_think_step_by_step"])

def agent_k_template(agent_idx):
    agent_k = agent.tokenizer(f"{agent_idx}").input_ids[-1]
    return emb_table(torch.tensor([19661, 29871, agent_k, 29915, 29879, 1650, 29901], device=agent.device))

fracs = []
uniforms = []
for qi, q in enumerate(questions):
    # receiver = agent 2; it sees agent 1's (the sender's) message as "other sol".
    debate_prompt = agent.make_debate_prompt(q, prev_sols=("", ""), agent_idx=1,
                                             vector_language=True)
    debate_prompt_emb = text_emb(debate_prompt, is_bos=True)
    other_msg = msg_embs[qi].to(agent.device).to(emb_table.weight.dtype)  # [T, d]
    my_sol = msg_embs[(qi + 1) % NQ].to(agent.device).to(emb_table.weight.dtype)  # receiver's own r1 msg

    parts = []
    span_start = None
    span_len = other_msg.shape[0]
    # mirror non-positional-bias ordering in _get_debate_prompt_embs:
    parts.append(debate_prompt_emb)
    parts.append(agent_k_template(1))
    parts.append(backtick_start_emb)
    # ---- message span begins ----
    cur = sum(p.shape[0] for p in parts)
    span_start = cur
    parts.append(other_msg)
    # ---- message span ends ----
    parts.append(backtick_end_emb)
    parts.append(double_enters_emb)
    parts.append(your_solution_emb)
    parts.append(backtick_start_emb)
    parts.append(my_sol)
    parts.append(backtick_end_emb)
    parts.append(double_enters_emb)
    parts.append(correct_solution_emb)
    parts.append(backtick_start_emb)
    parts.append(lets_emb)

    inp = torch.cat(parts, 0).unsqueeze(0)   # [1, L, d]
    L = inp.shape[1]
    with torch.inference_mode():
        o = model(inputs_embeds=inp, output_attentions=True, use_cache=False, return_dict=True)
    if o.attentions is None:
        print("attentions None -> attn_share N/A"); fracs = None; break
    # average over layers & heads; query = the receiver's generation onset region
    # (positions AFTER the message, i.e. correct_solution onward = where receiver reasons)
    recv_q_start = span_start + span_len   # everything the receiver writes attends back
    layer_fracs = []
    for att in o.attentions:                # [1, h, q, k]
        a = att[0]                          # [h, q, k]
        a = a[:, recv_q_start:, :]          # receiver-side queries only
        on_msg = a[:, :, span_start:span_start + span_len].sum(dim=-1)
        tot = a.sum(dim=-1).clamp(min=1e-9)
        layer_fracs.append((on_msg / tot).mean().item())
    f = sum(layer_fracs) / len(layer_fracs)
    # uniform baseline: message positions as fraction of all keys the receiver can see
    uni = span_len / L
    fracs.append(f); uniforms.append(uni)
    print(f"  [Q{qi}] attn_on_msg={f:.4f}  uniform={uni:.4f}  (msg_len={span_len}, L={L})", flush=True)

if fracs:
    attn_share = statistics.mean(fracs)
    uniform = statistics.mean(uniforms)
    print(f"\nattn_share = {attn_share:.4f}   uniform = {uniform:.4f}")
    print("  (attn_share <= uniform => message positions ignored / no special weight)")
else:
    attn_share = None; uniform = None

# ============ Append results ============
RES = "cipher_probe_results.txt"
with open(RES, "a") as f:
    if attn_share is not None:
        f.write(f"CIPHER decode_sim={decode_sim_mean:.4f} ; "
                f"CIPHER attn_share={attn_share:.4f} (uniform={uniform:.4f})\n")
    else:
        f.write(f"CIPHER decode_sim={decode_sim_mean:.4f} ; "
                f"CIPHER attn_share=N/A (attentions unavailable)\n")
print(f"\n[done] appended to {RES}", flush=True)
