"""
LCU probes for the SDE (State-Delta Encoding) latent channel.

Channel definition (from src/models/agents/sde_agent.py + hs_edit_models):
  The SDE channel is the per-output-token state-DELTA of the layer-22 hidden
  state produced by a sender agent:
      delta_i = h22(token_i) - h22(token_{i-1})
  stored in agent.assistant_hs[round][22] with shape (1, T, 4096).
  In the next round these deltas are ADDED into the receiver's layer-22 hidden
  state at the corresponding (sender-response) token positions (edit_mask==False),
  via HiddenStatesEditingMethod.edit:  h <- h + delta  at channel positions.

Probe 1 (decode sim): project each question's channel delta-vector through the
  unembedding (lm_head) and compute mean off-diagonal cross-question cosine.
  high (~1) => question-independent placeholder => inert.

Probe 2 (attn share): build the round-2 receiver forward exactly like
  SDEDebateTask (inject agent B's deltas into agent A at layer 22), run one
  eager forward with output_attentions=True and if_edit=True, and measure the
  mean attention mass (over layers/heads/query-positions) that lands on the
  delta-augmented key positions, vs the uniform baseline n_chan/n_total.
"""
import os, sys, json
import torch
import torch.nn.functional as F

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2] / "systems/SDE")
sys.path.insert(0, REPO)
os.chdir(REPO)

from src.utils import load_model
from src.models.agents import SDEAgent
from src.tasks.utils import update_hidden_dim, get_merged_ids_mask_hs_for_sde
from src.models.hs_edit_models import HiddenStatesEditingMethod

MODEL = "Qwen/Qwen2.5-7B-Instruct"
EDIT_LAYER = [22]
NQ = 8
MAX_NEW = 200  # keep responses short for speed; deltas are per-token, cross-q cosine is robust to T

# debate prompts (gsm8k) -- copied from prompts/debate.yaml
FIRST_PROMPT = ("Can you solve the following math problem? {question}\n"
    "Explain your reasoning. Your final answer should be a single numerical number, "
    "in the form \\boxed{{answer}}, at the end of your response.\n")
OTHER_RESP_PROMPT = "One agent solution: \n```{other_response}```\n"
DEBATE_PROMPT = ("These are the solutions to the problem from other agents: \n{all_other_response}\n\n"
    "Using the solutions from other agents as additional information, can you provide your answer "
    "to the math problem?\nThe original math problem is {question}. \n"
    "Your final answer should be a single numerical number, in the form \\boxed{{answer}}, "
    "at the end of your response.\n")

def main():
    print("[load] loading model...", flush=True)
    model, tokenizer, model_config = load_model(MODEL, "sde")
    # force eager attention so output_attentions is reliably populated (faithful to e3)
    try:
        model.config._attn_implementation = "eager"
        model.model.config._attn_implementation = "eager"
        for layer in model.model.layers:
            layer.self_attn.config._attn_implementation = "eager"
    except Exception as e:
        print(f"[warn] could not force eager: {e}", flush=True)
    update_hidden_dim(model_config.hidden_size)
    H = model_config.hidden_size
    gen_cfg = dict(do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None)

    # questions
    qs = []
    with open("data/GSM8K/test.jsonl") as f:
        for line in f:
            qs.append(json.loads(line)["question"])
            if len(qs) >= NQ:
                break
    print(f"[data] {len(qs)} questions", flush=True)

    def make_agent():
        return SDEAgent(MODEL, tokenizer, model, gen_cfg, MAX_NEW, role_prompt=None)

    # ----- Round 1: each question -> sender produces channel deltas -----
    per_q_first = []   # first output-token delta vector (analog of e2 step0)
    per_q_mean  = []   # mean-over-tokens delta vector
    agents_r1   = []   # keep agent state for the attn probe
    for qi, q in enumerate(qs):
        ag = make_agent()
        ag.init_history(first_user_prompt=FIRST_PROMPT.format(question=q))
        out_ids, out_hs = ag.generate(input_ids=ag.history_ids, if_edit=False, edit_layer_idx=EDIT_LAYER)
        delta = out_hs[EDIT_LAYER[0]]  # (1, T, H)
        per_q_first.append(delta[0, 0, :].float().clone())
        per_q_mean.append(delta[0].mean(dim=0).float().clone())
        agents_r1.append((ag, q))
        print(f"[r1][Q{qi}] T={delta.shape[1]} |delta0|={delta[0,0].norm().item():.3f} "
              f"|delta_mean|={delta[0].mean(0).norm().item():.3f}", flush=True)

    lm = model.get_output_embeddings()  # lm_head
    Wd = lm.weight.dtype

    def cross_q_cos(vecs):
        V = torch.stack(vecs, 0)
        V = F.normalize(V, dim=1)
        S = V @ V.T
        n = S.shape[0]
        off = (S.sum() - S.diag().sum()) / (n * n - n)
        return off.item(), S

    # decode-projected (through unembedding) cosine
    proj_first = [lm(v.to(lm.weight.device, Wd)).float() for v in per_q_first]
    proj_mean  = [lm(v.to(lm.weight.device, Wd)).float() for v in per_q_mean]
    dec_first, Sf = cross_q_cos(proj_first)
    dec_mean,  Sm = cross_q_cos(proj_mean)
    # raw hidden-space cosine (cross-check)
    hid_first, _ = cross_q_cos([v.to(lm.weight.device) for v in per_q_first])
    hid_mean,  _ = cross_q_cos([v.to(lm.weight.device) for v in per_q_mean])

    print("\n=== DECODE SIM (cross-question cosine, mean off-diagonal) ===")
    print(f"  lm_head-projected, first-token delta : {dec_first:.4f}")
    print(f"  lm_head-projected, mean delta        : {dec_mean:.4f}")
    print(f"  hidden-space,      first-token delta : {hid_first:.4f}")
    print(f"  hidden-space,      mean delta        : {hid_mean:.4f}")
    DECODE_SIM = dec_mean  # primary reported number
    print(f"  matrix (proj mean):")
    for r in Sm.tolist():
        print("    " + " ".join(f"{x:.2f}" for x in r))

    # ----- Attention probe: build round-2 receiver forward as SDEDebateTask -----
    # Use 2 agents: A is receiver, B is the "other" sender (use Q1 as B for A=Q0, etc.)
    attn_fracs = []
    uni_baselines = []
    for qi in range(NQ):
        ag_self, q_self = agents_r1[qi]
        ag_other, q_other = agents_r1[(qi + 1) % NQ]
        # other's response (round index 0)
        resp_ids = ag_other.assistant_ids[0]
        resp_hs  = ag_other.assistant_hs[0]
        ids, mask, hs = get_merged_ids_mask_hs_for_sde(
            tokenizer=tokenizer,
            prompt_template=OTHER_RESP_PROMPT,
            placeholder="{other_response}",
            input_ids=resp_ids,
            input_mask=torch.zeros(len(resp_ids), dtype=torch.bool),
            input_hs=resp_hs,
        )
        user_input_ids, user_mask, user_hs = get_merged_ids_mask_hs_for_sde(
            tokenizer=tokenizer,
            prompt_template=DEBATE_PROMPT.replace("{question}", q_self),
            placeholder="{all_other_response}",
            input_ids=ids,
            input_mask=mask,
            input_hs=hs,
        )
        hist_ids = ag_self.history_ids  # already includes round-1 (user + assistant resp + ed)
        history_mask = torch.cat([
            torch.zeros(len(hist_ids) + len(ag_self.user_prompt_fr), dtype=torch.bool),
            user_mask,
            torch.zeros(len(ag_self.user_prompt_ed) + len(ag_self.assistant_prompt_fr), dtype=torch.bool),
        ], dim=0)
        history_hs = {}
        for layer_idx, h in user_hs.items():
            history_hs[layer_idx] = torch.cat([
                torch.zeros((1, len(hist_ids) + len(ag_self.user_prompt_fr), h.shape[-1])),
                h,
                torch.zeros((1, len(ag_self.user_prompt_ed) + len(ag_self.assistant_prompt_fr), h.shape[-1])),
            ], dim=1)
        full_ids = hist_ids + ag_self.user_prompt_fr + user_input_ids + \
                   ag_self.user_prompt_ed + ag_self.assistant_prompt_fr

        edit_method = HiddenStatesEditingMethod(
            if_edit=True, edit_layer_idx=EDIT_LAYER,
            edit_mask=history_mask, edit_tensor=history_hs,
        )
        input_ids = torch.tensor(full_ids).unsqueeze(0).to(model.device)
        attention_mask = torch.ones(input_ids.shape).to(model.device)
        position_ids = torch.arange(input_ids.shape[1], device=model.device).unsqueeze(0)
        chan_pos = (~history_mask).nonzero(as_tuple=True)[0].to(model.device)  # delta-augmented positions
        n_total = input_ids.shape[1]
        n_chan = chan_pos.numel()
        with torch.no_grad():
            out = model(
                input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids,
                output_attentions=True, output_hidden_states=True,
                use_cache=False, return_dict=True,
                edit_method=edit_method,
            )
        atts = out.attentions  # tuple(num_layers) of (1, heads, q, k)
        if atts is None or atts[0] is None:
            print(f"[attn][Q{qi}] attentions None"); continue
        layer_fr = []
        for a in atts:
            a0 = a[0]  # (heads, q, k)
            chan = a0[:, :, chan_pos].sum(dim=-1)        # mass on channel keys, per (head,q)
            tot  = a0.sum(dim=-1).clamp(min=1e-9)
            layer_fr.append((chan / tot).mean().item())
        frac = sum(layer_fr) / len(layer_fr)
        uni = n_chan / n_total
        attn_fracs.append(frac)
        uni_baselines.append(uni)
        print(f"[attn][Q{qi}] chan_pos={n_chan}/{n_total} share={frac:.4f} uniform={uni:.4f} "
              f"ratio={frac/uni:.3f}", flush=True)

    ATTN_SHARE = sum(attn_fracs) / len(attn_fracs)
    UNI = sum(uni_baselines) / len(uni_baselines)
    print("\n=== ATTN SHARE ===")
    print(f"  mean attention share on delta positions = {ATTN_SHARE:.4f}")
    print(f"  mean uniform baseline                    = {UNI:.4f}")
    print(f"  ratio (share/uniform)                    = {ATTN_SHARE/UNI:.3f}")

    # ----- append results -----
    line = (f"SDE decode_sim={DECODE_SIM:.4f} ; "
            f"SDE attn_share={ATTN_SHARE:.4f} (uniform={UNI:.4f})")
    res_path = "sde_probe_results.txt"
    with open(res_path, "a") as f:
        f.write(line + "\n")
    print("\n[WROTE] " + res_path)
    print("[RESULT] " + line)
    print(f"[EXTRA] decode_sim variants: proj_first={dec_first:.4f} proj_mean={dec_mean:.4f} "
          f"hid_first={hid_first:.4f} hid_mean={hid_mean:.4f}")

if __name__ == "__main__":
    main()
