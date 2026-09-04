# Latent communication in multi-agent LLMs: a reproducible audit

> **Paper:** *Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs* — arXiv link coming soon.

![The promise of latent agent-to-agent communication versus what the channel actually carries: lossless is not meaningful.](assets/teaser.png)

Multi-agent LLM systems increasingly let agents exchange information through
*latent* channels — hidden states, KV-caches, or embeddings — instead of natural
language, on the promise that this is a lossless and more efficient form of
collaboration. This repository asks whether those latent channels actually carry
useful information, and releases the code and diagnostics behind what we found.

## What we find

- **Training-free latent channels are largely inert.** The receiving agent's
  answer barely changes when the channel is ablated, the transmitted content is
  near-constant across different questions, and the receiver puts little
  attention on the channel positions. Latent multi-agent systems end up behaving
  like an expensive single agent — *lossless, but meaningless*.
- **Trained channels help only narrowly.** Learned cache fusion can move real
  information, but the benefit is task-dependent and fragile: it helps
  knowledge-style tasks, hurts multi-step reasoning, and fades as the base model
  gets stronger.
- **Text still buys the gains latent methods claim.** Plain natural-language
  communication yields genuine accuracy on hard tasks (at a compute cost), so the
  gap is not closed by going latent.

![Latent-MAS is an expensive single agent: per-benchmark compute cost (bars) against per-task accuracy (markers) for the single agent, Latent-MAS, and Text-MAS across seven benchmarks and three models.](assets/efficiency.png)

## What's in this repository

Code to reproduce the audit across four published latent-communication systems
— LatentMAS, SDE, Cipher, and C2C — together with the **Latent Channel Utility
(LCU)** diagnostic, a small three-probe harness that turns the findings above
into per-system numbers:

1. **Causal ablation** — does the receiver's output depend on the channel? (`Δ = acc_on − acc_off`)
2. **Decodability** — do the channel contents depend on the question? (latent→text retrieval / cross-question cosine)
3. **Attention utilization** — does the receiver attend to the channel positions?

`LCU/lcu.py` is the model-agnostic core (the three probe scores plus the
inert / fragile / useful verdict) and runs on its own; `LCU/README.md` maps each
probe to its per-system implementation. The four systems below provide the
instrumentation that produces the scores `lcu.py` consumes.

## Audited systems

We audit four latent channels spanning the taxonomy. Each lives in its
own folder and is a fork of the corresponding upstream project plus the audit
hooks we added.

| System | Channel type | Folder | Upstream license |
|---|---|---|---|
| **LatentMAS** (Zou et al., 2025) | training-free KV-cache handoff | `LatentMAS/` (+ root-level probes) | Apache-2.0 |
| **SDE** (state-delta) | training-free hidden-state-delta | `SDE/` | Apache-2.0 |
| **Cipher** (Pham et al., 2024) | training-free embedding debate | `Cipher/` | no upstream license — our probe only |
| **C2C** (cache-to-cache, "rosetta") | trained cache fusion | `C2C/` | Apache-2.0 |

Model weights, datasets, and run outputs are **not** included; each system pulls
its models/datasets from the Hugging Face Hub (or the upstream repo). See `NOTICE`
for the boundary between upstream and added code.

## Installation

```bash
conda create -n latentmas python=3.10 -y && conda activate latentmas
pip install -r requirements.txt      # torch 2.6.0, transformers 4.57.3, ...
```

C2C and SDE have their own upstream `requirements.txt` / `environment.yml`; the
Cipher probe runs inside a clone of the upstream Cipher repo (see `Cipher/README.md`).

---

## 1. LatentMAS (primary)

The main runner and the three LCU probes. Scripts under `LatentMAS/` import
siblings (`from models import ...`) and are run **from inside `LatentMAS/`**;
root-level probes reach into the package via `sys.path.insert(0,"LatentMAS")`
and are run **from the repository root**.

```
LatentMAS/run.py            # baseline / text_mas / latent_mas (+ --ablate_channel / --shuffle_channel)
LatentMAS/exp_a_majk.py     # equal-compute control (self-consistency maj@K)
LatentMAS/e2_decode*.py     # Probe 2: decodability          LatentMAS/e3_attention*.py : Probe 3: attention
LatentMAS/e4_crossmodel_probe.py, ac_*.py                    # cross-model transfer
shuffle_ctrl.py, kv_probe.py, lex_sem.py, attn_probe.py, diag_rep.py, ds_perstep.py   # root-level probes
gen_tab1.py, mk_eff.py      # regenerate the accuracy / efficiency tables
scripts/authorcfg_*.sh      # multi-GPU driver scripts (one job per GPU)
```

Main accuracy table (base / text-MAS / latent-MAS):

```bash
cd LatentMAS
python run.py --method baseline   --model_name Qwen/Qwen3-14B --task gpqa --max_new_tokens 8000 --generate_bs 4 --seed 1
python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --max_new_tokens 8000 --generate_bs 1 --seed 1
python run.py --method text_mas   --model_name Qwen/Qwen3-14B --task gpqa --prompt sequential --max_new_tokens 8000 --generate_bs 2 --seed 1
```

Equal-compute control, and LCU Probe 1 (causal ablation) via runner flags:

```bash
python exp_a_majk.py --model_name Qwen/Qwen3-14B --task medqa --K 4 --max_samples 300 --max_new_tokens 4096 --generate_bs 1 --seed 1
python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --ablate_channel    # acc_off
python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --shuffle_channel   # shuffle control
```

Probes 2 and 3 (config constants are at the top of each script):

```bash
cd LatentMAS && python e2_decode.py && python e3_attention.py     # decodability / attention
python lex_sem.py && python attn_probe.py                          # (from repo root)
```

Tasks: `gsm8k, aime2024, gpqa, arc_challenge, medqa, mbppplus, humanevalplus`;
seeds `{1,2,3}` are averaged. Full sweeps: `scripts/authorcfg_{baseline,latent,text,ablate,eff}.sh <gpu>`.

## 2. SDE (state-delta)

Fork of the upstream state-delta encoding repo (`SDE/`, Apache-2.0), with our
LCU probe and the channel-utility sweep.

```bash
cd SDE
python sde_lcu_probe.py                 # decodability + attention on the state-delta channel
bash scripts/sde_sweep.sh <gpu>         # 12 GSM8K/MMLU fields x {sde, sde-ablate} x 5 reps
bash sde_audit.sh                       # audit / ablation drivers (see also sde_mmlu*.sh, sde_ablate.sh)
```

The ablation is a truthy `SDE_ABLATE` env check inside
`SDE/src/models/agents/sde_agent.py`; normal runs must not set it.

## 3. Cipher (embedding debate)

Upstream Cipher ships no license, so only our probe is included. See
`Cipher/README.md` — clone the upstream Cipher repo, drop in `cipher_lcu_probe.py`
and `config.yml`, then `python cipher_lcu_probe.py`.

## 4. C2C (cache-to-cache / rosetta)

Fork of the upstream cache-fusion repo (`C2C/`, Apache-2.0, package `rosetta`),
with our audit configs and helpers. Trained fuser checkpoints are **not** shipped;
they are the official `nics-efc/C2C_Fuser` weights on the Hugging Face Hub. In the
`C2C/audit_cfg/*.yaml` files, set `checkpoints_dir` to your downloaded snapshot
(the shipped configs use a `/path/to/hf_cache/...` placeholder). Run the audit via
the upstream harness (`C2C/README.md`, `C2C/bash/`, `C2C/script/`); our additions
are `audit_cfg/`, `patch_think.py`, and `mk_random_proj.py` (the random-projection
fuser baseline).

---

## Hardware and environment

Experiments were run on NVIDIA RTX 4090 D GPUs (48 GB) under Ubuntu 22.04 with
Python 3.10, PyTorch 2.6.0 (CUDA 12.4), and Hugging Face Transformers 4.57.3.
All reported cells are the mean ± std over three seeds; generation uses nucleus
sampling (temperature 0.6, top-p 0.95). Per-task batch size is set by memory
feasibility; all diagnostic probes use batch size 1.

## License

Each system retains its upstream `LICENSE` (Apache-2.0 for LatentMAS, SDE, and
C2C). Our added diagnostic code is released under Apache-2.0. See `NOTICE`.
