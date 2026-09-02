# LCU — Latent Channel Utility

This folder is the front door to the paper's diagnostic. LCU asks, for any latent
agent-to-agent channel, whether the receiver's behaviour actually depends on what
the channel carries — an empirical proxy for the receiver-usable information
`I_V(Z -> A) = H_V(A) - H_V(A | Z)` (V-usable information; Xu et al., 2020).

## The core: `lcu.py`

`lcu.py` is the **model-agnostic** heart of Algorithm 1: the three probe-score
helpers and the verdict rule. It has no model dependencies (numpy is imported
lazily only for the array helpers), so the verdict logic can be imported, tested,
and cited on its own.

```python
from lcu import LCUScores, verdict

s = LCUScores(delta=0.00, sim=0.98, attn=0.011, uniform=0.012)   # a training-free handoff
print(verdict(s))            # -> "inert"
```

```bash
python lcu.py                # runs the self-test: reproduces inert / useful / fragile
```

The three probes and the verdict:

| Probe | Score | Meaning | Inert when |
|---|---|---|---|
| 1. Causal ablation | `Delta = acc_on - acc_off` | does the output depend on Z? | `\|Delta\| <= eps` |
| 2. Decodability | `sim = mean_{i!=j} cos(Z_i, Z_j)` | do contents depend on the question? | `sim >= tau` |
| 3. Attention utilization | `attn = sum_{p in P} a(p) / sum_p a(p)` | does the receiver read Z? | `attn <~ \|P\|/L` |

Verdict: **inert** if all three hold; **fragile** if `\|Delta\| > eps` and `sign(Delta)`
flips across tasks/scales; **useful** otherwise.

## Where each probe is instrumented, per system

`lcu.py` only decides. Producing the three scores requires reaching into each
channel's internals, so the instrumentation lives with each system:

| System | Probe 1 (ablation) | Probe 2 (decodability) | Probe 3 (attention) |
|---|---|---|---|
| **LatentMAS** | `../LatentMAS/run.py --ablate_channel / --shuffle_channel`, `../shuffle_ctrl.py` | `../LatentMAS/e2_decode*.py`, `../kv_probe.py`, `../lex_sem.py` | `../LatentMAS/e3_attention*.py`, `../attn_probe.py` |
| **SDE** | `SDE_ABLATE` env (`../SDE/src/models/agents/sde_agent.py`) | `../SDE/sde_lcu_probe.py` | `../SDE/sde_lcu_probe.py` |
| **Cipher** | — | `../Cipher/cipher_lcu_probe.py` | `../Cipher/cipher_lcu_probe.py` |
| **C2C** | `../C2C/audit_cfg/*_on.yaml` vs `*_abl.yaml` | — | — |

C2C is the **trained** channel — the paper's *fragile* contrast — so it is audited
through its on/off behaviour rather than the inert-channel decodability/attention
probes, which target *training-free* channels (LatentMAS, SDE, Cipher).

Each per-system probe prints the raw scores; feed them into `lcu.verdict(...)` (or
`lcu.lcu(...)`) to get the categorical verdict.

## `extra/` — exploratory diagnostics (not reported in the paper)

`extra/` holds three auxiliary probes kept for completeness: `probe_latent_norms.py`
(latent-vector norms), `probe_latent_output.py` (decoding latent states via a
`DynamicCache`), and `probe_method_vs_impl.py` (a method-vs-implementation check).
They are exploratory and are **not** part of the reported LCU results.

Our code here is released under Apache-2.0 (see the repository-level `NOTICE`).
