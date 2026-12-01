# Channel diagnostics

This directory collects instrumentation separately from the [LCU core](../LCU/README.md) and the audited [systems](../systems/README.md).

| Directory | Contents |
|---|---|
| [latentmas/](latentmas/) | KV readouts, retrieval, attention, shuffle controls, and cross-model probes |
| [sde/](sde/) | State-delta readout and attention probe |
| [cipher/](cipher/) | Embedding-debate probe and configuration for an upstream Cipher checkout |
| [exploratory/](exploratory/) | Auxiliary investigations retained from the research code |

## LatentMAS entry points

| Purpose | Scripts |
|---|---|
| Decodability | `e2_decode.py`, `e2_decode_ds.py`, `e2_decode_s40.py`, `e2_decode_ds_s40.py` |
| Retrieval and representations | `lex_sem.py`, `kv_probe.py`, `diag_rep.py` |
| Attention | `e3_attention.py`, `e3_attention_matched.py`, `e3_attention_control.py`, `e3_attention_perhead.py`, `e3_attention_multi.py`, `attn_probe.py` |
| Model/step variants and heatmaps | `e3_attn_*.py` |
| Shuffle and transfer | `shuffle_ctrl.py`, `e4_crossmodel_probe.py`, `ac_run.py`, `ac_xmodel.py`, `ac_e2_decode.py`, `ds_perstep.py` |

Run from the repository root, for example:

```bash
python diagnostics/latentmas/e2_decode.py
python diagnostics/latentmas/e3_attention_matched.py
python diagnostics/latentmas/lex_sem.py
python diagnostics/sde/sde_lcu_probe.py
```

Inspect constants near the top of each script for model IDs, cached resources, sample counts, and latent steps. Some research probes expect models to be cached locally. LatentMAS probes originally located inside that system keep its working directory; the former root probes keep the repository root for their relative outputs.

The Cipher probe is copied into the upstream project before execution. Follow [its setup instructions](cipher/README.md). Full evaluation commands are in [Reproduction](../docs/reproduction.md).
