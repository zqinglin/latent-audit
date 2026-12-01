# Experiments

| Entry | Purpose |
|---|---|
| `self_consistency.py` | Independent sampling and majority-vote evaluation |
| `scripts/authorcfg_baseline.sh` | Single-agent sweep |
| `scripts/authorcfg_latent.sh` | LatentMAS sweep |
| `scripts/authorcfg_text.sh` | Text-MAS sweep |
| `scripts/authorcfg_ablate.sh` | Channel ablation sweep |
| `scripts/authorcfg_eff.sh` | Efficiency measurements |
| `scripts/majk_shard.sh` | Sharded majority-vote runs |
| `analysis/gen_tab1.py` | Historical accuracy-table formatting helper |
| `analysis/mk_eff.py` | Efficiency-table formatting helper |

Sweep drivers accept a GPU index and write their result files at the repository root. Adjust the Conda activation path and batch sizes for your machine. Analysis helpers consume the named result files in the repository root; `gen_tab1.py` retains the original manually supplied intermediate values.

See [Reproduction](../docs/reproduction.md) for complete commands.
