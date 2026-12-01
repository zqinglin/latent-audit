# Latent Channel Utility

LCU is the model-independent core of the audit. It computes probe scores and applies the submitted decision rule. The numerical helpers use NumPy; the built-in verdict examples need no model dependencies.

From the repository root:

```bash
python LCU/lcu.py
```

```python
from LCU import LCUScores, verdict

scores = LCUScores(delta=0.00, sim=0.98, attn=0.011, uniform=0.012)
label = verdict(scores)
```

## Scores and API

| Function | Purpose |
|---|---|
| `causal_ablation(acc_on, acc_off)` | Accuracy difference |
| `decodability(Z)` | Mean cross-question cosine similarity |
| `attention_share(alpha, channel_positions)` | Attention mass on channel positions |
| `uniform_share(num_channel_positions, context_length)` | Uniform attention reference |
| `verdict(scores, eps=0.02, tau=0.90)` | Submitted inert / fragile / useful decision rule |
| `lcu(...)` | Calculate scores and return the verdict |

`LCUScores` stores `delta`, `sim`, `attn`, `uniform`, and `sign_flips`. Pass `sign_flips` from comparisons across tasks or scales. The implementation in [lcu.py](lcu.py) retains the research decision rule; individual scores provide the underlying diagnostic evidence.

## From models to scores

Model-specific probes live in [diagnostics/](../diagnostics/README.md). Channel interventions are implemented in the corresponding [systems/](../systems/README.md). See the [reproduction guide](../docs/reproduction.md) for commands and environments.
