<div align="center">

# Lossless but Meaningless
### A Diagnostic for Latent Communication in Multi-Agent LLMs

**AAAI 2027**

Qinglin Zeng<sup>1</sup> · Jusheng Zhang<sup>1</sup> · Luozhang Xu<sup>1</sup> · Jiangqi Huang<sup>2</sup><br>
Ningyuan Liu<sup>1</sup> · Jin Jiang<sup>3</sup> · Keze Wang<sup>1,*</sup> · Wenhao Wang<sup>4,*</sup>

<sup>1</sup> School of Computer Science and Engineering, Sun Yat-sen University<br>
<sup>2</sup> School of Artificial Intelligence, Sun Yat-sen University<br>
<sup>3</sup> College of Information Technology, United Arab Emirates University<br>
<sup>4</sup> Vast Intelligence Lab

<sup>*</sup> Corresponding authors: [kezewang@gmail.com](mailto:kezewang@gmail.com) · [wangwenhao@vastilab.com](mailto:wangwenhao@vastilab.com)

[LCU Core](LCU/README.md) · [Diagnostics](diagnostics/README.md) · [Reproduction](docs/reproduction.md)

</div>

![Latent communication: preserving representations and making them useful are different questions.](assets/teaser.png)

**Passing internal states is not the same as passing useful information.**

LLM agents can exchange hidden states, KV caches, and embeddings instead of text. This preserves rich internal representations and opens a path to efficient collaboration. But what does the receiving agent actually gain from the message?

We study this question through **Latent Channel Utility (LCU)**, a diagnostic that connects channel interventions with representation readouts and attention analysis. Our audit covers LatentMAS, SDE, Cipher, and C2C across reasoning, knowledge, and code tasks.

## LCU: look inside the communication channel

| Diagnostic | Question | Measurement |
|---|---|---|
| **Channel ablation** | Does the message improve task performance? | Accuracy with and without the channel |
| **Decodability** | What can we recover from the transmitted representation? | Fixed readouts, similarity, and retrieval |
| **Attention utilization** | How does the receiver attend to the channel? | Attention on channel positions and matched controls |

The model-independent implementation lives in **[LCU/](LCU/README.md)**. Model-specific instrumentation is organized separately in **[diagnostics/](diagnostics/README.md)**.

## What the audit reveals

- **Preservation and utility are different.** A transmitted representation can retain content without producing a reliable improvement in the receiver's answers.
- **The baseline matters.** Single-agent reasoning and additional independent sampling help distinguish communication gains from the benefits of a stronger inference setup.
- **Learned communication is task dependent.** The tested C2C configurations show both gains and losses across tasks and model pairs.
- **Efficiency has more than one measure.** Generated tokens, latency, and FLOPs capture different costs of a collaborative workflow.

![Compute cost and task accuracy across models and benchmarks.](assets/efficiency.png)

## Start with LCU

Run the core's illustrative examples without downloading a model:

```bash
git clone https://github.com/zqinglin/latent-audit.git
cd latent-audit
python LCU/lcu.py
```

Use the score container directly:

```python
from LCU import LCUScores, verdict

scores = LCUScores(delta=0.00, sim=0.98, attn=0.011, uniform=0.012)
print(verdict(scores))
```

For model evaluation, environments, and experiment commands, see the **[reproduction guide](docs/reproduction.md)**.

## Repository map

```text
LCU/                  Core scores and decision rule
diagnostics/          LatentMAS, SDE, Cipher, and exploratory probes
systems/              Audited method implementations and configurations
experiments/          Self-consistency, sweep drivers, and result analysis
docs/                 Reproduction guide
assets/               Paper figures
```

## Paper

**Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs**  
Accepted at AAAI 2027.

## Acknowledgments and license

This audit builds on LatentMAS, SDE, Cipher, and C2C. Upstream implementations retain their licenses and attribution. Our diagnostic code is released under Apache-2.0. See [NOTICE](NOTICE), [LICENSE](LICENSE), and the individual project READMEs under [systems/](systems/README.md).
