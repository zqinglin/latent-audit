# Audited systems

| System | Communication | Implementation |
|---|---|---|
| LatentMAS | Training-free KV handoff | [README](LatentMAS/README.md) |
| SDE | Training-free state-delta exchange | [README](SDE/README.md) |
| Cipher | Embedding debate | [Setup](Cipher/README.md) |
| C2C | Trained cache fusion | [README](C2C/README.md) |

The LatentMAS, SDE, and C2C folders retain their upstream structures and licenses. Cipher source is obtained separately; our instrumentation is under [diagnostics/cipher](../diagnostics/cipher/README.md).

Use the repository's [reproduction guide](../docs/reproduction.md) for audit commands. Upstream READMEs describe the original projects. Our score aggregation lives in [LCU](../LCU/README.md), with standalone measurement scripts in [diagnostics](../diagnostics/README.md).
