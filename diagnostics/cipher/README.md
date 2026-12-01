# Cipher audit (LCU probe)

Cipher (Pham et al., 2024) is the embedding-level debate system audited in the
paper: each debater emits a sequence of probability-weighted expectations over
the vocabulary embeddings — continuous "ciphered" vectors that replace sampled
tokens — and these are exchanged between agents.

Unlike the other three systems, the upstream Cipher repository does **not** ship
a license file, so we do not redistribute its source here. This folder contains
only the code **we** added for the audit:

```
diagnostics/cipher/
├── cipher_lcu_probe.py   # LCU probe: decodability + attention on the Cipher channel
└── config.yml            # debate configuration used for the probed runs
```

## How to run

1. Clone the upstream Cipher repository (see the paper's citation for Cipher /
   the multi-agent embedding-debate system) and install its requirements.
2. Copy `cipher_lcu_probe.py` and `config.yml` into the **root** of that clone
   (the probe expects `models/agent.py` and `models/utils.py` next to it and
   resolves its own directory at runtime).
3. Run:

   ```bash
   python cipher_lcu_probe.py
   ```

   It reports the decodability similarity and the receiver's attention share on
   the channel positions, and appends them to `cipher_probe_results.txt`.

The probe hooks into `models/agent.py::generate_output_embs(...)["emb"]`, the
continuous message a debater emits (see the header of `cipher_lcu_probe.py` for
the exact tensor path).

Our added code is released under Apache-2.0 (see the repository-level `NOTICE`).
