"""
Latent Channel Utility (LCU): the abstract core of the diagnostic.

This module is the model-agnostic heart of Algorithm 1 in the paper. The
per-system probes (see ../LatentMAS, ../SDE, ../Cipher, ../C2C) instrument one
concrete latent channel to produce three scalar scores; this module computes
those scores from raw quantities and turns them into a verdict. It has no model
dependencies -- only numpy -- so it can be imported, tested, and cited on its own.

Framework
---------
A channel helps a receiver only if it carries *receiver-usable* information

    I_V(Z -> A) = H_V(A) - H_V(A | Z)        (V-usable information; Xu et al., 2020)

Shannon-losslessness of Z does not imply I_V > 0: a message can be perfectly
lossless yet undecipherable to an untrained receiver. The three probes are
empirical proxies for the pieces of I_V:

    Probe 1  causal ablation   Delta = acc_on - acc_off            (does the output depend on Z?)
    Probe 2  decodability      sim   = mean_{i!=j} cos(Z_i, Z_j)   (do contents depend on the question?)
    Probe 3  attention share   attn  = sum_{p in P} a(p) / sum_p a(p)   (does the receiver read Z?)

Verdict (Algorithm 1)
---------------------
    inert    if |Delta| <= eps  and  sim >= tau  and  attn <~ |P|/L
                                   (placeholder contents, unread, no causal effect)
    fragile  if |Delta| >  eps  and  sign(Delta) flips across tasks/scales
    useful   if Delta > eps without sign flips
    harmful  if Delta < -eps without sign flips
    inconclusive otherwise
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

# numpy is imported lazily inside the array helpers, so the verdict core
# (Algorithm 1) can be imported and run with no third-party dependencies.

# --------------------------------------------------------------------------- #
# Probe score helpers (model-agnostic)                                        #
# --------------------------------------------------------------------------- #
def causal_ablation(acc_on: float, acc_off: float) -> float:
    """Probe 1. Delta = acc_on - acc_off.

    acc_on / acc_off are the receiver's accuracies with the channel present and
    removed (the shuffle control replaces Z_i by another question's Z_{j!=i}).
    |Delta| ~ 0 means the receiver's output does not depend on what Z carries.
    """
    return float(acc_on) - float(acc_off)


def decodability(Z: np.ndarray) -> float:
    """Probe 2. Mean off-diagonal cosine among the channel messages.

    Z is an (n, d) array whose rows are the latent messages for n different
    questions (each read out through the model's unembedding, then stacked).
    Returns mean_{i!=j} cos(Z_i, Z_j). sim -> 1 means the messages are nearly
    identical from one question to the next, so they cannot carry
    question-specific information (the channel is undecipherable / a placeholder).
    """
    import numpy as np

    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 2:
        raise ValueError("Z must be (n, d) with n >= 2 messages")
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    sim = Zn @ Zn.T
    n = sim.shape[0]
    off_diagonal = sim[~np.eye(n, dtype=bool)]
    return float(off_diagonal.mean())


def attention_share(alpha: Sequence[float], channel_positions: Iterable[int]) -> float:
    """Probe 3. Fraction of the receiver's attention mass on the channel slots P.

    alpha is the receiver's attention weight over the full length-L context
    (summed/averaged over heads and query positions as desired before calling).
    Compare the result against uniform_share(|P|, L): attn <~ |P|/L means the
    receiver attends to the channel no more than it would by chance.
    """
    import numpy as np

    alpha = np.asarray(alpha, dtype=np.float64)
    P = list(channel_positions)
    total = float(alpha.sum())
    return float(alpha[P].sum() / (total + 1e-12))


def uniform_share(num_channel_positions: int, context_length: int) -> float:
    """|P| / L: the attention share the channel would get under uniform attention."""
    return float(num_channel_positions) / float(context_length)


# --------------------------------------------------------------------------- #
# Scores container + verdict                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class LCUScores:
    """The three probe scores for one channel, plus what the verdict needs."""

    delta: float                 # Probe 1: acc_on - acc_off
    sim: float                   # Probe 2: mean off-diagonal cosine
    attn: float                  # Probe 3: attention share on the channel slots
    uniform: float               # |P| / L baseline for Probe 3
    sign_flips: bool = False     # does sign(delta) flip across tasks/scales? (fragile branch)


def verdict(
    scores: LCUScores,
    eps: float = 0.02,
    tau: float = 0.90,
    attn_margin: float = 1.0,
) -> str:
    """Verdict: 'inert', 'fragile', 'useful', 'harmful', or 'inconclusive'.

    Parameters
    ----------
    eps : |Delta| tolerance below which the causal effect is treated as null.
    tau : decodability threshold; sim >= tau means the contents are
          question-independent (a placeholder).
    attn_margin : multiplier on the uniform baseline; attn <= attn_margin * uniform
          counts as "not attended".
    """
    is_inert = (
        abs(scores.delta) <= eps
        and scores.sim >= tau
        and scores.attn <= attn_margin * scores.uniform
    )
    if is_inert:
        return "inert"
    if abs(scores.delta) > eps and scores.sign_flips:
        return "fragile"
    if scores.delta > eps:
        return "useful"
    if scores.delta < -eps:
        return "harmful"
    return "inconclusive"


def lcu(
    acc_on: float,
    acc_off: float,
    Z: np.ndarray,
    alpha: Sequence[float],
    channel_positions: Sequence[int],
    context_length: int,
    sign_flips: bool = False,
    eps: float = 0.02,
    tau: float = 0.90,
    attn_margin: float = 1.0,
):
    """End-to-end convenience wrapper: raw quantities -> (scores, verdict)."""
    scores = LCUScores(
        delta=causal_ablation(acc_on, acc_off),
        sim=decodability(Z),
        attn=attention_share(alpha, channel_positions),
        uniform=uniform_share(len(channel_positions), context_length),
        sign_flips=sign_flips,
    )
    return scores, verdict(scores, eps=eps, tau=tau, attn_margin=attn_margin)


# --------------------------------------------------------------------------- #
# Self-test: reproduce the paper's verdicts from reported numbers             #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Training-free latent handoff (e.g. LatentMAS on Qwen3-14B): near-null causal
    # effect, cross-question cosine ~0.98, attention at the uniform level -> INERT.
    inert = LCUScores(delta=0.00, sim=0.98, attn=0.011, uniform=0.012)
    # A text handoff on the same pipeline: ablation drops accuracy sharply -> USEFUL.
    useful = LCUScores(delta=0.30, sim=0.40, attn=0.20, uniform=0.012)
    # A trained channel whose sign(Delta) flips across tasks/scales -> FRAGILE.
    fragile = LCUScores(delta=0.06, sim=0.55, attn=0.15, uniform=0.012, sign_flips=True)

    harmful = LCUScores(delta=-0.50, sim=0.55, attn=0.15, uniform=0.012)
    inconclusive = LCUScores(delta=0.00, sim=0.59, attn=0.01, uniform=0.03)

    for name, s in [("latent handoff", inert), ("text handoff", useful),
                    ("trained fusion", fragile), ("harmful channel", harmful),
                    ("no gain", inconclusive)]:
        print(f"{name:16s} -> {verdict(s):8s}  (Delta={s.delta:+.2f}, sim={s.sim:.2f}, "
              f"attn={s.attn:.3f} vs uniform={s.uniform:.3f})")

    assert verdict(inert) == "inert"
    assert verdict(useful) == "useful"
    assert verdict(fragile) == "fragile"
    assert verdict(harmful) == "harmful"
    assert verdict(inconclusive) == "inconclusive"
    print("OK: all five verdict branches pass.")
