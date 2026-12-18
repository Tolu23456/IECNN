"""All loss terms (spec 06, section 2). Soft everything; label-free weighting."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def main_loss(final_log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """CE of the final pooled distribution. Inputs [B, T, V] and [B, T]."""
    return F.nll_loss(final_log_probs.reshape(-1, final_log_probs.size(-1)),
                      targets.reshape(-1))


def region_loss(region_log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sum of CE of each region's own consensus. [R, B, T, V] or [B, T, V]."""
    if region_log_probs.dim() == 3:
        region_log_probs = region_log_probs[None]
    return sum(
        F.nll_loss(rp.reshape(-1, rp.size(-1)), targets.reshape(-1))
        for rp in region_log_probs
    )


def boosted_dot_loss(dot_log_probs: torch.Tensor, final_log_probs: torch.Tensor,
                     targets: torch.Tensor, gamma_b: float) -> torch.Tensor:
    """Per-dot CE weighted by (1 - consensus prob of truth)^gamma_b, weight detached.

    dot_log_probs [B, T, N, V]; final_log_probs [B, T, V]; targets [B, T].
    This is the training-only way of rewarding dots that are right when the
    consensus is wrong (file 04, section 8).
    """
    with torch.no_grad():
        cons_prob = final_log_probs.exp().gather(-1, targets[..., None]).squeeze(-1)
        boost = (1.0 - cons_prob).clamp(min=0.0) ** gamma_b      # [B, T]
    dot_ce = -dot_log_probs.gather(-1, targets[..., None, None].expand(
        *targets.shape, dot_log_probs.size(-2), 1)).squeeze(-1)   # [B, T, N]
    weighted = dot_ce * boost[..., None]
    if not torch.isfinite(weighted).all():
        raise FloatingPointError("boosted_dot_loss produced non-finite values")
    return weighted.mean()


def decorrelation_penalty(dot_log_probs: torch.Tensor, final_log_probs: torch.Tensor,
                          targets: torch.Tensor) -> torch.Tensor:
    """Weighted pairwise error correlation, positive part, only where crowd wrong.

    Implements spec file 06 section 2.4: e_k = -log p_k(y), weights
    nu_t = 1 - b(y_t) (detached); rho_ij = weighted corr; penalty mean_i<j relu(rho_ij)
    computed within each region's population (dot axis N is the population).
    """
    with torch.no_grad():
        cons_prob = final_log_probs.exp().gather(-1, targets[..., None]).squeeze(-1)
        nu = (1.0 - cons_prob)                                   # [B, T]
    err = -dot_log_probs.gather(-1, targets[..., None, None].expand(
        *targets.shape, dot_log_probs.size(-2), 1)).squeeze(-1)   # [B, T, N]
    dots = dot_log_probs.size(-2)
    penalty = err.new_zeros(())
    denom = nu.sum()
    if denom.item() <= 0:
        return penalty
    mean_k = (err * nu[..., None]).sum(dim=(0, 1)) / denom       # [N]
    centered = err - mean_k                                      # [B, T, N]
    # pairwise weighted covariance: cov_ij = sum_t nu_t * centered_i * centered_j
    cov_ij = torch.einsum("btn,btm->nm", centered,
                          centered * nu[..., None]) / denom      # [N, N]
    var = cov_ij.diagonal().clamp(min=1e-12)
    std = var.sqrt()
    rho = cov_ij / (std[None, :] * std[:, None] + 1e-12)
    mask = torch.triu(torch.ones(dots, dots, device=rho.device), diagonal=1).bool()
    penalty = torch.relu(rho[mask]).mean()
    if not torch.isfinite(penalty):
        raise FloatingPointError("decorrelation_penalty produced non-finite values")
    return penalty


def confidence_loss(gamma: torch.Tensor, dot_log_probs: torch.Tensor,
                    targets: torch.Tensor) -> torch.Tensor:
    """BCE between sigmoid(gamma) and whether the dot's argmax was right.

    gamma [B, T, N]; dot_log_probs [B, T, N, V]; targets [B, T].
    """
    correct = (dot_log_probs.argmax(-1) == targets[..., None]).float()
    return F.binary_cross_entropy_with_logits(gamma, correct)


def weight_entropy_bonus(weights: torch.Tensor) -> torch.Tensor:
    """Negative mean entropy of weights (early-training anti-collapse).

    weights [..., N] sums to 1 on the last axis; returns mean over batch of
    H(w) — the caller applies the minus sign per schedule (L_w = -lambda * H).
    """
    ent = -(weights * (weights + 1e-12).log()).sum(dim=-1)
    return ent.mean()


def specialization_loss(states: torch.Tensor, weights: torch.Tensor,
                        balance: float = 0.25,
                        routing: float = 0.25) -> torch.Tensor:
    """Label-free pressure for independent, useful dot specialists.

    ``states`` is ``[B,T,N,D]`` and ``weights`` is ``[B,T,N]``.  The first
    term penalizes squared cosine similarity between different dots, so dots
    are encouraged to represent different evidence rather than merely learn
    different names for the same state.  The second term keeps the *mean*
    contribution of the dots balanced, preventing the diversity objective
    from being satisfied by permanently killing one dot.  The third term
    rewards position-to-position variation in the routing weights, allowing
    specialization to emerge as different dots become useful on different
    examples instead of assigning fixed semantic roles.

    This objective contains no target labels and does not prescribe grammar,
    punctuation, or any other human-defined role.
    """
    if states.dim() != 4 or weights.dim() != 3:
        raise ValueError("states must be [B,T,N,D] and weights [B,T,N]")
    n = states.shape[-2]
    if n < 2:
        return states.new_zeros(())

    z = F.normalize(states, dim=-1, eps=1e-6)
    gram = torch.einsum("btnd,btmd->btnm", z, z)
    off = ~torch.eye(n, dtype=torch.bool, device=states.device)
    orth = gram[..., off].square().mean()

    mean_w = weights.mean(dim=(0, 1))
    target = weights.new_full((n,), 1.0 / n)
    usage = (mean_w - target).square().mean()

    # Negative variance is a reward under minimization.  Normalize by the
    # maximum variance of a categorical distribution so this term is stable
    # across different dot counts.
    route_var = weights.var(dim=(0, 1), unbiased=False).mean()
    route_reward = -route_var / (1.0 / n)
    return orth + balance * usage + routing * route_reward


# ---------------------------------------------------------------------
# E6 consensus-v2 (Tolu, 2026-11-14): oracle-supervised consensus. The
# oracle (true next token) is free at training time — today it only
# reaches the dots INDIRECTLY through the pooled loss. These losses make
# it direct. They violate spec C2 ("all label-free") deliberately; that
# is the rung's recorded deviation.

def _position_weights(final_log_probs: torch.Tensor, targets: torch.Tensor,
                      outvote_weight: float) -> torch.Tensor:
    """[B, T] oversampling mask: outvoted positions (pooled argmax wrong)
    get `outvote_weight`x. The outvoted set (measured 80/255 on E1@512) is
    the training set for "trust was wrong here"."""
    with torch.no_grad():
        wrong = (final_log_probs.argmax(-1) != targets).float()
        return 1.0 + (outvote_weight - 1.0) * wrong


def oracle_dot_loss(dot_log_probs: torch.Tensor,
                    final_log_probs: torch.Tensor, targets: torch.Tensor,
                    outvote_weight: float = 3.0) -> torch.Tensor:
    """Per-dot CE toward the truth for EVERY dot, weight-independent.

    dot_log_probs [B, T, N, V]; final_log_probs [B, T, V]; targets [B, T].
    The muted-dot fix: a dot at consensus weight ~1e-4 receives essentially
    zero gradient through pooling, so a wrongly-muted dot is locked out of
    the classroom (measured: dots 1/6 at w~0.0001, yet dot 1 was right
    15/255 times). This loss gives every dot its own line to the teacher
    regardless of its weight. Outvoted positions are oversampled.
    """
    pos_w = _position_weights(final_log_probs, targets, outvote_weight)
    ce = -dot_log_probs.gather(-1, targets[..., None, None].expand(
        *targets.shape, dot_log_probs.size(-2), 1)).squeeze(-1)   # [B, T, N]
    weighted = ce * pos_w[..., None]
    if not torch.isfinite(weighted).all():
        raise FloatingPointError("oracle_dot_loss produced non-finite values")
    return weighted.sum() / (pos_w.sum() * dot_log_probs.size(-2))


def verifier_truth_target(dot_log_probs: torch.Tensor, targets: torch.Tensor,
                          span: int | None = None) -> torch.Tensor:
    """Soft oracle target per dot: 1.0 at truth-rank 1, decaying to 0 at
    rank `span`+1 (span = V/8 by default). Rank-based, so positions where
    NO dot is exactly right still give calibrated signal (a dot with truth
    at rank 3 is 'warmer' than one at rank 900) instead of teaching garbage.
    """
    log_truth = dot_log_probs.gather(
        -1, targets[..., None, None].expand(
            *targets.shape, dot_log_probs.size(-2), 1)).squeeze(-1)  # [B,T,N]
    with torch.no_grad():
        rank = (dot_log_probs.detach() > log_truth.unsqueeze(-1)).sum(-1) + 1
        if span is None:
            span = max(1, dot_log_probs.size(-1) // 8)
        return (1.0 - (rank - 1).float() / span).clamp(0.0, 1.0)


def verifier_loss(verifier_scores: torch.Tensor, dot_log_probs: torch.Tensor,
                  final_log_probs: torch.Tensor, targets: torch.Tensor,
                  outvote_weight: float = 3.0) -> torch.Tensor:
    """BCE(verifier score, oracle truth-rank target), outvoted-oversampled.

    verifier_scores [B, T, N] (raw head output); rest as oracle_dot_loss.
    Trains the head on the RAW score (scaling for pooling happens elsewhere,
    so the head's ranking is what the BCE shapes).
    """
    pos_w = _position_weights(final_log_probs, targets, outvote_weight)
    with torch.no_grad():
        tgt = verifier_truth_target(dot_log_probs, targets)
    bce = F.binary_cross_entropy_with_logits(verifier_scores, tgt,
                                             reduction="none")   # [B, T, N]
    return bce.sum() / (pos_w.sum() * verifier_scores.size(-1))
