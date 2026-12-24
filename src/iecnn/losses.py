"""Losses and credit assignment for IECNN v0 (docs/learning.md)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from .attn_blocks import (
    chain_attn_next_logits,
    chain_attn_teacher_and_prefix_logits,
    chain_attn_teacher_logits,
)


def skill_quality(ce: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Bounded quality in [0,1]: fraction of uniform CE removed by the claim.

    Uniform CE is ``log(V)``; lower CE is better. This stays O(1) for large
    vocabularies so confidence and bid targets do not collapse toward 1/V.
    """
    log_v = max(math.log(max(2, int(vocab_size))), 1e-6)
    return (1.0 - ce / log_v).clamp(0.0, 1.0)


def chain_recurrence_init(joint: dict[str, Any]) -> torch.Tensor | None:
    """Initial causal readout state per dot from prefix context [N,B,R]."""
    if not joint.get("chain_recurrent", False):
        return None
    prefix = joint["chain_prefix"]          # [N,B,prefix_dim]
    ctx = joint["chain_ctx"]                # [N,R,prefix_dim]
    return torch.tanh(torch.einsum("nbd,nrd->nbr", prefix, ctx))


def chain_recurrence_step(
    joint: dict[str, Any],
    state: torch.Tensor,
    prev_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume previous target tokens ``[B]`` and return state + residual logits.

    All dot axes stay explicit (``N`` first) so a batch dimension ``B != N``
    broadcasts safely. The boundary uses only already-observed previous tokens
    (causal chain conditioning), so no future target enters any spot factor.
    """
    E = joint["chain_e"]                    # [N,V,e]
    prev_emb = E[:, prev_tokens.long(), :]  # [N,B,e]
    A, Bmat, C = joint["chain_A"], joint["chain_B"], joint["chain_C"]
    pre = (
        torch.einsum("nbr,nrs->nbs", state, A)
        + torch.einsum("nbe,nes->nbs", prev_emb, Bmat)
        + joint["chain_b"].unsqueeze(1)
    )
    state = torch.tanh(pre)
    q = torch.einsum("nbr,nre->nbe", state, C)
    residual = torch.einsum("nbe,nve->nbv", q, E).mean(dim=0)  # [B,V]
    return state, residual


def block_argmax(outputs: dict[str, Any]) -> torch.Tensor:
    """Greedy most-likely token block [B,K] under the model's output law.

    Factorized mode uses per-spot argmax. ``chain`` sequentially conditions on
    its own earlier greedy tokens.
    """
    final_beliefs = outputs["final_beliefs"]
    pred = final_beliefs.argmax(dim=-1)
    joint = outputs.get("joint")
    if joint is None or joint.get("mode") != "chain":
        return pred
    U = joint["unary_logp"] + joint.get("dfm_unary_res", 0.0)  # [B,K,V]
    E = joint["e_pair"]      # [V,e]
    P = joint.get("pair_maps")
    chain_lags = int(P.shape[1]) if P is not None else 0
    rec_state = chain_recurrence_init(joint)
    prefix_step = bool(joint.get("chain_prefix_step", False))
    attn_on = bool(joint.get("attn_chain", False))
    attn_gate = joint.get("attn_gate")
    preds: list[torch.Tensor] = []
    for s in range(U.shape[1]):
        logits = U[:, s, :].clone()
        if rec_state is not None:
            if s == 0:
                if prefix_step:
                    rec_state, rec = chain_recurrence_step(
                        joint, rec_state, joint["chain_last_prefix"]
                    )
                    logits = logits + rec
            else:
                rec_state, rec = chain_recurrence_step(
                    joint, rec_state, preds[s - 1]
                )
                logits = logits + rec
        if P is not None:
            for lag in range(1, min(chain_lags, s) + 1):
                left = torch.einsum(
                    "be,er->br", E[preds[s - lag]], P[s - 1, lag - 1]
                )
                logits = logits + torch.einsum("br,vr->bv", left, E)
        if attn_on:
            prev = torch.stack(preds, dim=1) if preds else None
            res = chain_attn_next_logits(joint, prev)
            if attn_gate is not None:
                res = res * attn_gate
            logits = logits + res
        preds.append(logits.argmax(dim=-1))
    return torch.stack(preds, dim=1)


def _chain_spot_logprob(
    joint: dict[str, Any],
    tgt: torch.Tensor,
    attn_res: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-spot causal chain log probabilities [B,K] (sum = chain block logp)."""
    U = joint["unary_logp"] + joint.get("dfm_unary_res", 0.0)  # [B,K,V]
    _, K, _ = U.shape
    E = joint["e_pair"]      # [V,e]
    P = joint.get("pair_maps")
    chain_lags = int(P.shape[1]) if P is not None else 0
    rec_state = chain_recurrence_init(joint)
    prefix_step = bool(joint.get("chain_prefix_step", False))
    attn_on = bool(joint.get("attn_chain", False))
    if attn_res is None and attn_on:
        attn_res = chain_attn_teacher_logits(joint, tgt)
    attn_gate = joint.get("attn_gate")
    if attn_res is not None and attn_gate is not None:
        attn_res = attn_res * attn_gate
    logits0 = U[:, 0, :] if attn_res is None else U[:, 0, :] + attn_res[:, 0, :]
    if rec_state is not None and prefix_step:
        rec_state, rec0 = chain_recurrence_step(
            joint, rec_state, joint["chain_last_prefix"]
        )
        logits0 = logits0 + rec0
    logps = [
        torch.log_softmax(logits0, dim=-1).gather(
            -1, tgt[:, 0:1]
        ).squeeze(-1)
    ]
    for s in range(1, K):
        logits = U[:, s, :] if attn_res is None else U[:, s, :] + attn_res[:, s, :]
        if rec_state is not None:
            # Causal recurrent residual conditioned on y_{s-1} and prefix.
            rec_state, rec = chain_recurrence_step(
                joint, rec_state, tgt[:, s - 1]
            )
            logits = logits + rec
        if P is not None:
            for lag in range(1, min(chain_lags, s) + 1):
                # Pair row = E[y_{s-lag}] @ P[s-1, lag-1] @ E^T.
                left = torch.einsum(
                    "be,er->br", E[tgt[:, s - lag]], P[s - 1, lag - 1]
                )
                logits = logits + torch.einsum("br,vr->bv", left, E)
        logps.append(
            logits.gather(-1, tgt[:, s:s + 1]).squeeze(-1)
            - torch.logsumexp(logits, dim=-1)
        )
    return torch.stack(logps, dim=1)


def block_logprob(
    outputs: dict[str, Any],
    targets: torch.Tensor,
    attn_res: torch.Tensor | None = None,
) -> torch.Tensor:
    """Log probability of each target block [B] under the model's block law.

    Targets are used only to evaluate already-computed factors; they never
    enter ``forward``. Factorized mode is the product of final spot beliefs.
    ``joint_mode="chain"`` evaluates the normalized causal chain conditionals
    from prefix-only factors in ``outputs["joint"]``.
    """
    final_beliefs = outputs["final_beliefs"]
    B, K, V = final_beliefs.shape
    if targets.shape != (B, K):
        raise ValueError(f"targets must have shape ({B}, {K})")
    tgt = targets.long()
    joint = outputs.get("joint")
    if joint is not None and joint.get("mode") == "chain":
        return _chain_spot_logprob(joint, tgt, attn_res=attn_res).sum(dim=-1)
    p_true = final_beliefs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    return torch.log(p_true).sum(dim=-1)


def block_spot_logprob(outputs: dict[str, Any], targets: torch.Tensor) -> torch.Tensor:
    """Per-spot log probabilities [B,K] whose sum over spots is block_logprob.

    Factorized and chain laws decompose exactly per spot.
    """
    final_beliefs = outputs["final_beliefs"]
    B, K, _ = final_beliefs.shape
    if targets.shape != (B, K):
        raise ValueError(f"targets must have shape ({B}, {K})")
    tgt = targets.long()
    joint = outputs.get("joint")
    if joint is not None and joint.get("mode") == "chain":
        return _chain_spot_logprob(joint, tgt)
    p_true = final_beliefs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    return torch.log(p_true)


@dataclass
class LossWeights:
    claim: float = 1.0
    conf: float = 0.2
    bid: float = 0.2
    cost: float = 0.01
    bid_tau: float = 0.25
    # Unconstrained experiment only: dense causal LM auxiliary weight on the
    # shared chain-attention stream over shifted known prefix tokens.
    # Zero keeps the documented loss exactly; forward never sees this.
    aux_prefix: float = 0.0


def iecnn_loss(
    outputs: dict[str, Any],
    targets: torch.Tensor,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute total loss and detached component tensors (sync-free on device).

    outputs: model forward dict; targets: LongTensor [B,K].
    Truth is used only here, never in forward.
    """
    w = weights or LossWeights()
    final_beliefs = outputs["final_beliefs"]  # [B,K,V]
    histories = outputs["histories"]
    B, K, V = final_beliefs.shape
    if targets.shape != (B, K):
        raise ValueError(f"targets must have shape ({B}, {K})")
    tgt = targets.long()
    eps = 1e-12

    # Dense causal LM auxiliary loss on the shared chain-attention stream.
    # Uses only the known shifted prefix tokens as supervision and shares one
    # transformer pass with the target residuals; zero weight leaves the
    # documented loss and all existing runs bit-identical.
    joint = outputs.get("joint")
    aux_prefix = float(w.aux_prefix)
    aux_loss = None
    attn_res = None
    if aux_prefix > 0.0 and joint is not None and joint.get("attn_chain", False):
        attn_res, aux_logits, aux_tgt, aux_valid = (
            chain_attn_teacher_and_prefix_logits(joint, tgt)
        )
        gate = joint.get("attn_gate")
        if gate is not None:
            attn_res = attn_res * gate
        aux_ce = F.cross_entropy(
            aux_logits.reshape(-1, aux_logits.shape[-1]),
            aux_tgt.reshape(-1),
            reduction="none",
        ).reshape(aux_tgt.shape)
        aux_mask = aux_valid.to(aux_ce.dtype)
        aux_loss = (aux_ce * aux_mask).sum() / aux_mask.sum().clamp(min=1.0)

    # Final block negative log-likelihood per spot (nats): mean over batch and
    # K spots of the joint block log probability (product in factorized mode,
    # normalized causal chain in chain mode).
    log_prob = block_logprob(outputs, targets, attn_res=attn_res)
    L_block = (-log_prob / float(K)).mean()

    R = len(histories)
    if R == 0:
        zero = final_beliefs.sum() * 0.0
        total = L_block if aux_loss is None else L_block + aux_prefix * aux_loss
        return total, {
            "block": L_block.detach(), "claim": zero, "conf": zero,
            "bid": zero, "cost": zero,
            "aux": (aux_loss.detach() if aux_loss is not None else zero),
            "total": total.detach(),
        }

    # Stack per-round quantities: [R,B,N,K,...]
    q = torch.stack([h["q"] for h in histories], dim=0)
    conf = torch.stack([h["conf"] for h in histories], dim=0)
    bid = torch.stack([h["bid"] for h in histories], dim=0)
    mask = torch.stack([h["write_mask"] for h in histories], dim=0)
    mask_st = torch.stack([h.get("write_mask_st", h["write_mask"]) for h in histories], dim=0)
    unresolved = torch.stack([h["unresolved"] for h in histories], dim=0)  # [R,B,K]
    N = q.shape[2]
    tgt_expand = tgt.view(1, B, 1, K, 1).expand(R, B, N, K, 1)
    q_true = q.gather(-1, tgt_expand).squeeze(-1).clamp_min(eps)  # [R,B,N,K]
    ce = -torch.log(q_true)

    # Per-dot claim CE: average over submitted claims within each dot, then dots.
    # Denominators use the detached hard write count; numerators use the
    # straight-through write mask so gradients reach selected bids as well.
    counts_dot = mask.sum(dim=(0, 3))  # [B,N]
    claim_sum = (mask_st * ce).sum(dim=(0, 3))  # [B,N]
    per_dot = claim_sum / counts_dot.clamp(min=1.0)
    L_claim = per_dot.mean()
    mask_b = unresolved.unsqueeze(2).expand_as(bid)

    # Confidence calibration toward detached normalized skill Q in [0,1].
    Q = skill_quality(ce.detach(), V)
    conf_err = (conf - Q) ** 2
    total_claims = mask.sum().clamp(min=1.0)
    L_conf = (mask_st * conf_err).sum() / total_claims

    # Comparative-advantage bid target (detached).
    if N > 1:
        peer_mean = (Q.sum(dim=2, keepdim=True) - Q) / float(N - 1)
    else:
        # Convention for the degenerate single-dot case: neutral peer skill 0.5.
        peer_mean = torch.full_like(Q, 0.5)
    advantage = Q - peer_mean
    target_bid = torch.sigmoid(advantage / max(w.bid_tau, 1e-6)).detach()
    L_bid = (((bid - target_bid) ** 2) * mask_b).sum() / mask_b.sum().clamp(min=1.0)

    # Write cost: average number of claims per dot per block across rounds.
    # Forward value equals the hard claim count; the straight-through mask
    # gives the cost term a gradient with respect to selected bids.
    L_cost = mask_st.sum() / float(B * N)

    total = (
        L_block
        + w.claim * L_claim
        + w.conf * L_conf
        + w.bid * L_bid
        + w.cost * L_cost
        + (aux_prefix * aux_loss if aux_loss is not None else 0.0)
    )
    # Detached tensors avoid a device sync on every training step; callers
    # convert them to floats only when logging.
    parts = {
        "block": L_block.detach(),
        "claim": L_claim.detach(),
        "conf": L_conf.detach(),
        "bid": L_bid.detach(),
        "cost": L_cost.detach(),
        "aux": (aux_loss.detach() if aux_loss is not None else L_block.sum() * 0.0),
        "total": total.detach(),
    }
    return total, parts
