"""Losses and credit assignment for IECNN v0 (docs/learning.md)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch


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
    if joint.get("chain_ctx_every_step", False):
        # Constant prefix projection re-injected at every causal step.
        prefix = joint["chain_prefix"]              # [N,B,prefix_dim]
        ctx = joint["chain_ctx"]                    # [N,R,prefix_dim]
        pre = pre + torch.einsum("nbd,nrd->nbr", prefix, ctx)
    state = torch.tanh(pre)
    q = torch.einsum("nbr,nre->nbe", state, C)
    residual = torch.einsum("nbe,nve->nbv", q, E).mean(dim=0)  # [B,V]
    return state, residual


def block_argmax(outputs: dict[str, Any]) -> torch.Tensor:
    """Greedy most-likely token block [B,K] under the model's output law.

    Factorized mode uses per-spot argmax. ``chain`` sequentially conditions on
    its own earlier greedy tokens; ``mrf`` runs exact batched Viterbi.
    """
    final_beliefs = outputs["final_beliefs"]
    B, K, V = final_beliefs.shape
    pred = final_beliefs.argmax(dim=-1)
    joint = outputs.get("joint")
    if joint is None:
        return pred
    mode = joint.get("mode")
    U = joint.get("unary_logp")
    if mode == "chain" and U is not None:
        E = joint["e_pair"]          # [V,e] or per-dot [N,V,e]
        P = joint.get("pair_maps")
        per_dot = bool(joint.get("pair_per_dot", False))
        if P is None:
            chain_lags = 0
        elif per_dot:
            chain_lags = int(P.shape[2])
        else:
            chain_lags = int(P.shape[1]) if P.dim() == 4 else 1
        cond_c = joint.get("chain_cond_c")
        cond_b = joint.get("chain_cond_b")
        cond_feat = joint.get("chain_cond_feat")
        cond_e = joint.get("chain_e")
        cond_lags = int(cond_c.shape[2]) if cond_c is not None else 0
        rec_state = chain_recurrence_init(joint)
        unary_scale = float(joint.get("chain_unary_scale", 1.0))
        prefix_logits = None
        if rec_state is not None and bool(joint.get("chain_prefix_residual", False)):
            E0 = joint["chain_e"]
            q0 = torch.einsum("nbr,nre->nbe", rec_state, joint["chain_C"])
            prefix_logits = torch.einsum("nbe,nve->nbv", q0, E0).mean(dim=0)
        first_logits = U[:, 0, :].clone() * unary_scale
        if prefix_logits is not None:
            first_logits = first_logits + prefix_logits
        if rec_state is not None and bool(joint.get("chain_prefix_step", False)):
            rec_state, rec_logits = chain_recurrence_step(
                joint, rec_state, joint["chain_last_prefix"]
            )
            first_logits = first_logits + rec_logits
        pred = first_logits.argmax(dim=-1, keepdim=True)
        for s in range(1, K):
            logits = U[:, s, :].clone() * unary_scale
            if prefix_logits is not None:
                logits = logits + prefix_logits
            if rec_state is not None:
                rec_state, rec_logits = chain_recurrence_step(
                    joint, rec_state, pred[:, s - 1]
                )
                logits = logits + rec_logits
            if P is not None:
                for lag in range(1, min(chain_lags, s) + 1):
                    if per_dot:
                        # E [N,V,e]; indexing by batch targets keeps the dot
                        # axis first, giving prev [N,B,e], then average the N
                        # private rank-e pair potentials over dots.
                        prev = E[:, pred[:, s - lag], :]  # [N,B,e]
                        left = torch.einsum(
                            "nbe,ner->nbr", prev, P[:, s - 1, lag - 1]
                        )
                        logits = logits + torch.einsum(
                            "nbr,nvr->nbv", left, E
                        ).mean(dim=0)
                    else:
                        left = torch.einsum(
                            "be,er->br", E[pred[:, s - lag]], P[s - 1, lag - 1]
                        )
                        logits = logits + torch.einsum("br,vr->bv", left, E)
            if cond_c is not None:
                for lag in range(1, min(cond_lags, s) + 1):
                    prev = cond_e[:, pred[:, s - lag], :]  # [N,B,e]
                    prev_r = torch.einsum("nbe,nre->nbr", prev, cond_b)
                    inter = prev_r * cond_feat
                    add = torch.einsum(
                        "nbr,nre->nbe", inter, cond_c[:, s - 1, lag - 1]
                    )
                    logits = logits + torch.einsum(
                        "nbe,nve->nbv", add, cond_e
                    ).mean(dim=0)
            pred = torch.cat([pred, logits.argmax(dim=-1, keepdim=True)], dim=1)
        return pred
    if mode == "mrf" and U is not None:
        pair = joint["pair_pot"]  # [K-1,V,V] (K=1 -> empty)
        delta = U[:, 0, :].clone()
        backs: list[torch.Tensor] = []
        for s in range(K - 1):
            # pairs: [B, Vprev, Vnext]; maximize over Vprev for each next token.
            scores = delta.unsqueeze(2) + pair[s].unsqueeze(0)
            best_val, best_idx = scores.max(dim=1)
            delta = best_val + U[:, s + 1, :]
            backs.append(best_idx)
        cur = delta.argmax(dim=-1)
        seq: list[torch.Tensor] = [cur] * K
        seq[K - 1] = cur
        for s in range(K - 2, -1, -1):
            cur = backs[s].gather(1, cur.unsqueeze(1)).squeeze(1)
            seq[s] = cur
        return torch.stack(seq, dim=1)
    return pred


def _chain_spot_logprob(joint: dict[str, Any], tgt: torch.Tensor) -> torch.Tensor:
    """Per-spot causal chain log probabilities [B,K] (sum = chain block logp)."""
    U = joint["unary_logp"]  # [B,K,V]
    B, K, _ = U.shape
    E = joint["e_pair"]      # [V,e] or per-dot [N,V,e]
    P = joint.get("pair_maps")
    per_dot = bool(joint.get("pair_per_dot", False))
    if P is None:
        chain_lags = 0
    elif per_dot:
        chain_lags = int(P.shape[2])
    else:
        chain_lags = int(P.shape[1]) if P.dim() == 4 else 1
    cond_c = joint.get("chain_cond_c")
    cond_b = joint.get("chain_cond_b")
    cond_feat = joint.get("chain_cond_feat")
    cond_e = joint.get("chain_e")
    cond_lags = int(cond_c.shape[2]) if cond_c is not None else 0
    rec_state = chain_recurrence_init(joint)
    unary_scale = float(joint.get("chain_unary_scale", 1.0))
    prefix_logits = None
    if rec_state is not None and bool(joint.get("chain_prefix_residual", False)):
        # Prefix-only residual from the initial chain state, reused at all
        # spots. It adds the same normalized-later low-rank correction to the
        # spot unary log-beliefs without using any target information here.
        E0 = joint["chain_e"]
        q0 = torch.einsum("nbr,nre->nbe", rec_state, joint["chain_C"])
        prefix_logits = torch.einsum("nbe,nve->nbv", q0, E0).mean(dim=0)
    first_logits = U[:, 0, :] * unary_scale
    if prefix_logits is not None:
        first_logits = first_logits + prefix_logits
    if rec_state is not None and bool(joint.get("chain_prefix_step", False)):
        rec_state, rec_logits = chain_recurrence_step(
            joint, rec_state, joint["chain_last_prefix"]
        )
        first_logits = first_logits + rec_logits
    logps = [torch.log_softmax(first_logits, dim=-1).gather(
        -1, tgt[:, 0:1]).squeeze(-1)]
    for s in range(1, K):
        logits = U[:, s, :] * unary_scale
        if prefix_logits is not None:
            logits = logits + prefix_logits
        if rec_state is not None:
            # Causal recurrent residual conditioned on y_{s-1} and prefix.
            rec_state, rec_logits = chain_recurrence_step(
                joint, rec_state, tgt[:, s - 1]
            )
            logits = logits + rec_logits
        if P is not None:
            for lag in range(1, min(chain_lags, s) + 1):
                if per_dot:
                    # E [N,V,e], P [N,K-1,lags,e,e]; advanced indexing
                    # with target batch [B] yields prev [N,B,e].
                    prev = E[:, tgt[:, s - lag], :]  # [N,B,e]
                    left = torch.einsum(
                        "nbe,ner->nbr", prev, P[:, s - 1, lag - 1]
                    )
                    logits = logits + torch.einsum(
                        "nbr,nvr->nbv", left, E
                    ).mean(dim=0)
                else:
                    # Pair row = E[y_{s-lag}] @ P[s-1, lag-1] @ E^T.
                    left = torch.einsum(
                        "be,er->br", E[tgt[:, s - lag]], P[s - 1, lag - 1]
                    )
                    logits = logits + torch.einsum("br,vr->bv", left, E)
        if cond_c is not None:
            for lag in range(1, min(cond_lags, s) + 1):
                # Context-conditioned previous-token residual. The prefix
                # feature is computed in forward; the target only selects
                # the already-observed earlier token y_{s-lag}.
                prev = cond_e[:, tgt[:, s - lag], :]  # [N,B,e]
                prev_r = torch.einsum("nbe,nre->nbr", prev, cond_b)
                inter = prev_r * cond_feat
                add = torch.einsum(
                    "nbr,nre->nbe", inter, cond_c[:, s - 1, lag - 1]
                )
                logits = logits + torch.einsum(
                    "nbe,nve->nbv", add, cond_e
                ).mean(dim=0)
        logps.append(
            logits.gather(-1, tgt[:, s:s + 1]).squeeze(-1)
            - torch.logsumexp(logits, dim=-1)
        )
    return torch.stack(logps, dim=1)


def block_logprob(outputs: dict[str, Any], targets: torch.Tensor) -> torch.Tensor:
    """Log probability of each target block [B] under the model's block law.

    Targets are used only to evaluate already-computed factors; they never
    enter ``forward``. Factorized mode is the product of final spot beliefs.
    ``joint_mode="mrf"`` is the normalized pairwise chain MRF returned in
    ``outputs["joint"]`` (unary log-beliefs + pair potentials - log Z(x)).
    """
    final_beliefs = outputs["final_beliefs"]
    B, K, V = final_beliefs.shape
    if targets.shape != (B, K):
        raise ValueError(f"targets must have shape ({B}, {K})")
    tgt = targets.long()
    joint = outputs.get("joint")
    if joint is not None and joint.get("mode") == "mrf":
        unary = joint["unary_logp"].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(-1)
        pair = final_beliefs.new_zeros(B)
        pair_pot = joint["pair_pot"]
        for s in range(K - 1):
            pair = pair + pair_pot[s][tgt[:, s], tgt[:, s + 1]]
        return unary + pair - joint["log_z"]
    if joint is not None and joint.get("mode") == "chain":
        return _chain_spot_logprob(joint, tgt).sum(dim=-1)
    p_true = final_beliefs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    return torch.log(p_true).sum(dim=-1)


def block_spot_logprob(outputs: dict[str, Any], targets: torch.Tensor) -> torch.Tensor:
    """Per-spot log probabilities [B,K] whose sum over spots is block_logprob.

    Factorized and chain laws decompose exactly per spot. For ``mrf`` the
    global partition term is not per-spot separable, so the total block log
    probability is split evenly across spots for diagnostics only.
    """
    final_beliefs = outputs["final_beliefs"]
    B, K, _ = final_beliefs.shape
    if targets.shape != (B, K):
        raise ValueError(f"targets must have shape ({B}, {K})")
    tgt = targets.long()
    joint = outputs.get("joint")
    if joint is not None and joint.get("mode") == "mrf":
        return (block_logprob(outputs, targets) / float(K)).unsqueeze(-1).expand(B, K)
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
    proposal: float = 0.0
    bid_tau: float = 0.25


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

    # Final block negative log-likelihood per spot (nats): mean over batch and
    # K spots of the joint block log probability (product in factorized mode,
    # normalized chain MRF in mrf mode).
    log_prob = block_logprob(outputs, targets)
    L_block = (-log_prob / float(K)).mean()

    R = len(histories)
    if R == 0:
        zero = final_beliefs.sum() * 0.0
        return L_block, {
            "block": L_block.detach(), "claim": zero, "conf": zero,
            "bid": zero, "cost": zero, "total": L_block.detach(),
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
    # Optional dense proposal loss: supervise every unresolved dot/spot/round
    # belief, not only selected claims.
    mask_b = unresolved.unsqueeze(2).expand_as(bid)
    L_prop = (ce * mask_b).sum() / mask_b.sum().clamp(min=1.0)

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
        + w.proposal * L_prop
    )
    # Detached tensors avoid a device sync on every training step; callers
    # convert them to floats only when logging.
    parts = {
        "block": L_block.detach(),
        "claim": L_claim.detach(),
        "conf": L_conf.detach(),
        "bid": L_bid.detach(),
        "cost": L_cost.detach(),
        "proposal": L_prop.detach(),
        "total": total.detach(),
    }
    return total, parts
