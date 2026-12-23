"""Pure-Python IECNN objective (docs/learning.md) for the reference model.

Used for local equation/property tests on hosts without PyTorch. The batched
PyTorch implementation lives in ``losses.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .reference_model import ReferenceOutput


@dataclass(frozen=True)
class ObjectiveWeights:
    claim: float = 1.0
    conf: float = 0.2
    bid: float = 0.2
    cost: float = 0.01
    proposal: float = 0.0
    bid_tau: float = 0.25

    def __post_init__(self) -> None:
        for name in ("claim", "conf", "bid", "cost", "proposal"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} weight must be finite")
        if not math.isfinite(float(self.bid_tau)) or float(self.bid_tau) <= 0.0:
            raise ValueError("bid_tau must be finite and > 0")


@dataclass(frozen=True)
class LossBreakdown:
    block: float
    claim: float
    conf: float
    bid: float
    cost: float
    proposal: float = 0.0
    total: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "block": self.block,
            "claim": self.claim,
            "conf": self.conf,
            "bid": self.bid,
            "cost": self.cost,
            "proposal": self.proposal,
            "total": self.total,
        }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _ce(belief: Sequence[float], target: int) -> float:
    if not (0 <= target < len(belief)):
        raise ValueError(f"target {target} outside vocabulary size {len(belief)}")
    p = float(belief[target])
    if not math.isfinite(p) or p < 0.0:
        raise ValueError("belief probabilities must be finite and >= 0")
    return -math.log(max(p, 1e-12))


def _skill(ce: float, vocab_size: int) -> float:
    log_v = max(math.log(max(2, int(vocab_size))), 1e-6)
    return min(1.0, max(0.0, 1.0 - ce / log_v))


def _check_targets(output: ReferenceOutput, targets: Sequence[int]) -> list[int]:
    y = [int(t) for t in targets]
    if len(y) != len(output.final_beliefs):
        raise ValueError(
            f"targets length {len(y)} != block size {len(output.final_beliefs)}"
        )
    return y


def reference_loss(
    output: ReferenceOutput,
    targets: Sequence[int],
    weights: ObjectiveWeights | None = None,
) -> LossBreakdown:
    """Evaluate the full v0 objective on one reference block output."""
    w = weights or ObjectiveWeights()
    y = _check_targets(output, targets)
    K = len(y)

    L_block = math.fsum(
        _ce(belief, y[s]) for s, belief in enumerate(output.final_beliefs)
    ) / max(1, K)

    histories = output.history
    if not histories:
        raise ValueError("reference output has no round history")
    N = len(histories[0].bids)
    if N < 1:
        raise ValueError("reference output has no dots")

    per_dot_ce = [0.0] * N
    claims_per_dot = [0] * N
    conf_terms = 0.0
    total_claims = 0
    proposal_terms = 0.0
    proposal_count = 0
    vocab_size = len(output.final_beliefs[0])
    for rec in histories:
        for s in rec.unresolved:
            for d in range(N):
                ce_all = _ce(rec.beliefs[d][s], y[s])
                proposal_terms += ce_all
                proposal_count += 1
        for d, s in rec.writes:
            ce = _ce(rec.beliefs[d][s], y[s])
            skill = _skill(ce, vocab_size)
            per_dot_ce[d] += ce
            claims_per_dot[d] += 1
            conf = float(rec.confidences[d][s])
            conf_terms += (conf - skill) ** 2
            total_claims += 1

    L_claim = math.fsum(
        per_dot_ce[d] / max(1, claims_per_dot[d]) for d in range(N)
    ) / N
    L_conf = conf_terms / max(1, total_claims)
    L_proposal = proposal_terms / max(1, proposal_count)

    bid_err = 0.0
    unresolved_count = 0
    for rec in histories:
        for s in rec.unresolved:
            unresolved_count += 1
            q_all = [
                _skill(_ce(rec.beliefs[d][s], y[s]), vocab_size)
                for d in range(N)
            ]
            if N > 1:
                peer_total = math.fsum(q_all)
            for d in range(N):
                if N > 1:
                    peer_mean = (peer_total - q_all[d]) / (N - 1)
                else:
                    peer_mean = 0.5
                advantage = q_all[d] - peer_mean
                target_bid = _sigmoid(advantage / w.bid_tau)
                bid_err += (float(rec.bids[d][s]) - target_bid) ** 2
    L_bid = bid_err / max(1, N * unresolved_count)

    L_cost = total_claims / N
    total = (
        L_block
        + w.claim * L_claim
        + w.conf * L_conf
        + w.bid * L_bid
        + w.cost * L_cost
        + w.proposal * L_proposal
    )
    return LossBreakdown(
        block=L_block,
        claim=L_claim,
        conf=L_conf,
        bid=L_bid,
        cost=L_cost,
        proposal=L_proposal,
        total=total,
    )
