"""Evaluation metrics for the pure-Python reference model (docs/protocol.md)."""
from __future__ import annotations

import math
from typing import Optional, Sequence

from .reference_model import ReferenceOutput

LOG2 = math.log(2.0)


def block_metrics(
    output: ReferenceOutput,
    targets: Sequence[int],
    token_byte_lengths: Optional[Sequence[int]] = None,
) -> dict[str, object]:
    """Compute primary and secondary metrics for one reference block.

    ``bpb`` is target CE in bits divided by UTF-8 bytes of the target content
    tokens; it is present only when ``token_byte_lengths`` is supplied.
    """
    y = [int(t) for t in targets]
    K = len(output.final_beliefs)
    if len(y) != K:
        raise ValueError(f"targets length {len(y)} != block size {K}")
    nll = 0.0
    correct = 0
    for s, belief in enumerate(output.final_beliefs):
        if not (0 <= y[s] < len(belief)):
            raise ValueError(f"target {y[s]} outside vocabulary size {len(belief)}")
        p = max(float(belief[y[s]]), 1e-12)
        nll += -math.log(p)
        pred = max(range(len(belief)), key=lambda v: (belief[v], -v))
        if pred == y[s]:
            correct += 1

    metrics: dict[str, object] = {
        "nats": nll,
        "bits_per_token": nll / LOG2 / max(1, K),
        "accuracy": correct / max(1, K),
        "settle_rate": sum(1 for st in output.final_states if st.settled) / max(1, K),
        "rounds": output.rounds_run,
    }
    if token_byte_lengths is not None:
        byte_count = sum(int(token_byte_lengths[t]) for t in y)
        metrics["bytes"] = byte_count
        metrics["bpb"] = nll / LOG2 / max(1, byte_count)

    histories = output.history
    if histories:
        N = len(histories[0].bids)
        claims = [0] * N
        correct_claims = [0] * N
        calib_sq = [0.0] * N
        spot_counts = [[0] * K for _ in range(N)]
        for rec in histories:
            for d, s in rec.writes:
                claims[d] += 1
                spot_counts[d][s] += 1
                belief = rec.beliefs[d][s]
                p = max(float(belief[y[s]]), 1e-12)
                ce = -math.log(p)
                quality = min(1.0, max(0.0, 1.0 - ce / max(math.log(max(2, len(belief))), 1e-6)))
                pred = max(range(len(belief)), key=lambda v: (belief[v], -v))
                if pred == y[s]:
                    correct_claims[d] += 1
                calib_sq[d] += (float(rec.confidences[d][s]) - quality) ** 2
        metrics["claims_per_dot"] = claims
        metrics["claim_accuracy_by_dot"] = [
            correct_claims[d] / claims[d] if claims[d] else 0.0 for d in range(N)
        ]
        metrics["claim_calibration_mse_by_dot"] = [
            calib_sq[d] / claims[d] if claims[d] else 0.0 for d in range(N)
        ]
        metrics["spot_claim_counts"] = spot_counts
    return metrics
