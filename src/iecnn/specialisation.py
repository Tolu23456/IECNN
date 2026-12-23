"""Dot specialisation diagnostics for IECNN (measurement only).

The IECNN documents require dot specialisation to be measured rather than
assumed: per-dot claim accuracy, which dots win which spots, calibration error
and concentration of wins across spots.  This module provides a pure-Python
summariser used by validation metrics.  It never changes model equations or
training gradients.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence


def _matrix(
    name: str,
    raw: Sequence[Sequence[float]],
    *,
    num_dots: Optional[int] = None,
    num_spots: Optional[int] = None,
    nonnegative: bool = True,
) -> list[list[float]]:
    rows = [list(row) for row in raw]
    if not rows:
        raise ValueError(f"{name} must have at least one row")
    cols = len(rows[0])
    if cols < 1:
        raise ValueError(f"{name} must have at least one column")
    if num_dots is not None and len(rows) != num_dots:
        raise ValueError(f"{name} must have {num_dots} dot rows")
    if num_spots is not None and cols != num_spots:
        raise ValueError(f"{name} must have {num_spots} spot columns")
    out: list[list[float]] = []
    for r, row in enumerate(rows):
        if len(row) != cols:
            raise ValueError(f"{name} must be rectangular")
        vals: list[float] = []
        for c, v in enumerate(row):
            x = float(v)
            if not math.isfinite(x):
                raise ValueError(f"{name}[{r}][{c}] must be finite")
            if nonnegative and x < 0.0:
                raise ValueError(f"{name}[{r}][{c}] must be >= 0")
            vals.append(x)
        out.append(vals)
    return out


def _normalised_entropy(counts: Sequence[float]) -> float:
    total = sum(counts)
    if total <= 0.0:
        return 0.0
    k = len(counts)
    if k <= 1:
        return 0.0
    h = 0.0
    for x in counts:
        if x > 0.0:
            p = x / total
            h -= p * math.log(p)
    return h / math.log(float(k))


def summarise_dot_specialisation(
    claim_counts: Sequence[Sequence[float]],
    claim_correct: Optional[Sequence[Sequence[float]]] = None,
    claim_calibration_sq: Optional[Sequence[Sequence[float]]] = None,
) -> dict[str, Any]:
    """Summarise ``[N dots][K spots]`` accumulated claim statistics.

    Parameters
    ----------
    claim_counts:
        Non-negative claim counts per dot and spot (summed over blocks/rounds).
    claim_correct:
        Optional non-negative correct-claim counts with the same shape and
        ``correct <= counts`` elementwise.
    claim_calibration_sq:
        Optional sum of squared (confidence - quality) errors per dot/spot.

    The returned dictionary is JSON-serialisable and contains:
    - per-dot totals, per-spot totals and raw count matrices;
    - per-dot claim accuracy and calibration MSE on every spot;
    - each dot's share of claims on every spot (``dot_spot_shares``);
    - each spot's share of claims coming from every dot (``spot_dot_shares``);
    - per-dot entropy/concentration over spots and dominant spot;
    - per-spot purity (largest dot share) and number of active dots;
    - comparative accuracy advantage of each dot over its peers per spot.
    """
    counts = _matrix("claim_counts", claim_counts)
    n_dots = len(counts)
    n_spots = len(counts[0])
    correct: Optional[list[list[float]]] = None
    if claim_correct is not None:
        correct = _matrix(
            "claim_correct", claim_correct,
            num_dots=n_dots, num_spots=n_spots,
        )
        for d in range(n_dots):
            for s in range(n_spots):
                if correct[d][s] > counts[d][s] + 1e-9:
                    raise ValueError("claim_correct cannot exceed claim_counts")
    calib: Optional[list[list[float]]] = None
    if claim_calibration_sq is not None:
        calib = _matrix(
            "claim_calibration_sq", claim_calibration_sq,
            num_dots=n_dots, num_spots=n_spots,
        )

    claims_by_dot = [sum(row) for row in counts]
    claims_by_spot = [
        sum(counts[d][s] for d in range(n_dots)) for s in range(n_spots)
    ]
    total_claims = sum(claims_by_dot)

    accuracy: list[list[float]] = [[0.0] * n_spots for _ in range(n_dots)]
    calibration_mse: list[list[float]] = [[0.0] * n_spots for _ in range(n_dots)]
    for d in range(n_dots):
        for s in range(n_spots):
            c = counts[d][s]
            if c > 0.0:
                if correct is not None:
                    accuracy[d][s] = correct[d][s] / c
                if calib is not None:
                    calibration_mse[d][s] = calib[d][s] / c

    # Distribution of each dot's claims over spots.
    dot_spot_shares = [
        [
            (counts[d][s] / claims_by_dot[d]) if claims_by_dot[d] > 0.0 else 0.0
            for s in range(n_spots)
        ]
        for d in range(n_dots)
    ]
    # Distribution of each spot's claims over dots.
    spot_dot_shares = [
        [
            (counts[d][s] / claims_by_spot[s]) if claims_by_spot[s] > 0.0 else 0.0
            for d in range(n_dots)
        ]
        for s in range(n_spots)
    ]

    entropies = [
        _normalised_entropy(counts[d][:]) for d in range(n_dots)
    ]
    if n_spots > 1:
        concentrations = [1.0 - h for h in entropies]
    else:
        concentrations = [1.0 if claims_by_dot[d] > 0.0 else 0.0
                          for d in range(n_dots)]
    dominant_spot: list[Optional[int]] = []
    for d in range(n_dots):
        if claims_by_dot[d] <= 0.0:
            dominant_spot.append(None)
        else:
            best_s = max(range(n_spots), key=lambda s: (counts[d][s], -s))
            dominant_spot.append(best_s)

    spot_purity = [max(row) if row else 0.0 for row in spot_dot_shares]
    dots_per_spot = [
        sum(1 for d in range(n_dots) if counts[d][s] > 0.0)
        for s in range(n_spots)
    ]
    # Purity in [1/N, 1] on covered spots; normalised excess is 0 for the
    # uniform-population case and 1 when each spot is owned by one dot.
    if n_dots > 1 and n_spots > 0:
        covered = [p for p, c in zip(spot_purity, claims_by_spot) if c > 0.0]
        mean_purity = sum(covered) / len(covered) if covered else 0.0
        purity_excess = max(
            0.0, min(1.0, (mean_purity - 1.0 / n_dots) / (1.0 - 1.0 / n_dots))
        )
    else:
        mean_purity = 1.0 if n_dots == 1 and total_claims > 0.0 else 0.0
        purity_excess = 0.0

    # Peer accuracy baseline per spot; positive entries show where a dot beats
    # its dot peers (emergent specialisation rather than shared difficulty).
    comparative_advantage = [[0.0] * n_spots for _ in range(n_dots)]
    for d in range(n_dots):
        for s in range(n_spots):
            peer_c = sum(counts[p][s] for p in range(n_dots) if p != d)
            if counts[d][s] <= 0.0 or peer_c <= 0.0 or correct is None:
                continue
            peer_ok = sum(correct[p][s] for p in range(n_dots) if p != d)
            comparative_advantage[d][s] = correct[d][s] / counts[d][s] - peer_ok / peer_c

    return {
        "num_dots": n_dots,
        "num_spots": n_spots,
        "total_claims": total_claims,
        "active_dots": sum(1 for c in claims_by_dot if c > 0.0),
        "claims_by_dot": claims_by_dot,
        "claims_by_spot": claims_by_spot,
        "dot_spot_claims": counts,
        "dot_spot_claim_accuracy": accuracy,
        "dot_spot_claim_calibration_mse": calibration_mse,
        "dot_spot_shares": dot_spot_shares,
        "spot_dot_shares": spot_dot_shares,
        "dot_spot_entropy": entropies,
        "dot_spot_concentration": concentrations,
        "mean_dot_spot_concentration": (
            sum(concentrations) / n_dots if n_dots else 0.0
        ),
        "dominant_spot_by_dot": dominant_spot,
        "spot_purity": spot_purity,
        "mean_spot_purity": mean_purity,
        "spot_purity_excess": purity_excess,
        "dots_per_spot": dots_per_spot,
        "comparative_accuracy_advantage": comparative_advantage,
    }
