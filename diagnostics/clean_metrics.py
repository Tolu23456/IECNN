"""Torch-free math for the clean-lane diagnostics report.

Kept in `diagnostics` (and free of torch imports) so the report's math can be
unit-tested on a machine without PyTorch; ``diagnostics.clean_lane`` does the
model-dependent collection with torch.
"""
from __future__ import annotations

import math


def entropy(weights) -> float:
    """Shannon entropy (nats) of a non-negative distribution."""
    total = 0.0
    for p in weights:
        p = float(p)
        if p > 0.0:
            total -= p * math.log(p)
    return total


def normalized_entropy(weights) -> float:
    """Entropy divided by ln(len); 0 for a one-slot/distribution size."""
    values = [float(p) for p in weights]
    if len(values) <= 1:
        return 0.0
    return entropy(values) / math.log(len(values))


def js_divergence(p, q, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence between two distributions (nats, [0, ln2])."""
    p = [float(x) for x in p]
    q = [float(x) for x in q]
    if len(p) != len(q):
        raise ValueError(f"distribution lengths differ: {len(p)} vs {len(q)}")
    m = [0.5 * (a + b) for a, b in zip(p, q)]
    kl_pm = 0.0
    kl_qm = 0.0
    for a, b, mi in zip(p, q, m):
        mi = max(mi, eps)
        if a > eps:
            kl_pm += a * math.log(a / mi)
        if b > eps:
            kl_qm += b * math.log(b / mi)
    return max(0.0, 0.5 * kl_pm + 0.5 * kl_qm)


def cosine_similarity(a, b, eps: float = 1e-12) -> float:
    """Cosine similarity of two vectors; identical zero vectors map to 0."""
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    if len(a) != len(b):
        raise ValueError(f"vector lengths differ: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= eps or nb <= eps:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def pairwise_cosine(vectors, eps: float = 1e-12) -> list[list[float]]:
    """Symmetric N x N cosine-similarity matrix for N equal-length vectors."""
    rows = [[float(x) for x in v] for v in vectors]
    return [[cosine_similarity(a, b, eps=eps) for b in rows] for a in rows]


def jacobi_eigenvalues(a, sweeps: int = 60) -> list[float]:
    """Eigenvalues (descending) of a small symmetric matrix, pure Python."""
    n = len(a)
    if n == 0:
        return []
    m = [[float(x) for x in row] for row in a]
    if any(len(row) != n for row in m):
        raise ValueError("matrix must be square")
    for _ in range(sweeps):
        off = sum(m[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-22:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(m[p][q]) < 1e-18:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q])
                t = ((1.0 if theta >= 0 else -1.0)
                     / (abs(theta) + math.sqrt(theta * theta + 1.0)))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = m[k][p], m[k][q]
                    m[k][p] = c * akp - s * akq
                    m[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = m[p][k], m[q][k]
                    m[p][k] = c * apk - s * aqk
                    m[q][k] = s * apk + c * aqk
    return sorted((m[i][i] for i in range(n)), reverse=True)


def eigenvalue_summary(eigenvalues, rank_tol: float = 1e-6,
                       eps: float = 1e-12) -> dict:
    """Rank and participation ratio from non-negative covariance eigenvalues.

    participation_ratio = (sum l)^2 / sum l^2 (1 = rank-one, r = r equal
    directions). ``rank`` counts eigenvalues above ``rank_tol * max(l)``.
    """
    ev = sorted((max(0.0, float(x)) for x in eigenvalues), reverse=True)
    if not ev:
        return {"participation_ratio": 0.0, "rank": 0, "top1_fraction": 0.0,
                "top_eigenvalue": 0.0}
    s1 = sum(ev)
    s2 = sum(e * e for e in ev)
    if s1 <= eps or s2 <= (1e-9 * s1) ** 2:
        return {"participation_ratio": 0.0, "rank": 0, "top1_fraction": 0.0,
                "top_eigenvalue": max(ev)}
    max_e = max(ev)
    rank = sum(1 for e in ev if e > rank_tol * max_e) if max_e > 0 else 0
    return {"participation_ratio": (s1 * s1 / s2) if s2 > 0.0 else 0.0,
            "rank": rank, "top1_fraction": ev[0] / s1,
            "top_eigenvalue": ev[0]}


def covariance_eigenvalues(rows) -> list[float]:
    """Eigenvalues (descending) of the row covariance matrix, pure Python."""
    data = [[float(x) for x in row] for row in rows]
    if not data:
        return []
    d = len(data[0])
    if d == 0 or any(len(row) != d for row in data):
        raise ValueError("rows must be non-empty and equal length")
    m = len(data)
    mean = [sum(row[j] for row in data) / m for j in range(d)]
    scale = 1.0 / max(m - 1, 1)
    if m < d:
        # The m x m Gram matrix has the same non-zero eigenvalues as the
        # d x d covariance; zero eigenvalues do not affect PR/rank/top1.
        centered = [[row[j] - mean[j] for j in range(d)] for row in data]
        gram = [[0.0] * m for _ in range(m)]
        for i in range(m):
            ci = centered[i]
            for j in range(i, m):
                cj = centered[j]
                v = sum(a * b for a, b in zip(ci, cj)) * scale
                gram[i][j] = gram[j][i] = v
        return jacobi_eigenvalues(gram)
    cov = [[0.0] * d for _ in range(d)]
    for row in data:
        centered = [row[j] - mean[j] for j in range(d)]
        for i in range(d):
            ci = centered[i]
            if ci == 0.0:
                continue
            out = cov[i]
            for j in range(i, d):
                out[j] += ci * centered[j]
    for i in range(d):
        for j in range(i, d):
            cov[i][j] *= scale
            cov[j][i] = cov[i][j]
    return jacobi_eigenvalues(cov)


def spectrum_summary(rows, rank_tol: float = 1e-6) -> dict:
    """Covariance spectrum summary (PR, rank, top-1 energy fraction)."""
    out = eigenvalue_summary(covariance_eigenvalues(rows), rank_tol=rank_tol)
    out["dim"] = len(rows[0]) if rows else 0
    out["n_rows"] = len(rows)
    return out


def equal_length_batches(starts, ids, context: int, batch: int):
    """Group window starts whose rows share one token length.

    Pure mirror of ``train.evaluate._equal_length_batches``. Full windows
    have ``context`` input tokens; the tail window is shorter and runs alone
    (padding it would score tokens the sequential accounting never counted).
    Groups preserve order, so the sequential char-count cut logic is
    unchanged.
    """
    cur: list[int] = []
    cur_len = 0
    for s in starts:
        length = min(context, len(ids) - s - 1)
        if cur and (length != cur_len or len(cur) >= batch):
            yield cur
            cur = []
        cur_len = length
        cur.append(s)
    if cur:
        yield cur


def counted_token_prefix(target_expand_len, max_chars: int | None) -> int:
    """Number of predicted tokens counted by evaluate.py's ``max_chars`` cut.

    ``target_expand_len`` is the per-predicted-token expansion length list
    (``expand_len[1:]`` for the encoded text). Truncation stops after the
    first token whose cumulative expansion length reaches ``max_chars``; that
    token is included, exactly as in ``train.evaluate.evaluate_bpc*`` and
    ``diagnostics.common.collect``. ``max_chars=None`` counts all tokens.
    """
    total = 0
    count = 0
    for el in target_expand_len:
        total += int(el)
        count += 1
        if max_chars is not None and total >= int(max_chars):
            break
    return count


def sample_indices(n_positions: int, max_items: int) -> list[int]:
    """Deterministic evenly spaced indices into ``range(n_positions)``.

    Used to bound the memory/CPU cost of covariance spectra while still
    covering the whole evaluated slice rather than only its prefix.
    """
    if n_positions <= 0 or max_items <= 0:
        return []
    if n_positions <= max_items:
        return list(range(n_positions))
    if max_items == 1:
        return [0]
    return [(i * (n_positions - 1)) // (max_items - 1)
            for i in range(max_items)]


def routing_summary_from_moments(n_positions: int, sum_w, sum_w_sq,
                                 entropy_sum: float,
                                 effective_pos_sum: float | None = None) -> dict:
    """Routing statistics from accumulated position moments.

    ``sum_w``/``sum_w_sq`` are per-dot sums over positions; ``entropy_sum`` is
    the sum of per-position weight entropy (nats); ``effective_pos_sum`` is
    the sum of per-position 1 / sum(w^2). ``normalized_variance`` matches the
    specialization loss's variance normalization: mean var / (1/N).
    """
    if n_positions <= 0:
        raise ValueError("n_positions must be positive")
    mean = [float(s) / n_positions for s in sum_w]
    n = len(mean)
    if n == 0:
        raise ValueError("routing requires at least one dot")
    var = []
    for s, sq in zip(sum_w, sum_w_sq):
        m = float(s) / n_positions
        second = float(sq) / n_positions
        var.append(max(0.0, second - m * m))
    var_mean = sum(var) / n
    norm_var = var_mean * n
    ent_mean = float(entropy_sum) / n_positions
    max_ent = math.log(n) if n > 1 else 0.0
    usage_denom = sum(m * m for m in mean)
    effective_dots = 1.0 / usage_denom if usage_denom > 0 else 0.0
    mean_eff_pos = (float(effective_pos_sum) / n_positions
                    if effective_pos_sum is not None else None)
    return {
        "n_dots": n,
        "mean_weight": mean,
        "var_weight": var,
        "variance_mean": var_mean,
        "normalized_variance": norm_var,
        "entropy": ent_mean,
        "normalized_entropy": (ent_mean / max_ent) if max_ent > 0 else 0.0,
        "effective_dots": effective_dots,
        "mean_effective_dots_position": mean_eff_pos,
    }


def routing_summary(weight_rows) -> dict:
    """Routing statistics from rows of per-position dot weights."""
    rows = [[float(x) for x in row] for row in weight_rows]
    if not rows:
        raise ValueError("weight_rows must be non-empty")
    n = len(rows[0])
    if n == 0 or any(len(row) != n for row in rows):
        raise ValueError("weight rows must be non-empty and equal length")
    sum_w = [0.0] * n
    sum_w_sq = [0.0] * n
    entropy_sum = 0.0
    effective_pos_sum = 0.0
    for row in rows:
        entropy_sum += entropy(row)
        sq = sum(x * x for x in row)
        effective_pos_sum += (1.0 / sq) if sq > 0 else 0.0
        for k, x in enumerate(row):
            sum_w[k] += x
            sum_w_sq[k] += x * x
    return routing_summary_from_moments(
        len(rows), sum_w, sum_w_sq, entropy_sum, effective_pos_sum)
