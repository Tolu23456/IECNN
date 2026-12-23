"""IECNN v0 settlement calculus (docs/architecture.md, Section 4).

Pure-Python reference implementation. Beliefs are probability vectors over the
UBM vocabulary. All state values are bounded and the merge is order-independent.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Sequence


@dataclass
class Claim:
    """A dot's claim on one spot: belief distribution q and confidence w."""

    dot_id: int
    belief: Sequence[float]
    confidence: float


@dataclass
class SpotState:
    """Draft state of one spot."""

    belief: Optional[list[float]] = None
    support: float = 0.0
    conflict: float = 0.0
    stable_streak: int = 0
    settled: bool = False

    @property
    def filled(self) -> bool:
        return self.belief is not None

    @property
    def unresolved(self) -> bool:
        return not self.settled

    def copy(self) -> "SpotState":
        return SpotState(
            belief=None if self.belief is None else list(self.belief),
            support=self.support,
            conflict=self.conflict,
            stable_streak=self.stable_streak,
            settled=self.settled,
        )


@dataclass(frozen=True)
class SettlementConfig:
    support_threshold: float = 0.55
    conflict_threshold: float = 0.35
    change_threshold: float = 0.05
    stable_rounds: int = 2

    def __post_init__(self) -> None:
        for name in ("support_threshold", "conflict_threshold", "change_threshold"):
            val = getattr(self, name)
            if not (isinstance(val, (int, float)) and math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0,1]")
        if int(self.stable_rounds) < 1:
            raise ValueError("stable_rounds must be >= 1")


@dataclass
class MergeInfo:
    claimed: bool
    delta: float
    claim_mass: float = 0.0
    claim_conflict: float = 0.0
    claim_support: float = 0.0
    resolved: bool = False
    collective: Optional[list[float]] = None


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def sat(x: float) -> float:
    """Bounded accumulation sat(x) = x / (x + 1) for x >= 0."""
    if x < 0:
        raise ValueError("sat expects x >= 0")
    return x / (x + 1.0)


def shared_mass(p: Sequence[float], q: Sequence[float]) -> float:
    """O(p,q) = sum_v min(p_v, q_v), in [0,1] for normalised distributions."""
    if len(p) != len(q):
        raise ValueError("beliefs must have the same length")
    return clamp(math.fsum(min(a, b) for a, b in zip(p, q)))


def normalize_belief(p: Sequence[float], *, name: str = "belief") -> list[float]:
    """Validate non-negative weights and return a probability vector."""
    if len(p) == 0:
        raise ValueError(f"{name} is empty")
    vals = [float(x) for x in p]
    if any(x < 0.0 or not math.isfinite(x) for x in vals):
        raise ValueError(f"{name} must contain finite non-negative values")
    total = math.fsum(vals)
    if total <= 0.0:
        raise ValueError(f"{name} has zero mass")
    return [x / total for x in vals]


def merge_spot(
    state: SpotState,
    claims: Iterable[Claim],
    cfg: Optional[SettlementConfig] = None,
) -> tuple[SpotState, MergeInfo]:
    """Apply simultaneous claims to one spot and return (new_state, diagnostics).

    Settled spots are immutable. A blank spot has resistance r=0. The merge
    depends only on the multiset of claims (sorted by dot ID before summation).
    """
    cfg = cfg or SettlementConfig()
    old = state.copy()
    if old.settled:
        return old, MergeInfo(claimed=False, delta=0.0)

    clean: list[Claim] = []
    for c in claims:
        w = float(c.confidence)
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise ValueError("claim confidence must be in [0,1]")
        if w > 0.0:
            clean.append(Claim(c.dot_id, normalize_belief(c.belief, name="claim belief"), w))
    clean.sort(key=lambda c: (c.dot_id, c.confidence, tuple(c.belief)))

    # No claims: blank stays blank; filled spot keeps state and may count as stable.
    if not clean:
        if old.belief is None:
            old.stable_streak = 0
            return old, MergeInfo(claimed=False, delta=0.0)
        stable = (
            old.support >= cfg.support_threshold
            and old.conflict <= cfg.conflict_threshold
        )
        old.stable_streak = old.stable_streak + 1 if stable else 0
        old.settled = old.stable_streak >= cfg.stable_rounds
        return old, MergeInfo(claimed=False, delta=0.0, resolved=old.settled)

    V = len(clean[0].belief)
    if any(len(c.belief) != V for c in clean):
        raise ValueError("all claim beliefs must have the same length")
    W = math.fsum(c.confidence for c in clean)
    collective = [math.fsum(c.confidence * c.belief[v] for c in clean) / W for v in range(V)]
    # guard normalisation against float drift
    collective = normalize_belief(collective, name="collective belief")

    claim_conflict = clamp(
        math.fsum(
            c.confidence * (1.0 - shared_mass(c.belief, collective)) for c in clean
        )
        / W
    )
    claim_support = sat(W) * (1.0 - claim_conflict)

    blank = old.belief is None
    r = 0.0 if blank else old.support * (1.0 - old.conflict)
    p_new = [0.0] * V
    for v in range(V):
        numerator = W * collective[v] + (0.0 if blank else r * old.belief[v])  # type: ignore[index]
        p_new[v] = numerator / (r + W)
    p_new = normalize_belief(p_new, name="spot belief")
    u_new = clamp(sat(r + W) * (1.0 - claim_conflict))
    c_new = claim_conflict
    delta = 1.0 if blank else clamp(1.0 - shared_mass(old.belief, p_new))  # type: ignore[arg-type]

    stable = (
        u_new >= cfg.support_threshold
        and c_new <= cfg.conflict_threshold
        and delta <= cfg.change_threshold
    )
    streak = old.stable_streak + 1 if stable else 0
    new_state = SpotState(
        belief=p_new,
        support=u_new,
        conflict=c_new,
        stable_streak=streak,
        settled=streak >= cfg.stable_rounds,
    )
    return new_state, MergeInfo(
        claimed=True,
        delta=delta,
        claim_mass=W,
        claim_conflict=claim_conflict,
        claim_support=claim_support,
        resolved=new_state.settled,
        collective=collective,
    )


def settle_round(
    states: Sequence[SpotState],
    claims_by_spot: Sequence[Sequence[Claim]],
    cfg: Optional[SettlementConfig] = None,
) -> tuple[list[SpotState], list[MergeInfo]]:
    """Merge one round for a whole block. Inputs are not mutated."""
    if len(states) != len(claims_by_spot):
        raise ValueError("states and claims_by_spot must have equal length")
    new_states: list[SpotState] = []
    infos: list[MergeInfo] = []
    for st, claims in zip(states, claims_by_spot):
        ns, info = merge_spot(st, claims, cfg)
        new_states.append(ns)
        infos.append(info)
    return new_states, infos


def merge_spot_plain_average(
    state: SpotState,
    claims: Iterable[Claim],
    cfg: Optional[SettlementConfig] = None,
) -> tuple[SpotState, MergeInfo]:
    """Ablation merge (docs/protocol.md): weighted mean with no conflict/inertia.

    The claim belief is replaced by the confidence-weighted mean, support is
    ``sat(W)`` and conflict is zero. Stability, freezing and no-claim handling
    otherwise follow the same contract as :func:`merge_spot`.
    """
    cfg = cfg or SettlementConfig()
    old = state.copy()
    if old.settled:
        return old, MergeInfo(claimed=False, delta=0.0)
    clean: list[Claim] = []
    for c in claims:
        w = float(c.confidence)
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise ValueError("claim confidence must be in [0,1]")
        if w > 0.0:
            clean.append(Claim(c.dot_id, normalize_belief(c.belief, name="claim belief"), w))
    clean.sort(key=lambda c: (c.dot_id, c.confidence, tuple(c.belief)))
    if not clean:
        if old.belief is None:
            old.stable_streak = 0
            return old, MergeInfo(claimed=False, delta=0.0)
        stable = old.support >= cfg.support_threshold and old.conflict <= cfg.conflict_threshold
        old.stable_streak = old.stable_streak + 1 if stable else 0
        old.settled = old.stable_streak >= cfg.stable_rounds
        return old, MergeInfo(claimed=False, delta=0.0, resolved=old.settled)
    V = len(clean[0].belief)
    if any(len(c.belief) != V for c in clean):
        raise ValueError("all claim beliefs must have the same length")
    W = math.fsum(c.confidence for c in clean)
    collective = [
        math.fsum(c.confidence * c.belief[v] for c in clean) / W for v in range(V)
    ]
    collective = normalize_belief(collective, name="collective belief")
    blank = old.belief is None
    delta = 1.0 if blank else clamp(1.0 - shared_mass(old.belief, collective))  # type: ignore[arg-type]
    u_new = sat(W)
    stable = (
        u_new >= cfg.support_threshold
        and delta <= cfg.change_threshold
        and 0.0 <= cfg.conflict_threshold
    )
    streak = old.stable_streak + 1 if stable else 0
    new_state = SpotState(
        belief=collective,
        support=u_new,
        conflict=0.0,
        stable_streak=streak,
        settled=streak >= cfg.stable_rounds,
    )
    return new_state, MergeInfo(
        claimed=True,
        delta=delta,
        claim_mass=W,
        claim_conflict=0.0,
        claim_support=u_new,
        resolved=new_state.settled,
        collective=collective,
    )


def settle_round_plain_average(
    states: Sequence[SpotState],
    claims_by_spot: Sequence[Sequence[Claim]],
    cfg: Optional[SettlementConfig] = None,
) -> tuple[list[SpotState], list[MergeInfo]]:
    """Plain-average ablation of :func:`settle_round`."""
    if len(states) != len(claims_by_spot):
        raise ValueError("states and claims_by_spot must have equal length")
    new_states: list[SpotState] = []
    infos: list[MergeInfo] = []
    for st, claims in zip(states, claims_by_spot):
        ns, info = merge_spot_plain_average(st, claims, cfg)
        new_states.append(ns)
        infos.append(info)
    return new_states, infos


def commit_token(state: SpotState) -> int:
    """Deterministic commit: highest belief, lowest token ID on ties."""
    if state.belief is None:
        raise ValueError("cannot commit a blank spot")
    best_id = 0
    best_val = state.belief[0]
    for i in range(1, len(state.belief)):
        if state.belief[i] > best_val:
            best_val = state.belief[i]
            best_id = i
    return best_id


def sample_token(state: SpotState, rng, temperature: float = 1.0) -> int:
    """Sample a token from a filled spot's belief (temperature > 0)."""
    if state.belief is None:
        raise ValueError("cannot sample a blank spot")
    if temperature <= 0.0:
        return commit_token(state)
    weights = []
    for p in state.belief:
        if p <= 0.0:
            weights.append(0.0)
        else:
            weights.append(math.exp(math.log(p) / temperature))
    total = math.fsum(weights)
    draw = rng.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if draw <= acc:
            return i
    return len(weights) - 1
