"""Pure-Python IECNN v0 reference model (no external dependencies).

Implements the workspace, independent dots, coverage selection, settlement
rounds and focus updates from docs/architecture.md. This is an inspectable
reference for mechanics tests; PyTorch training lives in torch_model.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Optional, Sequence

from .settlement import (
    Claim,
    SettlementConfig,
    SpotState,
    commit_token,
    sample_token,
    settle_round,
    settle_round_plain_average,
)
from .ubm import END_ID, PAD_ID

NEG_INF = -1e30


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _tanh_vec(v: Sequence[float]) -> list[float]:
    return [math.tanh(x) for x in v]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    return [math.fsum(w * x for w, x in zip(row, vec)) for row in mat]


def _softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = math.fsum(exps)
    return [e / total for e in exps]


@dataclass
class ReferenceConfig:
    vocab_size: int
    num_dots: int = 4
    block_size: int = 4
    prefix_window: int = 8
    max_rounds: int = 4
    writes_per_dot: int = 1
    embed_dim: int = 8
    hidden_dim: int = 8
    seed: int = 0
    prefix_mode: str = "tagged"        # "tagged" order-aware or "sum" legacy ablation
    merge_mode: str = "settlement"
    extra_write_threshold: float = 0.0  # extras must have bid >= threshold
    settle: SettlementConfig = field(default_factory=SettlementConfig)

    @property
    def prefix_dim(self) -> int:
        # tagged: [fold ; last ; prev] = 3e; legacy sum fold = e
        return 3 * self.embed_dim if self.prefix_mode == "tagged" else self.embed_dim

    @property
    def view_dim(self) -> int:
        # prefix(prefix_dim) + block(K*e) + statuses(3K) + left/right(2e)
        # + spot tag(e) + round tag(e) + focus(H) + own status(3)
        return (
            self.prefix_dim
            + (self.block_size + 4) * self.embed_dim
            + self.hidden_dim
            + 3 * self.block_size
            + 3
        )

    def validate(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        for name in ("num_dots", "block_size", "prefix_window", "max_rounds",
                     "writes_per_dot", "embed_dim", "hidden_dim"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.num_dots * self.writes_per_dot < self.block_size:
            raise ValueError("coverage requires num_dots * writes_per_dot >= block_size")
        if self.prefix_mode not in ("tagged", "sum"):
            raise ValueError("prefix_mode must be 'tagged' or 'sum'")
        if self.merge_mode not in ("settlement", "plain_average"):
            raise ValueError("merge_mode must be 'settlement' or 'plain_average'")
        if not 0.0 <= float(self.extra_write_threshold) <= 1.0:
            raise ValueError("extra_write_threshold must be in [0,1]")


@dataclass
class RoundRecord:
    round_index: int
    unresolved: list[int]
    bids: list[list[float]]          # N x K (zero for non-unresolved)
    confidences: list[list[float]]   # N x K
    beliefs: list[list[list[float]]] # N x K x V (empty belief for non-unresolved)
    writes: list[tuple[int, int]]    # (dot, spot) actually submitted
    states_after: list[SpotState]


@dataclass
class ReferenceOutput:
    final_beliefs: list[list[float]]
    final_states: list[SpotState]
    committed: list[int]
    rounds_run: int
    history: list[RoundRecord]


def coverage_assignment(
    bids: Sequence[Sequence[float]],
    unresolved: Sequence[int],
    writes_per_dot: int,
    extra_write_threshold: float = 0.0,
) -> set[tuple[int, int]]:
    """Select writes: every unresolved spot gets one required claim, then extras.

    Required claims use a deterministic complete bipartite matching: hardest
    spots (lowest best bid) choose first, each taking the available dot slot
    with the highest bid (ties: lower slot index, i.e. lower dot then copy).
    Remaining capacity is filled with each dot's highest-bid unresolved spots
    whose bid is at least ``extra_write_threshold`` (voluntary extras).
    Requires N*m >= len(unresolved).
    """
    n_dots = len(bids)
    if writes_per_dot < 1:
        raise ValueError("writes_per_dot must be >= 1")
    if n_dots < 1:
        raise ValueError("at least one dot is required")
    if not 0.0 <= float(extra_write_threshold) <= 1.0:
        raise ValueError("extra_write_threshold must be in [0,1]")
    unresolved = list(unresolved)
    if n_dots * writes_per_dot < len(unresolved):
        raise ValueError("not enough write slots to cover unresolved spots")
    slots = [(d, copy) for d in range(n_dots) for copy in range(writes_per_dot)]
    available = [True] * len(slots)
    remaining = set(unresolved)
    selected: set[tuple[int, int]] = set()
    load = [0] * n_dots

    while remaining:
        spot = min(
            remaining,
            key=lambda s: (max(bids[d][s] for d in range(n_dots)), s),
        )
        best_slot = None
        best_key = None
        for sl, (dot, _copy) in enumerate(slots):
            if not available[sl]:
                continue
            key = (bids[dot][spot], -sl)
            if best_key is None or key > best_key:
                best_key = key
                best_slot = sl
        if best_slot is None:
            raise RuntimeError("coverage matching failed")
        available[best_slot] = False
        dot, _copy = slots[best_slot]
        selected.add((dot, spot))
        load[dot] += 1
        remaining.remove(spot)

    # Extras: each dot fills remaining slots with its highest-bid unresolved
    # spots not already assigned to it, subject to the voluntary threshold.
    for dot in range(n_dots):
        if load[dot] >= writes_per_dot:
            continue
        candidates = [
            s for s in unresolved
            if (dot, s) not in selected
            and bids[dot][s] >= float(extra_write_threshold)
        ]
        candidates.sort(key=lambda s: (-bids[dot][s], s))
        for spot in candidates[: writes_per_dot - load[dot]]:
            selected.add((dot, spot))
    return selected


class Dot:
    """One independent tiny network with private weights."""

    def __init__(self, cfg: ReferenceConfig, seed: int) -> None:
        self.cfg = cfg
        rng = random.Random(seed)
        V, e, H, W, K, R = (
            cfg.vocab_size, cfg.embed_dim, cfg.hidden_dim,
            cfg.prefix_window, cfg.block_size, cfg.max_rounds,
        )
        D = cfg.view_dim

        def mat(rows: int, cols: int, scale: float) -> list[list[float]]:
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        def vec(size: int, scale: float) -> list[float]:
            return [rng.gauss(0.0, scale) for _ in range(size)]

        self.E = mat(V, e, 0.3)
        self.prefix_tags = mat(W, e, 0.1)
        self.spot_tags = mat(K, e, 0.1)
        self.round_tags = mat(R, e, 0.1)
        self.W_in = mat(H, D, 1.0 / math.sqrt(D))
        self.b_in = vec(H, 0.0)
        self.u_bid = vec(H, 1.0 / math.sqrt(H))
        self.b_bid = 0.0
        self.u_conf = vec(H, 1.0 / math.sqrt(H))
        self.b_conf = 0.0
        self.W_out = mat(e, H, 1.0 / math.sqrt(H))
        self.A = mat(H, H, 1.0 / math.sqrt(H))
        self.B = mat(H, e, 1.0 / math.sqrt(e))
        self.C = mat(H, e, 1.0 / math.sqrt(e))
        self.b_focus = vec(H, 0.0)

    def read(self, belief: Optional[Sequence[float]]) -> list[float]:
        e = self.cfg.embed_dim
        if belief is None:
            return [0.0] * e
        return [math.fsum(p * self.E[v][j] for v, p in enumerate(belief) if p) for j in range(e)]

    def prefix_repr(self, prefix_ids: Sequence[int], prefix_mask: Sequence[bool]) -> list[float]:
        """Order-aware prefix summary.

        ``tagged`` (default): per-position nonlinear features
        ``phi_j = tanh(E[x_j] + P[j])`` are pooled into an order-aware fold and
        concatenated with the last and previous valid position features.
        ``sum`` is the legacy order-blind ablation
        ``tanh(sum_j (E[x_j] + P[j]) / sqrt(L))``.
        """
        e = self.cfg.embed_dim
        zero = [0.0] * e
        if self.cfg.prefix_mode == "sum":
            acc = [0.0] * e
            count = 0
            for j, (tok, valid) in enumerate(zip(prefix_ids, prefix_mask)):
                if not valid:
                    continue
                count += 1
                row = self.E[tok]
                tag = self.prefix_tags[j]
                for q in range(e):
                    acc[q] += row[q] + tag[q]
            scale = 1.0 / math.sqrt(max(1, count))
            return [math.tanh(x * scale) for x in acc]

        phi: list[list[float]] = []
        valid_indices: list[int] = []
        for j, (tok, valid) in enumerate(zip(prefix_ids, prefix_mask)):
            if valid:
                row = self.E[tok]
                tag = self.prefix_tags[j]
                phi.append([math.tanh(row[q] + tag[q]) for q in range(e)])
                valid_indices.append(j)
            else:
                phi.append(zero)
        count = len(valid_indices)
        if count == 0:
            return zero + zero + zero
        scale = 1.0 / math.sqrt(count)
        fold = [
            math.tanh(math.fsum(phi[j][q] for j in valid_indices) * scale)
            for q in range(e)
        ]
        last = list(phi[valid_indices[-1]])
        prev = list(phi[valid_indices[-2]]) if count >= 2 else zero
        return fold + last + prev

    def cell(self, view: Sequence[float]) -> tuple[float, float, list[float]]:
        z = _tanh_vec([a + b for a, b in zip(_matvec(self.W_in, view), self.b_in)])
        bid = _sigmoid(_dot(self.u_bid, z) + self.b_bid)
        conf = _sigmoid(_dot(self.u_conf, z) + self.b_conf)
        g = _matvec(self.W_out, z)
        logits = [_dot(row, g) for row in self.E]
        return bid, conf, _softmax(logits)

    def update_focus(
        self,
        focus: Sequence[float],
        claims: Sequence[tuple[int, float, Sequence[float]]],
        draft_change: Sequence[float],
    ) -> list[float]:
        e, H = self.cfg.embed_dim, self.cfg.hidden_dim
        claim_summary = [0.0] * e
        if claims:
            for spot, w, belief in claims:
                read = self.read(belief)
                tag = self.spot_tags[spot]
                for q in range(e):
                    claim_summary[q] += w * (read[q] + tag[q])
            claim_summary = [x / len(claims) for x in claim_summary]
        ah = _matvec(self.A, focus)
        bc = _matvec(self.B, claim_summary)
        cc = _matvec(self.C, draft_change)
        return [
            math.tanh(ah[q] + bc[q] + cc[q] + self.b_focus[q]) for q in range(H)
        ]


class ReferenceIECNN:
    def __init__(self, cfg: ReferenceConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.dots = [Dot(cfg, cfg.seed * 1009 + d) for d in range(cfg.num_dots)]

    def _prepare_prefix(
        self, prefix_ids: Sequence[int], prefix_mask: Optional[Sequence[bool]]
    ) -> tuple[list[int], list[bool]]:
        ids = list(prefix_ids)
        mask = [True] * len(ids) if prefix_mask is None else [bool(x) for x in prefix_mask]
        if len(ids) != len(mask):
            raise ValueError("prefix_ids and prefix_mask must have equal length")
        if len(ids) > self.cfg.prefix_window:
            ids = ids[-self.cfg.prefix_window:]
            mask = mask[-self.cfg.prefix_window:]
        pad = self.cfg.prefix_window - len(ids)
        return [PAD_ID] * pad + ids, [False] * pad + mask

    def _view(
        self,
        dot: Dot,
        spot: int,
        states: Sequence[SpotState],
        spot_reads: Sequence[Sequence[float]],
        prefix_repr: Sequence[float],
        round_index: int,
        focus: Sequence[float],
    ) -> list[float]:
        K = self.cfg.block_size
        zero = [0.0] * self.cfg.embed_dim
        left = spot_reads[spot - 1] if spot > 0 else zero
        right = spot_reads[spot + 1] if spot + 1 < K else zero
        view: list[float] = list(prefix_repr)
        for k in range(K):
            view.extend(spot_reads[k])
        for st in states:
            view.extend([st.support, st.conflict, 1.0 if st.settled else 0.0])
        view.extend(left)
        view.extend(right)
        view.extend(dot.spot_tags[spot])
        view.extend(dot.round_tags[round_index])
        view.extend(focus)
        st = states[spot]
        view.extend([st.support, st.conflict, 1.0 if st.settled else 0.0])
        if len(view) != self.cfg.view_dim:
            raise AssertionError(f"view dim {len(view)} != {self.cfg.view_dim}")
        return view

    def _draft_change_for_dot(
        self,
        dot: Dot,
        old_states: Sequence[SpotState],
        new_states: Sequence[SpotState],
    ) -> list[float]:
        e = self.cfg.embed_dim
        acc = [0.0] * e
        for old, new in zip(old_states, new_states):
            old_read = dot.read(old.belief)
            new_read = dot.read(new.belief)
            for q in range(e):
                acc[q] += new_read[q] - old_read[q]
        return [x / self.cfg.block_size for x in acc]

    def forward(
        self,
        prefix_ids: Sequence[int],
        prefix_mask: Optional[Sequence[bool]] = None,
    ) -> ReferenceOutput:
        cfg = self.cfg
        N, K, R, m = cfg.num_dots, cfg.block_size, cfg.max_rounds, cfg.writes_per_dot
        ids, mask = self._prepare_prefix(prefix_ids, prefix_mask)
        states = [SpotState() for _ in range(K)]
        focus = [[0.0] * cfg.hidden_dim for _ in range(N)]
        prefix_reprs = [dot.prefix_repr(ids, mask) for dot in self.dots]
        history: list[RoundRecord] = []
        rounds_run = 0

        for r in range(R):
            unresolved = [s for s in range(K) if not states[s].settled]
            if not unresolved:
                break
            rounds_run += 1
            bids = [[0.0] * K for _ in range(N)]
            confs = [[0.0] * K for _ in range(N)]
            beliefs: list[list[list[float]]] = [
                [[] for _ in range(K)] for _ in range(N)
            ]
            for d, dot in enumerate(self.dots):
                spot_reads = [dot.read(st.belief) for st in states]
                for s in unresolved:
                    view = self._view(dot, s, states, spot_reads, prefix_reprs[d], r, focus[d])
                    bid, conf, q = dot.cell(view)
                    bids[d][s], confs[d][s], beliefs[d][s] = bid, conf, q

            writes = coverage_assignment(bids, unresolved, m, cfg.extra_write_threshold)
            claims_by_spot: list[list[Claim]] = [[] for _ in range(K)]
            claims_per_dot: list[list[tuple[int, float, Sequence[float]]]] = [[] for _ in range(N)]
            for d, s in sorted(writes):
                claims_by_spot[s].append(Claim(d, beliefs[d][s], confs[d][s]))
                claims_per_dot[d].append((s, confs[d][s], beliefs[d][s]))

            merge_fn = (
                settle_round
                if cfg.merge_mode == "settlement"
                else settle_round_plain_average
            )
            new_states, _infos = merge_fn(states, claims_by_spot, cfg.settle)
            new_focus: list[list[float]] = []
            for d, dot in enumerate(self.dots):
                change = self._draft_change_for_dot(dot, states, new_states)
                new_focus.append(dot.update_focus(focus[d], claims_per_dot[d], change))
            history.append(
                RoundRecord(
                    round_index=r,
                    unresolved=unresolved,
                    bids=bids,
                    confidences=confs,
                    beliefs=beliefs,
                    writes=sorted(writes),
                    states_after=[st.copy() for st in new_states],
                )
            )
            states = new_states
            focus = new_focus

        if any(st.belief is None for st in states):
            raise RuntimeError("block contains a blank spot after forward; coverage failed")
        final_beliefs = [list(st.belief) for st in states]  # type: ignore[arg-type]
        return ReferenceOutput(
            final_beliefs=final_beliefs,
            final_states=states,
            committed=[commit_token(st) for st in states],
            rounds_run=rounds_run,
            history=history,
        )

    def generate(
        self,
        prefix_ids: Sequence[int],
        max_new_tokens: int,
        *,
        eos_ids: Sequence[int] = (END_ID,),
        temperature: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> list[int]:
        """Generate tokens block by block (docs/learning.md, Section 6).

        Focus resets automatically because each block calls a fresh forward pass.
        The prefix window slides via the last W tokens inside ``forward``.
        ``temperature <= 0`` uses deterministic argmax; otherwise spots are
        sampled from their final beliefs (``rng`` defaults to seed 0).
        """
        if int(max_new_tokens) < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and >= 0")
        stop = set(int(x) for x in eos_ids)
        gen_rng = rng if rng is not None else random.Random(0)
        prefix = [int(x) for x in prefix_ids]
        output: list[int] = []
        while len(output) < int(max_new_tokens):
            result = self.forward(prefix)
            if temperature <= 0.0:
                block = list(result.committed)
            else:
                block = [
                    sample_token(st, gen_rng, temperature)
                    for st in result.final_states
                ]
            for tok in block:
                output.append(tok)
                prefix.append(tok)
                if tok in stop or len(output) >= int(max_new_tokens):
                    return output
        return output
