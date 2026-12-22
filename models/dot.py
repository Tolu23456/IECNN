"""A population of dots with separate weights (spec 01).

All N dots of a region are stored with a leading dot dimension N and computed
with batched matrix operations. The GRU cell is written by hand, because
built-in GRUs cannot hold separate weights per dot.

Per pass p, per dot k, per position t (b, f=batch shape B,T):
    q     = q_k                       (static learned query)       [d_q]
    K_t   = windowed memory keys (built by Region)                  [w, d_q]
    a     = softmax(K_t q / sqrt(d_q), causal window mask applied)  [w]
    c     = a V_t                                                   [d_v]
    u     = [c ; h_pool ; e ; r_p]                              [d_in]
    s'    = GRU_k(u, s)                                             [d_s]
    pi,gamma,trust from s' through the tied embedding E [V, d].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.memory import window_read


ROUND_DIM = 16          # learned pass-index embedding (spec 01)
ERR_DIM = 3             # error feature e (spec 01, section 5)


def gru_input_dim(d_v: int, d_s: int) -> int:
    """d_in = value + pooled opinion + error feature + round signal."""
    return d_v + d_s + ERR_DIM + ROUND_DIM


@dataclass
class DotOutputs:
    log_pi: torch.Tensor        # [B, T, N, V]
    gamma: torch.Tensor         # [B, T, N]
    trust_term: torch.Tensor    # [B, T, N]
    state: torch.Tensor         # [B, T, N, d_s]
    # shared-head mode (Tolu, 2026-11-17: "instead of every dot having its
    # own head they all share one head and only their state differs"):
    # per-dot pre-head hidden states [B, T, N, d]; None when log_pi was
    # materialized (the two are mutually exclusive outputs).
    e_state: torch.Tensor | None = None


def _orth_cols(feat: int, count: int, gen: torch.Generator) -> torch.Tensor:
    """[count, feat] rows that are (near-)orthogonal: distinct dots at init."""
    if count <= feat:
        a = torch.randn(feat, count, generator=gen)
        q_, _ = torch.linalg.qr(a)
        return q_.T
    return torch.randn(count, feat, generator=gen)


def _xavier(in_f: int, out_f: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.empty(in_f, out_f)
    bound = math.sqrt(6.0 / max(in_f + out_f, 1))
    return x.uniform_(-bound, bound, generator=gen)


def _orth(feat: int, out_f: int, gen: torch.Generator) -> torch.Tensor:
    """[feat, out_f] with each of the 3 square blocks orthogonal (recurrent)."""
    if out_f % feat == 0:
        blocks = []
        for _ in range(out_f // feat):
            a = torch.randn(feat, feat, generator=gen)
            q_, _ = torch.linalg.qr(a)
            blocks.append(q_)
        return torch.cat(blocks, dim=1)
    x = torch.empty(feat, out_f)
    return x.normal_(std=1.0 / math.sqrt(feat), generator=gen)


class DotPopulation(nn.Module):
    """N dots in one region, all parameters stacked on a dot axis N.

    `forward` is given a pass index; with share_pass_params=False the pass
    selects its own parameter slice [p] (spec 03, D6). Otherwise parameters
    are shared across passes and the pass index only picks the round signal.
    """

    def __init__(self, n_dots, d, d_q, d_v, d_s, vocab_size,
                 n_passes=3, share_pass_params=True,
                 span=16,
                 seed: int = 0, fast_math: bool = True,
                 cell: str = "gru",
                 in_ln: bool = False,
                 carry_state: bool = False, carry_chunk: int = 8,
                 read_heads: int = 1,
                 no_lag0: bool = False, state_banks: int = 1):
        super().__init__()
        self.N = n_dots
        self.d = d
        self.d_q = d_q
        self.d_v = d_v
        self.d_s = d_s
        self.P = n_passes
        self.span = span
        self.shared = share_pass_params
        self.fast_math = fast_math
        # speed opt 6: "shared_gemm" (default) = tied-head GEMM writes the
        # [f, N, V] layout directly (no permute copy of the [., N, V] head
        # output); "legacy" = the pre-opt-6 [N, f, V] + permute path, kept
        # for the paired A/B bench and as a fallback.
        self.head_layout = "shared_gemm"
        # Rung E12 (Tolu's seclusion mechanism, 2026-11-17): "every token
        # focuses on exactly one token ... since every token knows what they
        # entail they shout really loud so tokens get the ones they need
        # without having to search every other tokens first."
        # "soft" (default) = the original weighted average over the window;
        # "secluded" = each dot commits to exactly ONE token in its window
        # (hard top-1 on the read scores, straight-through backward). Set by
        # Region from model.read_mode; tau_seclusion anneals the soft term.
        self.read_mode = "soft"
        self.tau_seclusion = 1.0
        # Seclusion v2: the straight-through backward only needs the tokens
        # that NEARLY won. seclusion_topk=0 (default) keeps the original
        # full-window softmax; k>0 restricts it to the top-k scores, which
        # cuts the gradient path (and its [f,N,w,d_v] tensors) by w/k and
        # aims the learning signal exactly at the near-miss keys ("shout
        # louder" is a message for the runner-up, not for token 20 back).
        self.ste_topk = 0
        # no_lag0: remove the distance-0 slot from the window read.
        self.no_lag0 = bool(no_lag0)
        self.in_dim = gru_input_dim(d_v, d_s)

        # Recurrence cell. "gru" (default) = the original 3-gate GRU; "lug"
        # = the Lean Update Gate (SRU-style): the only recurrent matrix is
        # DIAGONAL (u * s), so the cell costs one input GEMM of width 2*d_s
        # and NO hidden GEMM — ~2.5x fewer MACs than the GRU:
        #     z = sigmoid(x W_z + u * s + b_z)      (forget/keep gate)
        #     h = tanh(x W_h + b_h)                 (candidate)
        #     s' = (1 - z) h + z s
        # The committee still integrates over passes; only the integrator
        # changed. Selected by model.cell.
        self.cell = str(cell)
        p_layers = 1 if share_pass_params else n_passes   # stacked per-pass depth
        g = torch.Generator().manual_seed(seed)

        self.q = nn.Parameter(torch.stack([_orth_cols(d_q, n_dots, g) for _ in range(p_layers)]))
        # read_heads: several softmax PATTERNS per dot over the SAME window.
        # Each dot currently reads its window with one query, i.e. one softmax
        # over 8 slots, so a dot cannot simultaneously attend to (say) the
        # previous token and the token 6 back. A transformer gets 4 patterns
        # per layer for free. Heads split the existing d_v into H slices —
        # total context width, total value MACs and total ctx size are all
        # unchanged; the only new parameters are (H-1)*d_q per dot, and head 0
        # reuses `self.q`, so H=1 is bit-identical and adds nothing.
        self.read_heads = max(1, int(read_heads))
        if self.read_heads > 1:
            self.q_extra = nn.Parameter(torch.stack([
                _orth_cols(d_q, n_dots * (self.read_heads - 1), g).view(
                    n_dots, self.read_heads - 1, d_q)
                for _ in range(p_layers)]))
        else:
            self.q_extra = None
        # in_ln: LayerNorm over the concatenated cell input. Transformer
        # blocks normalise their input before every sublayer; the cell was
        # fed ctx/h_pool/err/round-emb raw, so at lr 2e-3 the input scale
        # drifted with the read magnitude. Cost: one pass over
        # [f, N, in_dim] (~1e5 elements, <0.3% of a step).
        # carry_state: the dot state RECURS ACROSS POSITIONS instead of
        # resetting at every position. Up to now the cell was applied
        # position-wise (state = learned s0 at every t, all passes), i.e. the
        # dots were a per-position MLP with a committee; the only temporal
        # structure came from the fixed read window.
        # A toy measurement (reset 4.21 vs carry 3.79 bpc) says this reset is
        # worth ~0.4 bpc, which is larger than any mechanism kept so far.
        #
        # Making it exact AND cheap needs one change to the cell: the gate
        # loses its state term,  z = sigmoid(x W_z + b)  instead of
        # z = sigmoid(x W_z + u * s + b), because the latter is non-linear in
        # s and cannot be scanned. The cell then becomes an SRU-style
        # diagonal linear recurrence
        #     s_t = z_t * s_{t-1} + (1 - z_t) * tanh(x_t W_h + b_h)
        # which is affine in s and therefore has an EXACT parallel scan.
        # _carry_scan does it in two levels (carry_chunk positions composed
        # per chunk, then one short loop over chunk carries) with NO division
        # and no cumprod blow-up: within-chunk products have <= carry_chunk
        # factors, so the gate products stay in range.
        self.carry_state = bool(carry_state)
        if self.carry_state and self.cell != "lug":
            raise ValueError(
                "state_carry requires cell='lug' (the only cell with an "
                f"exact carried-state scan); got cell={self.cell!r}")
        self.carry_chunk = int(carry_chunk)
        # Multi-timescale state banks (opt-in prototype, default 1 = exact
        # existing LUG state). The d_s carried channels are partitioned into
        # `state_banks` contiguous banks; each bank has a learned decay-logit
        # prior spanning fast -> slow, added to the carry gate logits. The
        # existing downstream projections (p_out, c_w, g_w) already mix the
        # full state vector, so they act as the learned bank readout with no
        # parameter-shape change. Requires the exact carried LUG scan.
        self.state_banks = int(state_banks)
        if self.state_banks < 1:
            raise ValueError("state_banks must be >= 1")
        if self.state_banks > 1:
            if self.cell != "lug" or not self.carry_state:
                raise ValueError(
                    "state_banks > 1 requires cell='lug' and state_carry=True")
            if d_s % self.state_banks != 0:
                raise ValueError(
                    f"d_s={d_s} must be divisible by state_banks="
                    f"{self.state_banks}")
        n_cell = n_dots
        self.in_ln = (nn.LayerNorm(gru_input_dim(d_v, d_s))
                      if bool(in_ln) else None)
        self.s0 = nn.Parameter(0.02 * torch.randn(p_layers, n_dots, d_s, generator=g))
        if self.cell == "lug":
            self.w_ih = None
            self.b_ih = None
            self.w_hh = None
            self.w_ih_lug = nn.Parameter(torch.stack(
                [torch.stack([_xavier(self.in_dim, 2 * d_s, g)
                              for _ in range(n_cell)]) for _ in range(p_layers)]))
            self.b_lug = nn.Parameter(torch.zeros(p_layers, n_cell, 2 * d_s))
            # diagonal recurrence gain, init 0.5 so the gate starts ~0.5
            self.u_lug = nn.Parameter(torch.full((p_layers, n_cell, d_s), 0.5))
            # Learned per-bank decay-logit prior. Init logits span fast
            # (sigmoid(-4) ~= 0.018, ~1-token memory) to slow
            # (sigmoid(4) ~= 0.982, ~55-token memory over span=64). None when
            # state_banks == 1 so the baseline state_dict is unchanged.
            self.state_decay_logit = None
            if self.state_banks > 1:
                init = torch.linspace(-4.0, 4.0, self.state_banks)
                self.state_decay_logit = nn.Parameter(
                    init.view(1, 1, -1).repeat(p_layers, n_dots, 1))
        else:
            self.w_ih = nn.Parameter(torch.stack(
                [torch.stack([_xavier(self.in_dim, 3 * d_s, g) for _ in range(n_dots)]) for _ in range(p_layers)]))
            self.b_ih = nn.Parameter(torch.zeros(p_layers, n_dots, 3 * d_s))
            self.w_hh = nn.Parameter(torch.stack(
                [torch.stack([_orth(d_s, 3 * d_s, g) for _ in range(n_dots)]) for _ in range(p_layers)]))
            self.w_ih_lug = self.b_lug = self.u_lug = None
            self.state_decay_logit = None
        self.p_out = nn.Parameter(torch.stack(
                [torch.stack([_xavier(d_s, d, g) for _ in range(n_dots)]) for _ in range(p_layers)]))
        self.c_w = nn.Parameter(0.1 * torch.randn(p_layers, n_dots, d_s, generator=g))
        self.c_b = nn.Parameter(torch.zeros(p_layers, n_dots))
        self.g_w = nn.Parameter(0.1 * torch.randn(p_layers, n_dots, d_s, generator=g))
        self.g_b = nn.Parameter(torch.zeros(p_layers, n_dots))
        self.round_emb = nn.Embedding(max(n_passes, 1), ROUND_DIM)
        nn.init.normal_(self.round_emb.weight, std=0.02)


    def _sel(self, pass_idx: int, t: torch.Tensor) -> torch.Tensor:
        """[p_layers, N, ...] -> current pass's slice (or layer 0 when shared)."""
        return t[0 if self.shared else pass_idx]

    def _bank_decay_bias(self, pass_idx: int, n_dots: int) -> torch.Tensor | None:
        """Per-channel gate-logit bias for the multi-timescale banks."""
        if self.state_decay_logit is None:
            return None
        bank_zero = self._sel(pass_idx, self.state_decay_logit)   # [N, R]
        bank_dim = self.d_s // self.state_banks
        return bank_zero.repeat_interleave(bank_dim, dim=-1).unsqueeze(0)

    def _secluded_ctx(self, scores: torch.Tensor, wv: torch.Tensor) -> torch.Tensor:
        """Tolu's seclusion mechanism: each dot commits to exactly ONE token
        in its window and reads only that token's value (rung E12).

        scores [f, N, w] (already sqrt(d_q)-scaled and validity-masked),
        wv [f, w, d_v]. Forward = the hard pick (argmax token's value, no
        average over the other w-1 tokens). Backward = the soft gradient:
        straight-through, so near-miss tokens keep learning their keys —
        the 'shouting' part of the mechanism (a token's key is what makes
        it findable; the soft term is what tells it how loud to shout).
        """
        idx = scores.argmax(-1)                                    # [f, N]
        ctx_hard = wv.gather(
            1, idx.unsqueeze(-1).expand(-1, -1, wv.shape[-1]))      # [f, N, d_v]
        k = self.ste_topk if self.ste_topk > 0 else scores.shape[-1]
        k = min(k, scores.shape[-1])
        if k < scores.shape[-1]:
            topv, topi = scores.topk(k, dim=-1)                     # [f, N, k]
            attn_soft = torch.nan_to_num(
                F.softmax(topv / self.tau_seclusion, dim=-1), nan=0.0)
            wv_k = (wv.unsqueeze(1)
                    .expand(-1, scores.shape[1], -1, -1)
                    .gather(2, topi.unsqueeze(-1)
                            .expand(-1, -1, -1, wv.shape[-1])))     # [f, N, k, d_v]
            ctx_soft = (attn_soft.unsqueeze(-1) * wv_k).sum(-2)    # [f, N, d_v]
        else:
            attn_soft = torch.nan_to_num(
                F.softmax(scores / self.tau_seclusion, dim=-1), nan=0.0)
            ctx_soft = torch.matmul(attn_soft.unsqueeze(-2),
                                    wv.unsqueeze(1)).squeeze(-2)    # [f, N, d_v]
        return ctx_hard + (ctx_soft - ctx_soft.detach())

    # ----- exact cross-position state scan ---------------------------------
    def _carry_scan(self, a: torch.Tensor, bb: torch.Tensor,
                    s_init: torch.Tensor) -> torch.Tensor:
        """Exact s_t = a_t * s_{t-1} + b_t for t = 0..T-1, s_{-1} = s_init.

        Two-level scan: compose the affine map inside each chunk of C
        positions (C-1 steps over the whole chunk batch), then one short
        sequential pass over the K = T/C chunk carries, then broadcast each
        position's own A_i / B_i against its chunk's incoming state. Total
        sequential depth C-1 + K instead of T, and every step is a tiny
        elementwise op on [B, K, N, d_s].

        No division anywhere (unlike the usual cumprod/cumprod-ratio trick,
        which loses all precision once the running product underflows), and
        the products never span more than C gates.
        """
        b, t, n, d = a.shape
        c = max(1, min(int(self.carry_chunk), t))
        pad = (-t) % c
        if pad:
            a = F.pad(a, (0, 0, 0, 0, 0, pad))
            bb = F.pad(bb, (0, 0, 0, 0, 0, pad))
        t2 = t + pad
        k = t2 // c
        a = a.reshape(b, k, c, n, d)
        bb = bb.reshape(b, k, c, n, d)

        # s_i = A_i * s_in + B_i  (exact affine prefix inside the chunk)
        As = [a[:, :, 0]]
        Bs = [bb[:, :, 0]]
        for i in range(1, c):
            As.append(As[-1] * a[:, :, i])
            Bs.append(Bs[-1] * a[:, :, i] + bb[:, :, i])
        A = torch.stack(As, dim=2)                                  # [b,k,c,n,d]
        Bv = torch.stack(Bs, dim=2)

        # chunk carries: K sequential steps on [b,n,d]
        carry = s_init
        prev = []
        for j in range(k):
            prev.append(carry)
            carry = A[:, j, c - 1] * carry + Bv[:, j, c - 1]
        prev = torch.stack(prev, dim=1)                              # [b,k,n,d]

        s = A * prev.unsqueeze(2) + Bv                               # broadcast
        return s.reshape(b, t2, n, d)[:, :t]

    def initial_state(self, batch_shape) -> torch.Tensor:
        """Broadcast learned s0 to [*batch_shape, N, d_s] for pass 1.

        States reset every position (clarification C1), so pass 1 always
        starts from the learned s0, independent of history.
        """
        s0 = self._sel(0, self.s0)                                  # [N, d_s]
        return s0.expand(*batch_shape, self.N, self.d_s).contiguous()

    # ----- one pass --------------------------------------------------------
    def forward(self, wind_k, wind_v, valid_mask, h_pool, err_feat,
                round_idx: int, state, emb_table,
                attn_cache: dict | None = None,
                want_log_pi: bool = True,
                want_e_state: bool = True,
                *, k_rows=None, v_rows=None, rel_weight=None,
                fused_backend: str = "python") -> DotOutputs:
        """One pass for all dots at all positions simultaneously.

        wind_k    [B, T, w, d_q]   windowed, rel-distance-added keys
        wind_v    [B, T, w, d_v]   windowed values
        valid_mask [T, w] bool     True = row exists (t - j < w and j >= 0)
        h_pool    [B, T, N, d_s]   previous pass's pooled opinion (0 at pass 1)
        err_feat  [B, T, N, 3]     error feature (0 at pass 1)
        state     [B, T, N, d_s]   s_prev
        emb_table [V, d]           tied embedding, shared by the whole model
        attn_cache dict           speed opt 7: when shared pass params make
                                  the attention block IDENTICAL across passes,
                                  the caller passes a fresh dict per
                                  region-forward and pass 1 stores ctx; later
                                  passes reuse it (gradients accumulate
                                  identically).

        Fused-read path: pass ``k_rows``/``v_rows`` (compact projected rows)
        and ``rel_weight`` instead of windowed tensors; ``wind_k``/``wind_v``
        are then ignored.
        """
        if getattr(self, "fast_math", True):
            return self._forward_fast(
                wind_k, wind_v, valid_mask, h_pool,
                err_feat, round_idx, state, emb_table,
                attn_cache, want_log_pi, want_e_state,
                k_rows=k_rows, v_rows=v_rows, rel_weight=rel_weight,
                fused_backend=fused_backend)
        if k_rows is not None:
            raise ValueError(
                "fused window read requires fast_dot_math=True")
        return self._forward_reference(wind_k, wind_v, valid_mask, h_pool,
                                       err_feat, round_idx, state, emb_table,
                                       want_log_pi, want_e_state)

    # the einsum-per-op version, kept for the equivalence test and as a
    # reference implementation of spec 01 (slower: einsum re-plans paths the
    # kernel cannot fuse into batched GEMMs)
    def _forward_reference(self, wind_k, wind_v, valid_mask, h_pool, err_feat,
                           round_idx: int, state, emb_table,
                           want_log_pi: bool = True,
                           want_e_state: bool = True) -> DotOutputs:
        b, t, w = wind_k.shape[0], wind_k.shape[1], wind_k.shape[2]
        n = self.N
        device = wind_k.device

        # ---- queries + reads ---------------------------------------------
        scores = torch.einsum("bfwj,nj->bfnw", wind_k,
                              self._sel(round_idx, self.q))
        scores = scores / math.sqrt(self.d_q)
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask[None, :, None, :], float("-inf"))
        if self.no_lag0 and w > 1:
            scores = scores.masked_fill(
                torch.arange(w, device=scores.device) == w - 1, float("-inf"))
        if self.read_mode == "secluded":
            if wind_v.dim() == 5:
                raise ValueError("secluded read is incompatible with independent dot values")
            ctx = self._secluded_ctx(
                scores.reshape(b * t, self.N, w),
                wind_v.reshape(b * t, w, self.d_v)).reshape(
                b, t, self.N, self.d_v)
        else:
            attn = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)    # [B, T, N, w]
            if wind_v.dim() == 5:
                ctx = torch.einsum("btnw,btwnv->btnv", attn, wind_v)
            else:
                ctx = torch.matmul(attn.unsqueeze(-2), wind_v.unsqueeze(-3)).squeeze(-2)  # [B, T, N, d_v]

        # ---- GRU step (all dots at once) ----------------------------------
        parts = [ctx, h_pool, err_feat,
                 self.round_emb.weight[round_idx].expand(b, t, self.N, ROUND_DIM)]
        x = torch.cat(parts, dim=-1)                                    # [B, T, N, d_in]

        if self.cell == "lug":
            g2 = torch.einsum("bfni,niq->bfnq", x,
                              self._sel(round_idx, self.w_ih_lug))
            g2 = g2 + self._sel(round_idx, self.b_lug)
            iz, ih = g2.chunk(2, dim=-1)
            if self.carry_state:
                # reference: the same recurrence written as the naive
                # per-position loop (slow, obviously correct; used by the
                # equivalence test against _carry_scan).
                ib = self._bank_decay_bias(round_idx, self.N)
                z = torch.sigmoid(iz if ib is None else iz + ib)
                hh = torch.tanh(ih)
                s = state[:, 0]
                outs = []
                for tt in range(t):
                    s = (1.0 - z[:, tt]) * hh[:, tt] + z[:, tt] * s
                    outs.append(s)
                s_new = torch.stack(outs, dim=1)
            else:
                z = torch.sigmoid(
                    iz + self._sel(round_idx, self.u_lug) * state)
                s_new = (1.0 - z) * torch.tanh(ih) + z * state
        else:
            in_gates = torch.einsum("bfni,niq->bfnq", x, self._sel(round_idx, self.w_ih))
            hid_gates = torch.einsum("bfnd,ndq->bfnq", state, self._sel(round_idx, self.w_hh))
            in_gates = in_gates + self._sel(round_idx, self.b_ih)
            iz, ir, inet = in_gates.chunk(3, dim=-1)
            hz, hr, hnet = hid_gates.chunk(3, dim=-1)
            z = torch.sigmoid(iz + hz)
            r = torch.sigmoid(ir + hr)
            n_t = torch.tanh(inet + r * hnet)                           # r-gated candidate
            s_new = (1.0 - z) * n_t + z * state

        # ---- heads --------------------------------------------------------
        gamma = torch.einsum("bfnd,nd->bfn", s_new, self._sel(round_idx, self.c_w)) \
            + self._sel(round_idx, self.c_b)
        trust = torch.einsum("bfnd,nd->bfn", s_new, self._sel(round_idx, self.g_w)) \
            + self._sel(round_idx, self.g_b)
        if not want_log_pi and not want_e_state:
            # lean pass: neither the per-dot vocab head nor the pooled hidden
            # state is needed on this pass — skip p_out entirely.
            return DotOutputs(log_pi=None, gamma=gamma, trust_term=trust,
                              state=s_new, e_state=None)
        e_state = torch.einsum("bfnd,ndm->bfnm", s_new,
                               self._sel(round_idx, self.p_out))

        if not want_log_pi:
            # shared-head mode: no per-dot vocab head — the region pools
            # e_state in hidden space and runs ONE shared head (Tolu).
            return DotOutputs(log_pi=None, gamma=gamma, trust_term=trust,
                              state=s_new, e_state=e_state)
        logits = torch.einsum("bfnm,vm->bfnv", e_state, emb_table)
        log_pi = F.log_softmax(logits, dim=-1)
        return DotOutputs(log_pi=log_pi, gamma=gamma, trust_term=trust, state=s_new,
                          e_state=e_state)

    # the optimized twin: same math, same op ORDER within each vector op, but
    # the three heavy contractions (GRU in-gates, GRU hidden gates, tied head)
    # run as plain batched GEMMs over a merged [B*T, N] layout. Differences
    # vs the reference are last-bit floating-point (summation order inside a
    # GEMM); pinned by test_pyi_fast_math_matches_reference.
    def _forward_fast(self, wind_k, wind_v, valid_mask, h_pool, err_feat,
                      round_idx: int, state, emb_table,
                      attn_cache: dict | None = None,
                      want_log_pi: bool = True,
                      want_e_state: bool = True,
                      *, k_rows=None, v_rows=None, rel_weight=None,
                      fused_backend: str = "python") -> DotOutputs:
        fused = k_rows is not None
        if fused:
            if wind_k is not None or wind_v is not None:
                raise ValueError("pass either windowed tensors or compact rows")
            if v_rows is None or rel_weight is None:
                raise ValueError("fused read needs k_rows, v_rows and rel_weight")
            if (self.read_heads != 1 or self.q_extra is not None
                    or self.no_lag0 or self.read_mode != "soft"):
                raise ValueError(
                    "fused window read supports only single-head soft read "
                    "with no_lag0=False")
            if k_rows.shape[0:2] != v_rows.shape[0:2]:
                raise ValueError("k_rows and v_rows must share [B,T]")
            b, t = k_rows.shape[0], k_rows.shape[1]
            w = int(rel_weight.shape[0])
            f = b * t
            n = self.N
            device = k_rows.device
            dt = k_rows.dtype
            wk = wv = None
        else:
            b, t, w = wind_k.shape[0], wind_k.shape[1], wind_k.shape[2]
            f = b * t
            n = self.N
            device = wind_k.device
            dt = wind_k.dtype

            # per-dot keys (k_residual) add an N axis: [f, w, N, d_q]; the
            # shared read stays exactly [f, w, d_q] so flags-off is bit-identical.
            if wind_k.dim() == 5:
                wk = wind_k.reshape(f, w, n, self.d_q)                   # [f,w,N,d_q]
            else:
                wk = wind_k.reshape(f, w, self.d_q)                      # [f, w, d_q]
            if wind_v.dim() == 5:
                wv = wind_v.reshape(f, w, n, self.d_v)                   # [f,w,N,d_v]
            else:
                wv = wind_v.reshape(f, w, self.d_v)                      # [f,w,d_v]

        # ---- queries + reads ---------------------------------------------
        # speed opt 7 (Tolu's "don't compute the same op twice"): with shared
        # pass params + static queries the whole attention block is
        # bit-identical on every pass — compute it ONCE per region-forward
        # (pass 1 stores ctx in the caller's fresh cache dict) and reuse it
        # on later passes. Gradients accumulate identically: the same shared
        # nodes receive the sum of all pass contributions, exactly like three
        # separate recomputations summed. Only valid when the caller feeds
        # one cache dict with the same wind_k/wind_v/valid + q (region
        # forward does; per-call dicts never leak across steps).
        cacheable = attn_cache is not None
        cache_hit = cacheable and "ctx" in attn_cache
        if cache_hit:
            ctx = attn_cache["ctx"]                                     # [f, N, d_v]
        elif fused:
            q = self._sel(round_idx, self.q)                            # [N, d_q]
            ctx = window_read(
                k_rows, v_rows, q, rel_weight, self.span,
                backend=fused_backend)                                  # [B,T,N,d_v]
            ctx = ctx.reshape(f, n, self.d_v)
            if cacheable:
                attn_cache["ctx"] = ctx
        elif (self.q_extra is not None
              and self.read_mode != "secluded"):
            # multi-head read: H independent slot distributions per dot, each
            # over the SAME window, contracting its own d_v/H value slice.
            # Free in MACs and in context width; only (H-1)*d_q new params.
            q_all = torch.cat([self._sel(round_idx, self.q).unsqueeze(1),
                               self._sel(round_idx, self.q_extra)], dim=1)
            d_vh = self.d_v // self.read_heads
            wv_h = wv.view(f, w, self.read_heads, d_vh)
            vm = None
            if valid_mask is not None:
                vm = valid_mask.unsqueeze(0).expand(b, t, w).reshape(f, 1, w)
            heads = []
            for h in range(self.read_heads):
                sc = torch.tensordot(wk, q_all[:, h], dims=([2], [1]))
                sc = sc.permute(0, 2, 1) / math.sqrt(self.d_q)        # [f, N, w]
                if vm is not None:
                    sc = sc.masked_fill(~vm, float("-inf"))
                a = torch.nan_to_num(F.softmax(sc, dim=-1), nan=0.0)
                heads.append(torch.bmm(a, wv_h[:, :, h]))             # [f,N,d_vh]
            ctx = torch.cat(heads, dim=-1)                            # [f,N,d_v]
            if cacheable:
                attn_cache["ctx"] = ctx
        else:
            if wk.dim() == 4:
                # per-dot keys: each dot contracts against its own key stream.
                scores = torch.einsum("fwnj,nj->fnw", wk,
                                      self._sel(round_idx, self.q))
            else:
                # one GEMM: [f*w, d_q] @ [d_q, N] -> [f, w, N]
                scores = torch.tensordot(wk, self._sel(round_idx, self.q),
                                         dims=([2], [1]))
                scores = scores.permute(0, 2, 1)                    # [f, N, w]
            scores = scores / math.sqrt(self.d_q)
            if valid_mask is not None:
                vm = valid_mask.unsqueeze(0).expand(b, t, w).reshape(f, 1, w)
                scores = scores.masked_fill(~vm, float("-inf"))         # [f, N, w]
            if self.no_lag0 and w > 1:
                scores = scores.masked_fill(
                    torch.arange(w, device=scores.device) == w - 1, float("-inf"))
            if self.read_mode == "secluded":
                if wv.dim() == 4:
                    raise ValueError("secluded read is incompatible with independent dot values")
                ctx = self._secluded_ctx(scores, wv)                    # [f, N, d_v]
            else:
                attn = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)  # [f, N, w]
                # ONE bmm over f groups of [N, w] @ [w, d_v]. The obvious
                # attn.unsqueeze(-2) @ wv.unsqueeze(1) form makes torch
                # broadcast it into f*N separate [1, w] @ [w, d_v] GEMMs
                # (2048 of them at B=8/T=64/N=4) — measured as the single
                # largest bmm in the step profile.
                if wv.dim() == 4:
                    ctx = torch.einsum("fnw,fwnv->fnv", attn, wv)
                else:
                    ctx = torch.bmm(attn, wv)                          # [f, N, d_v]
            if cacheable:
                attn_cache["ctx"] = ctx

        # ---- GRU step (batched GEMM per dot over merged [B*T]) ------------
        parts = [ctx, h_pool.reshape(f, n, self.d_s), err_feat.reshape(f, n, 3),
                 self.round_emb.weight[round_idx].expand(f, n, -1)]
        x = torch.cat(parts, dim=-1)                                    # [f, N, d_in]
        if self.in_ln is not None:
            x = self.in_ln(x)

        s_f = state.reshape(f, n, self.d_s)
        if self.cell == "lug":
            # Lean Update Gate: ONE input GEMM of width 2*h, diagonal
            # recurrence (u * s), no hidden GEMM.
            g2 = torch.bmm(x.transpose(0, 1),
                           self._sel(round_idx, self.w_ih_lug))  # [N, f, 2h]
            g2 = (g2.transpose(0, 1)
                  + self._sel(round_idx, self.b_lug).unsqueeze(0))
            iz, ih = g2.chunk(2, dim=-1)
            if self.carry_state:
                # SRU-form gate (no state term: it is what makes the scan
                # exact) + cross-position carry. Multi-timescale banks add a
                # learned per-bank decay-logit bias before the sigmoid.
                ib = self._bank_decay_bias(round_idx, n)
                if ib is not None:
                    iz = iz + ib
                z = torch.sigmoid(iz).reshape(b, t, n, self.d_s)
                hh = torch.tanh(ih).reshape(b, t, n, self.d_s)
                s_new = self._carry_scan(
                    z, (1.0 - z) * hh, state.reshape(b, t, n, self.d_s)[:, 0]
                ).reshape(f, n, self.d_s)
            else:
                z = torch.sigmoid(iz + self._sel(round_idx, self.u_lug).unsqueeze(0) * s_f)
                s_new = (1.0 - z) * torch.tanh(ih) + z * s_f                # [f, N, d_s]
        else:
            w_ih_b = self._sel(round_idx, self.w_ih)                    # [N, in, 3h]
            in_gates = torch.bmm(x.transpose(0, 1), w_ih_b)             # [N, f, 3h]
            hid_gates = torch.bmm(s_f.transpose(0, 1),                  # [N, f, d_s]
                                  self._sel(round_idx, self.w_hh))      # [N, d_s, 3h]
            in_gates = (in_gates.transpose(0, 1)                        # [f, N, 3h]
                        + self._sel(round_idx, self.b_ih).unsqueeze(0))
            h3 = hid_gates.transpose(0, 1)                              # [f, N, 3h] (view)
            iz, ir, inet = in_gates.chunk(3, dim=-1)
            hz, hr, hnet = h3.chunk(3, dim=-1)
            z = torch.sigmoid(iz + hz)
            r = torch.sigmoid(ir + hr)
            n_t = torch.tanh(inet + r * hnet)
            s_new = (1.0 - z) * n_t + z * s_f                           # [f, N, d_s]

        # ---- heads --------------------------------------------------------
        # speed opt 6 (Tolu's "don't move data around" hint): with
        # head_layout="shared_gemm" the tied-head GEMM writes the [f, N, V]
        # layout directly — the legacy path wrote [N, f, V] and then paid a
        # FULL permute+reshape copy of the [B, T, N, V] log-probs (~134 MB in
        # bf16 at the bench shape) on every region-pass, forward AND
        # backward. The small [., ., d_s]-scale transpose stays; the big
        # tensor is only ever written once, by the GEMM, in final layout.
        # Same math; only GEMM reassociation differs (last bits).
        gamma = torch.einsum("fnd,nd->fn", s_new, self._sel(round_idx, self.c_w)) \
            + self._sel(round_idx, self.c_b).unsqueeze(0)
        trust = torch.einsum("fnd,nd->fn", s_new, self._sel(round_idx, self.g_w)) \
            + self._sel(round_idx, self.g_b).unsqueeze(0)
        if not want_log_pi and not want_e_state:
            # lean pass: the region only needs gamma/trust (weighting) and
            # the state — skip the p_out projection entirely.
            return DotOutputs(log_pi=None, gamma=gamma.reshape(b, t, n),
                              trust_term=trust.reshape(b, t, n),
                              state=s_new.reshape(b, t, n, self.d_s),
                              e_state=None)
        # [N, f, d_s] @ ([N, d_s, d] or [d_s, d]) -> [N, f, d]
        e_state = torch.matmul(s_new.transpose(0, 1),
                               self._sel(round_idx, self.p_out))
        if not want_log_pi:
            # shared-head mode: no per-dot vocab head — the region pools
            # e_state in hidden space and runs ONE shared head (Tolu).
            e_state = e_state.permute(1, 0, 2).reshape(b, t, n, self.d)
            return DotOutputs(log_pi=None, gamma=gamma.reshape(b, t, n),
                              trust_term=trust.reshape(b, t, n),
                              state=s_new.reshape(b, t, n, self.d_s),
                              e_state=e_state)
        if self.head_layout == "shared_gemm":
            e_state_btnd = e_state.transpose(0, 1).reshape(f * n, self.d)  # small copy
            logits = e_state_btnd.matmul(emb_table.t())                # [f*N, V]
            log_pi = F.log_softmax(logits, dim=-1).reshape(b, t, n, -1)  # view only
            e_state_out = e_state_btnd.reshape(b, t, n, self.d)
        else:
            logits = torch.matmul(e_state, emb_table.t())              # [N, f, V]
            log_pi = F.log_softmax(logits, dim=-1).permute(1, 0, 2)    # [f, N, V]
            log_pi = log_pi.reshape(b, t, n, -1)                       # [B, T, N, V]
            e_state_out = e_state.permute(1, 0, 2).reshape(b, t, n, self.d)
        return DotOutputs(log_pi=log_pi,
                          gamma=gamma.reshape(b, t, n),
                          trust_term=trust.reshape(b, t, n),
                          state=s_new.reshape(b, t, n, self.d_s),
                          e_state=e_state_out)
