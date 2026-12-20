"""One region: N dots, P passes, weights, consensus, summary (spec 03).

The parameters are shared across passes (D6); the round signal, the carried
state, the pooled opinion and the error feature give each pass its behavior.
The consensus machinery lives in `consensus.py` (label-free, C2).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import consensus
from models.dot import DotPopulation
from models.memory import gather_windows

_COMPILED_CORE = None
_COMPILE_MODE = None


def _compiled_consensus_core(*args, mode=None):
    """Lazily compiled consensus_core (torch.compile/inductor). The whole
    per-pass [., N, V] chain — exp, leave-one-out, JS identity, scores,
    trust, floor-softmax, error features, matmul pooling — as one graph so
    inductor can fuse the bandwidth-bound elementwise chain. dynamic=False:
    shapes are fixed per config; recompiles only on (rare) shape changes.

    mode (GPU speed pack, 2026-11-15): None = default inductor; "cuda_graphs"
    wraps the compiled core in torch.cuda.graphs-style reduce-overhead
    (kills kernel-launch overhead — the suspected bottleneck on small-SM
    GPUs like the T4); "max-autotune-no-cudnn" = inductor autotuning.
    """
    global _COMPILED_CORE, _COMPILE_MODE
    if _COMPILED_CORE is None or _COMPILE_MODE != mode:
        kw = {}
        if mode == "cuda_graphs":
            kw["mode"] = "reduce-overhead"
        elif mode:
            kw["mode"] = mode
        _COMPILED_CORE = torch.compile(consensus.consensus_core,
                                       dynamic=False, fullgraph=False, **kw)
        _COMPILE_MODE = mode
    return _COMPILED_CORE(*args)


def _reject_removed_mechanism_keys(m: dict) -> None:
    """Fail loudly when an old config still requests a deleted shortcut.

    These mechanisms were physically removed from IECNN rather than kept as
    dormant branches. A config that still turns one on must not silently
    degrade into the baseline.
    """
    active = []
    bool_keys = (
        "suffix_copy_global", "suffix_copy_ext4", "suffix_copy_slope",
        "id_lags", "query_from_input", "query_per_dot", "dynamic_query",
        "global_read", "global_exact", "global_linear", "gla",
        "global_decay", "break_scan", "input_res", "dot_dist_bias",
        "dist_bias", "use_messages", "share_cell", "pool_first",
        "share_out", "head_skip",
    )
    for key in bool_keys:
        if bool(m.get(key, False)):
            active.append(key)
    for key in ("suffix_copy", "suffix_copy_vote", "ngram_bias", "k_lag",
                "q_shift", "slot_slots", "id_dim"):
        try:
            if int(m.get(key, 0) or 0) > 0:
                active.append(key)
        except (TypeError, ValueError):
            active.append(key)
    if str(m.get("suffix_copy_ks", "") or "").strip():
        active.append("suffix_copy_ks")
    if int(m.get("global_decay_k", 1) or 1) != 1:
        active.append("global_decay_k")
    if int(m.get("suffix_copy_extra_cap", 8) or 8) != 8:
        active.append("suffix_copy_extra_cap")
    if float(m.get("suffix_copy_mix_cap", 0.7) or 0.7) != 0.7:
        active.append("suffix_copy_mix_cap")
    if int(m.get("slot_dim", 32) or 32) != 32:
        active.append("slot_dim")
    if float(m.get("slot_decay", 0.5) or 0.5) != 0.5:
        active.append("slot_decay")
    if int(m.get("window_local", 6) or 6) != 6:
        active.append("window_local")
    if (int(m.get("message_dim", 16) or 16) != 16
            or str(m.get("message_topology", "ring") or "ring") != "ring"
            or int(m.get("ring_radius", 2) or 2) != 2
            or float(m.get("message_dropout", 0.2) or 0.2) != 0.2):
        active.append("message_*")
    if str(m.get("read_schedule", "mix") or "mix") != "mix":
        active.append("read_schedule")
    if str(m.get("scan_mode", "cumsum") or "cumsum") != "cumsum":
        active.append("scan_mode")
    if str(m.get("window_mode", "contiguous") or "contiguous") != "contiguous":
        active.append("window_mode")
    if "window_reach" in m:
        active.append("window_reach")
    if active:
        raise ValueError(
            "removed IECNN mechanisms are no longer available; delete these "
            "model config keys: " + ", ".join(sorted(set(active))))


class Region(nn.Module):
    """Rung-building block. One region reads a fixed window of memory rows."""

    def __init__(self, region_index: int, config: dict, vocab_size: int):
        super().__init__()
        m = config["model"]
        d = int(m.get("d", 128)); d_q = int(m.get("d_q", 32))
        d_v = int(m.get("d_v", 64)); d_s = int(m.get("d_s", 128))
        self.index = region_index
        self.d = d; self.d_q = d_q; self.d_v = d_v; self.d_s = d_s
        self.span = int((m.get("spans") or [256])[region_index % len(m.get("spans") or [256])])
        self.n_dots = int(m.get("n_dots", 8))
        _reject_removed_mechanism_keys(m)
        self.clean_mode = bool(m.get("clean_mode", False))
        self.independent_dots = bool(m.get("independent_dots", False))
        if self.clean_mode:
            # A clean result must give every dot enough representational room
            # to learn temporal structure, not merely pass shape checks. These
            # conservative floors define the research lane; smaller cells
            # belong in explicit ablation configurations.
            minimums = {"d": 128, "d_q": 32, "d_v": 64, "d_s": 128}
            actuals = {"d": d, "d_q": d_q, "d_v": d_v, "d_s": d_s}
            undersized = [
                f"{name}={actuals[name]}<{minimums[name]}"
                for name in minimums if actuals[name] < minimums[name]
            ]
            if undersized:
                raise ValueError(
                    "clean_mode requires research-capacity dot dimensions: "
                    + ", ".join(undersized))
            # The clean lane is deliberately strict: it must learn from UBM
            # representations and causal learned memory, never from an exact
            # identity/pointer channel or a hand-built residual shortcut.
            forbidden = {
                "reference_dot_math": not bool(m.get("fast_dot_math", True)),
                "non_soft_read": str(m.get("read_mode", "soft")) != "soft",
                "multi_read_heads": int(m.get("read_heads", 1)) > 1,
                "hidden_head": str(m.get("head_mode", "prob")) != "prob",
                "verifier": bool(m.get("verifier", False)),
                "reread": int(m.get("reread", 0) or 0) > 0,
                "k_residual": int(m.get("k_residual", 0) or 0) > 0,
                "read_ln": bool(m.get("read_ln", False)),
                "head_ln": bool(m.get("head_ln", False)),
                "head_last_only": bool(m.get("head_last_only", False)),
                "interleave": bool(m.get("interleave", False)),
                "gate_agree": bool(m.get("gate_agree", False)),
                "head_untied": bool(m.get("head_untied", False)),
                "head_rank": int(m.get("head_rank", 0) or 0) > 0,
                "no_lag0": bool(m.get("no_lag0", False)),
                "head_post": int(m.get("head_post", 0) or 0) > 0,
                "post_glu": bool(m.get("post_glu", False)),
            }
            active = [name for name, on in forbidden.items() if on]
            if active:
                raise ValueError(
                    "clean_mode forbids shortcut/shared-channel flags: "
                    + ", ".join(active))
            self.independent_dots = True
        self.n_passes = int(m.get("n_passes", 3))
        self.use_weights = bool(m.get("use_weights", True))
        self.pooling = m.get("pooling", "log_linear")
        self.rho = float(config.get("consensus", {}).get("rho", 0.5))
        self.kappa = float(config.get("consensus", {}).get("kappa", 0.7))
        # Opt-in balanced consensus (2026-12-19): a label-free, detached
        # usage controller on the per-pass routing logits. A single dot often
        # absorbs most of the region's weight (the clean long run averaged
        # effective_dots=1.55 of 4); this adds a learned per-pass/dot logit
        # offset that is nudged opposite to observed usage. It assigns no
        # roles, uses no labels, and is inert at step 0 (bias starts at zero).
        # Off by default, so existing checkpoints/state_dicts are unchanged.
        self.balanced_consensus = bool(m.get("balanced_consensus", False))
        self.balance_rate = float(
            config.get("consensus", {}).get("balance_rate", 0.001))
        self.balance_clip = float(
            config.get("consensus", {}).get("balance_clip", 5.0))
        # speed goal round 2: fuse the per-pass [., N, V] consensus chain
        # with torch.compile (training.compile_consensus: true). Default OFF
        # — eager stays the bit-for-bit reference path.
        self.compile_consensus = bool(config.get("training", {})
                                      .get("compile_consensus", False))
        # GPU speed pack (2026-11-15): torch.compile mode for the fused core
        # ("cuda_graphs" -> reduce-overhead, i.e. CUDA graphs, for
        # launch-bound small-SM GPUs; any other string passes to inductor).
        self.compile_mode = str(config.get("training", {})
                                .get("compile_mode", "")) or None
        # torch 2.14 removed "max-autotune-no-cudnn" (renamed to
        # "max-autotune-no-cudagraphs") — map it so configs work on both.
        if self.compile_mode == "max-autotune-no-cudnn":
            self.compile_mode = "max-autotune-no-cudagraphs"
        self.hard_top_m = int(m.get("hard_top_m", 4))
        self.share_pass_params = bool(m.get("share_pass_params", True))
        # Accept both the internal/arm key (`cell_ln`) and the clean-lane
        # config spelling (`in_ln`). Conflicting aliases must not silently
        # pick one.
        if ("cell_ln" in m and "in_ln" in m
                and bool(m["cell_ln"]) != bool(m["in_ln"])):
            raise ValueError(
                "cell_ln and in_ln specify conflicting values: "
                f"{m['cell_ln']!r} vs {m['in_ln']!r}")
        cell_ln = bool(m.get("cell_ln", m.get("in_ln", False)))
        # The lane configs historically put dot_dropout under `training`,
        # while the module read only `model.dot_dropout`. Honour the explicit
        # model key first and fall back to training config, so neither form
        # is a silent no-op.
        dropout = m.get("dot_dropout", None)
        if dropout is None:
            dropout = config.get("training", {}).get("dot_dropout", 0.0)
        self.dot_dropout = float(dropout)
        # Rung E11 (Tolu, 2026-11-17: "instead of every dot having its own
        # head they all share one head and only their state differs"):
        # "prob" (default) = the original per-dot vocab heads + consensus
        # pooling over [., N, V]; "hidden" = dots emit hidden states only,
        # a learned gate weights them, and ONE shared tied head reads the
        # pooled state. Prunes: per-dot logits on P-1 of P passes, the whole
        # JS/leave-one-out/verifier chain, and the [B,T,N,V] elementwise
        # traffic — with the committee read intact in hidden space.
        self.head_mode = str(m.get("head_mode", "prob"))

        # gate_agree: the gate's only view of a dot is gamma, a scalar read
        # of that dot's OWN state — it cannot see the committee. One number
        # per dot closing that hole: the cosine between the dot's state and
        # the population mean this position. A dot that disagrees with the
        # other two is either the one that found something or the one that
        # went wrong, and nothing in the current gate can express either.
        # Cost is N*d_s MAC-equivalents per token (~0.4% of the step) and the
        # scale starts at zero, so the model begins bit-identical to no-gate.
        self.gate_agree = bool(m.get("gate_agree", False))
        # head_untied: an independent output matrix [d, V] instead of the
        # tied embedding. Same compute per token (d*V either way), +d*V
        # parameters; the transformer baseline has always had one, so tying
        # was an unexamined handicap on our side of a like-for-like test.
        # k_residual: give each dot its OWN key address space. A rank-r
        # residual on the shared w_k: k_n(x) = w_k(x) + U_n (V_n^T x), with
        # U_n zero-initialised, so flags-off (and step 0) are value-identical
        # to the shared-key model.
        self.k_residual = int(m.get("k_residual", 0) or 0)
        if self.k_residual > 0:
            if not bool(m.get("fast_dot_math", True)):
                raise ValueError(
                    "k_residual needs fast_dot_math=True; the reference dot "
                    "path is not wired for per-dot keys")
            if int(m.get("read_heads", 1)) > 1:
                raise ValueError(
                    "k_residual is incompatible with read_heads>1")
        # one scalar per (pass, dot): how much weight to give the dot's
        # agreement with the population mean. Zero-init => the mechanism is
        # inert until it is trained, so an arm either keeps it or loses it on
        # merit and never because of an init accident.
        self.c_agree = (nn.Parameter(torch.zeros(self.n_dots))
                        if self.gate_agree else None)
        # head_rank: low-rank output head logits = (h A) B with A [d,r],
        # B [r,V]. The tied head costs d*V MACs/token (12.6M at d=96,V=256)
        # — as much as the whole cell. A rank-r bottleneck cuts that to
        # r*(d+V), e.g. 11.3M -> 5.9M at d=96/r=48. Not tied to the
        # embedding; the memory rows keep their own embedding.
        self.head_rank = int(m.get("head_rank", 0))
        if self.head_rank > 0 and not bool(m.get("head_untied", False)):
            a = torch.empty(self.d, self.head_rank)
            b = torch.empty(self.head_rank, vocab_size)
            nn.init.normal_(a, std=1.0 / math.sqrt(self.d))
            nn.init.normal_(b, std=0.02)
            self.w_head_a = nn.Parameter(a)
            self.w_head_b = nn.Parameter(b)
        else:
            self.head_rank = 0
            self.w_head_a = None
            self.w_head_b = None
        self.head_untied = bool(m.get("head_untied", False))
        if self.head_untied:
            w = torch.empty(self.d, vocab_size)
            nn.init.normal_(w, std=0.02)     # transformer-style small init
            self.w_head = nn.Parameter(w)
        else:
            self.w_head = None
        self.dots = DotPopulation(
            self.n_dots, d, d_q, d_v, d_s, vocab_size,
            n_passes=self.n_passes,
            share_pass_params=self.share_pass_params,
            seed=1000 + region_index,
            fast_math=bool(m.get("fast_dot_math", True)),
            cell=str(m.get("cell", "gru")),
            span=self.span,
            in_ln=cell_ln,
            carry_state=bool(m.get("state_carry", False)),
            carry_chunk=int(m.get("carry_chunk", 8)),
            read_heads=int(m.get("read_heads", 1)),
            no_lag0=bool(m.get("no_lag0", False)),
            state_banks=int(m.get("state_banks", 1) or 1))
        # Lean passes: in hidden mode the pooled shared head and the per-dot
        # e_state projection are only consumed on the LAST pass. With
        # head_last_only the earlier passes skip both (they still update the
        # dots' states and the weighting). Default false = unchanged.
        self.head_last_only = bool(m.get("head_last_only", False))
        # read_ln / head_ln: the two LayerNorms a transformer has and this
        # model never did (2*d params each, negligible time).
        #
        # read_ln normalises the row stream BEFORE it is projected to keys and
        # values. Today the read sees raw embeddings, and with `interleave`
        # (or a deep block stack feeding back into rows) it sees an unnormalised
        # sum whose scale depends on depth — exactly the pathology pre-LN exists
        # to prevent. head_ln is the final LN before the output matrix
        # (transformer ln_f): the tied head multiplies h by E^T, so the logit
        # scale is currently whatever the pooled dot state happens to be.
        self.read_ln = nn.LayerNorm(d) if m.get("read_ln", False) else None
        self.head_ln = nn.LayerNorm(d) if m.get("head_ln", False) else None
        # _forward_prob builds its read from RAW rows and has no hidden head,
        # so it would silently ignore both flags. Refuse the combination
        # instead of training an arm whose name promises a mechanism.
        if (self.head_mode != "hidden"
                and (self.read_ln is not None or self.head_ln is not None)):
            raise ValueError(
                "read_ln/head_ln are only implemented in head_mode='hidden'; "
                f"head_mode={self.head_mode!r} would silently ignore them")
        # interleave: the transformer-block structure the dots were missing.
        # A transformer re-MIXES positions at every layer (attention -> MLP ->
        # attention); this model mixed once, then stacked MLPs, which is
        # exactly why block depth saturated (x4 == x3). With interleave, each
        # pass reads the rows as REFINED by the previous pass's block, so
        # depth adds new mixed information instead of re-processing the same
        # gathered context. Cheap: the read is ~10k MAC/token against
        # attention's ~98k.
        self.interleave = bool(m.get("interleave", False))
        # Per-dot vocab logits are consumed ONLY by the optional auxiliary
        # losses (oracle / boosted / decorrelation / confidence), and those
        # losses read exactly one number per dot: the log-prob of the true
        # token. With per_dot_logits: false the [B,T,N,V] tensor is never
        # materialized (no GEMM, no log-softmax, no big transpose).
        self.per_dot_logits = bool(m.get("per_dot_logits", True))
        self.dots.head_layout = str(m.get("head_layout", "shared_gemm"))
        # Rung E12: Tolu's seclusion mechanism — model.read_mode: "secluded"
        # makes every dot commit to exactly ONE token in its window (hard
        # top-1 read, straight-through backward). Default "soft" = unchanged.
        self.read_mode = str(m.get("read_mode", "soft"))
        self.dots.read_mode = self.read_mode
        self.dots.tau_seclusion = float(m.get("tau_seclusion", 1.0))
        self.dots.ste_topk = int(m.get("seclusion_topk", 0))
        # speed opt 7 (Tolu's "don't compute the same op twice"): with
        # share_pass_params + static queries the attention block is
        # bit-identical across passes; one fresh dict per region-forward
        # lets pass 1 compute it and later passes reuse ctx. Default ON;
        # model.cache_attention: false restores the recompute-every-pass
        # behavior (paired A/B knob).
        self.cache_attention = bool(m.get("cache_attention", True))
        if (self.cache_attention and self.n_passes > 1
                and not self.share_pass_params):
            # The cache stores pass 1's ctx and later passes reuse it, which is
            # only the same function when the query is pass-invariant. With
            # per-pass parameters the pass-2..P queries differ, so reuse would
            # silently read pass 1's attention.
            raise ValueError(
                "cache_attention=True is only valid with share_pass_params; "
                "unshared pass parameters change the query between passes")
        self.window_read_backend = str(
            m.get("window_read_backend", "python")).strip().lower()
        if self.window_read_backend not in ("python", "rust", "auto"):
            raise ValueError(
                "model.window_read_backend must be python, rust or auto; "
                f"got {self.window_read_backend!r}")
        self.fused_read = bool(m.get("fused_read", False))
        if self.fused_read:
            incompatible = {
                "interleave": self.interleave,
                "fast_dot_math=False": not self.dots.fast_math,
                "read_heads>1": int(m.get("read_heads", 1)) > 1,
                "read_mode!=soft": self.read_mode != "soft",
                "no_lag0": bool(m.get("no_lag0", False)),
            }
            active = [name for name, on in incompatible.items() if on]
            if active:
                raise ValueError(
                    "fused_read is incompatible with: " + ", ".join(active))
        if self.balanced_consensus:
            if self.head_mode != "prob":
                raise ValueError(
                    "balanced_consensus is only implemented in head_mode='prob'")
            if not self.use_weights:
                raise ValueError(
                    "balanced_consensus requires use_weights=True")
            if self.compile_consensus:
                raise ValueError(
                    "balanced_consensus is not wired into the compiled "
                    "consensus core yet; set training.compile_consensus=false")
            if self.n_dots < 2:
                raise ValueError(
                    "balanced_consensus needs at least two dots")
            if not 0.0 < self.balance_rate <= 1.0:
                raise ValueError(
                    "consensus.balance_rate must be in (0, 1]; got "
                    f"{self.balance_rate!r}")
            if self.balance_clip <= 0.0:
                raise ValueError(
                    "consensus.balance_clip must be positive; got "
                    f"{self.balance_clip!r}")
            self.register_buffer(
                "consensus_balance_bias",
                torch.zeros(self.n_passes, self.n_dots))
        else:
            self.consensus_balance_bias = None
        if self.independent_dots:
            # Each dot owns its address space and value basis.  These are
            # ordinary independently initialized projections, not a shared
            # trunk plus a low-rank correction.
            self.w_k = nn.Parameter(torch.empty(self.n_dots, d, d_q))
            self.w_v = nn.Parameter(torch.empty(self.n_dots, d, d_v))
            nn.init.xavier_uniform_(self.w_k)
            nn.init.xavier_uniform_(self.w_v)
        else:
            self.w_k = nn.Linear(d, d_q, bias=False)
            self.w_v = nn.Linear(d, d_v, bias=False)
        # post_mlp (head_post: width, 0 = off): a per-position block AFTER the
        # population is pooled and BEFORE the tied head:
        #     u = LN(h_mix); h = h_mix + W2 gelu(W1 u)
        # This is the one major component of a transformer block the dots do
        # not have. The transformer spends ~2/3 of its parameters on exactly
        # this (d -> 4d -> d after attention), which is why it fits train 0.3
        # bpc lower and still generalises better; IECNN's pooling averages N
        # state vectors and hands the result straight to a tied head, so the
        # layer that does the per-position nonlinear work is missing. The
        # dot READ is much cheaper than attention (~10k vs ~98k MAC/token), so
        # this is where that saving gets reinvested.
        self.head_post = int(m.get("head_post", 0))
        # post_glu (SwiGLU, Shazeer 2020; PaLM/Llama standard): replace
        #     h + W2 gelu(W1 u)
        # with
        #     h + W2 (silu(W1 u) * W3 u)
        # At 2/3 hidden width (e.g. 341 for a 512-wide control) the extra
        # projection is iso-parameter and iso-MAC (3*341 ~= 2*512), buying a
        # gated nonlinearity in the component that is ~79% of the model's
        # MACs. Off is bit-identical to the original GELU block.
        self.post_glu = bool(m.get("post_glu", False))
        if self.post_glu and self.head_post <= 0:
            raise ValueError(
                "post_glu=True requires head_post > 0; otherwise there is no "
                "post block and the gated projection would be silently dead")
        if self.head_post > 0 and self.head_mode != "hidden":
            raise ValueError(
                "head_post is only implemented in head_mode='hidden'; "
                f"head_mode={self.head_mode!r} would allocate dead post blocks")
        n_post = int(m.get("head_post_layers", 1)) if self.head_post > 0 else 0
        # post_share: how many parameter copies the block stack keeps.
        #   "none" (default) — n_post independent blocks, 384*w + 960 each.
        #   "all"  — ONE block applied n_post times (a universal-transformer
        #            stack): depth of compute, cost of one block in parameters
        #            and in optimiser state.
        #   "up"   — one shared up-projection, per-block LN and down-projection
        #            (blocks share a feature basis but keep their own readout).
        # The stack is 74% of the model's parameters, and a block that is
        # applied twice does strictly more function composition than two
        # blocks that are never forced to agree, so if sharing is even close
        # it is the cheapest parameter win available.
        self.post_share = str(m.get("post_share", "none"))
        n_store = 1 if self.post_share == "all" else n_post
        self.post_blocks = nn.ModuleList()
        for _ in range(n_store):
            blk = nn.ModuleDict({
                "ln": nn.LayerNorm(d),
                "w2": nn.Linear(self.head_post, d)})
            if self.post_share != "up":
                blk["w1"] = nn.Linear(d, self.head_post)
                if self.post_glu:
                    blk["w3"] = nn.Linear(d, self.head_post)
            self.post_blocks.append(blk)
        self.post_w1 = (nn.Linear(d, self.head_post)
                        if self.post_share == "up" else None)
        self.post_w3 = (nn.Linear(d, self.head_post)
                        if self.post_share == "up" and self.post_glu else None)
        self.post_repeat = n_post if self.post_share == "all" else 1
        # block-level re-read (reread = how many inter-block gaps get one).
        #
        # The head stack is a transformer block with the attention sublayer
        # deleted: pool -> MLP -> MLP -> MLP. A transformer gives EVERY layer
        # a fresh view of its neighbours, and the head has exactly one pooled
        # view of the prefix, so deeper blocks re-process the same numbers.
        # `interleave` tested restoring that at the dot read (a full cell pass
        # per gap) and lost: +0.10 bpc, +68% step. This is the cheap version
        # of the same hypothesis: a SINGLE-HEAD, SPAN-8 read of the block's
        # own output, added residually between blocks.
        #
        # Cost (d128, span 8, d_q 16, d_v 32): 2*128*16 (q,k) + 128*32 (v)
        # + 128*128 (out) + 2*8*(16+32) (the read itself) ~= 25k MAC/token,
        # i.e. ~6% of the 393k block stack and ~4% of the step, against the
        # ~100k of a full attention layer. Zero-initialised out projection:
        # the stack is unchanged at step 0 and the read has to earn its way
        # in, so a null result is "no gain", not "damaged training".
        self.reread = int(m.get("reread", 0))
        self.reread_span = int(m.get("reread_span", 8))
        # reread_spans: one exact horizon per reread site, e.g. (2, 8, 32).
        #
        # The default applies `reread_span` at EVERY site, so a 3-site stack
        # reads the same 8 slots three times -- the same scale the dots'
        # window already has. A ladder spends the same parameters (rr_* are
        # shared across sites) and ~1.2k extra MAC/token on a coarse-to-fine
        # view: site 0 reads 2 back, site 1 reads 8, site 2 reads 32. Empty
        # (the default) is bit-identical to uniform `reread_span`; a short
        # ladder repeats its last rung, so the flag can never run out of spans.
        _sp = tuple(int(x) for x in (m.get("reread_spans", ()) or ()))
        if not _sp:
            _sp = (self.reread_span,) * max(1, self.reread)
        if len(_sp) < self.reread:
            _sp = _sp + (_sp[-1],) * (self.reread - len(_sp))
        self.reread_spans = _sp
        self.reread_dq = int(m.get("reread_dq", 16))
        self.reread_dv = int(m.get("reread_dv", 32))
        if self.reread > 0:
            self.rr_ln = nn.LayerNorm(d)
            self.rr_q = nn.Linear(d, self.reread_dq, bias=False)
            self.rr_k = nn.Linear(d, self.reread_dq, bias=False)
            self.rr_v = nn.Linear(d, self.reread_dv, bias=False)
            self.rr_o = nn.Linear(self.reread_dv, d, bias=False)
            nn.init.zeros_(self.rr_o.weight)
        else:
            self.rr_ln = self.rr_q = self.rr_k = self.rr_v = self.rr_o = None
        # One contiguous causal window of `span` slots ending at the current
        # token; alternative sparse/reach modes were removed.
        self.rel_emb = nn.Embedding(self.span, d_q)
        nn.init.normal_(self.rel_emb.weight, std=1.0 / math.sqrt(d_q))

        # learned scale/trust scalars per region (spec 04 section 3)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))

        # E6 consensus-v2: verifier head replaces pure scalars with a learned
        # oracle-supervised trust judgment. Off (absent) = bit-identical E1.
        self.verifier = None
        if bool(m.get("verifier", False)):
            from models.verifier import VerifierHead
            self.verifier = VerifierHead(seed=2000 + region_index)
            self.v_scale = nn.Parameter(torch.tensor(0.05))

        # Appended LAST and drawn from a private generator so the extra random
        # factor never shifts the init of the shared trunk: a k_residual arm
        # and its control then start from identical weights, and only the new
        # mechanism differs. U is zero, so the residual is exactly 0 at step 0.
        if self.k_residual > 0:
            g = torch.Generator().manual_seed(5000 + region_index)
            self.w_kr_v = nn.Parameter(
                torch.randn(self.n_dots, self.d, self.k_residual,
                            generator=g) / math.sqrt(self.d))
            self.w_kr_u = nn.Parameter(
                torch.zeros(self.n_dots, self.d_q, self.k_residual))
        else:
            self.w_kr_v = None
            self.w_kr_u = None

    # ------------------------------------------------------------------
    def _window_offsets(self, device) -> torch.Tensor:
        """Slot -> position offset for the fixed contiguous causal window."""
        return torch.arange(self.span, device=device) - self.span + 1

    def _reread_span_at(self, i: int) -> int:
        """Span for the i-th reread site (see reread_spans)."""
        if i < len(self.reread_spans):
            return self.reread_spans[i]
        return self.reread_spans[-1]

    def _reread(self, h: torch.Tensor, span=None) -> torch.Tensor:
        """One causal single-head read of the last `span` positions.

        Written as a gather (`unfold` over a left-padded stream) rather than
        `scaled_dot_product_attention` with a band mask: SDPA still computes
        the full T x T score matrix before masking, which would cost a full
        attention layer (98k MAC/token) for a read that only needs 8 slots
        (~1.5k). No padding values leak: slots before position 0 are masked
        with -inf.
        """
        b, t, _ = h.shape
        s = self.reread_span if span is None else int(span)
        u = self.rr_ln(h)
        q = self.rr_q(u)                                   # [B,T,dq]
        k = self.rr_k(u)                                   # [B,T,dq]
        v = self.rr_v(u)                                   # [B,T,dv]
        kp = F.pad(k.transpose(1, 2), (s - 1, 0)).unfold(-1, s, 1)
        vp = F.pad(v.transpose(1, 2), (s - 1, 0)).unfold(-1, s, 1)
        sc = torch.einsum("btd,bdts->bts", q, kp)
        sc = sc * (q.shape[-1] ** -0.5)
        i = torch.arange(t, device=h.device)
        off = torch.arange(s - 1, -1, -1, device=h.device)
        ok = (i[:, None] - off[None, :]) >= 0                # [T,s]
        sc = sc.masked_fill(~ok, float("-inf"))
        a = sc.softmax(-1)
        return self.rr_o(torch.einsum("bts,bdts->btd", a, vp))

    def _post_block(self, blk, h: torch.Tensor, w1) -> torch.Tensor:
        """One residual per-position MLP block: plain GELU or SwiGLU."""
        u = blk["ln"](h)
        if not self.post_glu:
            return h + blk["w2"](F.gelu(w1(u)))
        w3 = blk["w3"] if self.post_w3 is None else self.post_w3
        return h + blk["w2"](F.silu(w1(u)) * w3(u))

    def _post(self, h: torch.Tensor) -> torch.Tensor:
        """Per-position residual blocks after pooling (identity when off).

        Each block is  u = LN(h); h = h + W2 gelu(W1 u), i.e. the per-position
        half of a transformer block. With `post_glu` the nonlinearity is
        SwiGLU: h = h + W2 (silu(W1 u) * W3 u). `head_post_layers` stacks
        them: the dots have already mixed the prefix, so this is where depth
        can act on the gathered context at O(1) cost in T.
        """
        if self.post_share == "all":
            blk = self.post_blocks[0]
            for i in range(self.post_repeat):
                h = self._post_block(blk, h, blk["w1"])
                if self.reread > i and h.dim() == 3:
                    h = h + self._reread(h, self._reread_span_at(i))
            return h
        for i, blk in enumerate(self.post_blocks):
            w1 = blk["w1"] if self.post_w1 is None else self.post_w1
            h = self._post_block(blk, h, w1)
            if self.reread > i and h.dim() == 3:
                h = h + self._reread(h, self._reread_span_at(i))
        return h

    def _head_logits(self, h: torch.Tensor, emb_table: torch.Tensor):
        """[.., d] -> [.., V]. Tied embedding (default), an untied head, or
        the low-rank bottleneck (h A) B."""
        if self.head_rank > 0:
            return h.matmul(self.w_head_a).matmul(self.w_head_b)
        if self.w_head is not None:
            return h.matmul(self.w_head)
        return h.matmul(emb_table.t())

    def _project_keys(self, r: torch.Tensor) -> torch.Tensor:
        """Project rows into shared or fully independent dot key spaces.

        The historical path returns [B,T,d_q] and optionally adds a low-rank
        residual.  The clean path returns [B,T,N,d_q] from N independent
        projections, giving each dot a genuinely separate address space.
        """
        if self.independent_dots:
            return torch.einsum("btd,ndq->btnq", r, self.w_k)
        k = self.w_k(r)                                          # [B, T, d_q]
        if self.k_residual <= 0:
            return k
        a = torch.einsum("btd,ndr->btnr", r, self.w_kr_v)        # [B,T,N,r]
        res = torch.einsum("btnr,njr->btnj", a, self.w_kr_u)     # [B,T,N,d_q]
        return k.unsqueeze(2) + res                              # [B,T,N,d_q]

    def _compact_memory(self, rows: torch.Tensor):
        """Compact projected rows for the fused read: (k_rows, v_rows).

        k_rows [B,T,N,d_q] or [B,T,d_q]; v_rows [B,T,N,d_v] or [B,T,d_v].
        Avoids gathering/adding relative keys and avoids materializing windows.
        """
        k_all = self._project_keys(rows)
        if self.independent_dots:
            v_all = torch.einsum("btd,ndv->btnv", rows, self.w_v)
        else:
            v_all = self.w_v(rows)
        return k_all, v_all

    def _window_memory(self, rows: torch.Tensor, device):
        """Rows [B,T,d] -> (wind_k [B,T,w,d_q], wind_v [B,T,w,d_v], valid [T,w])."""
        k_all, v_all = self._compact_memory(rows)
        offs = self._window_offsets(device)
        per_dot = k_all.dim() == 4
        if per_dot:
            b_, t_, nn, dq = k_all.shape
            k_flat = k_all.reshape(b_, t_, nn * dq)
        else:
            k_flat = k_all
        wind_k_raw, valid = gather_windows(k_flat, self.span, offs, True)
        if per_dot:
            wind_k_raw = wind_k_raw.reshape(b_, t_, self.span, nn, dq)
        v_per_dot = v_all.dim() == 4
        if v_per_dot:
            b_, t_, nn, dv = v_all.shape
            v_flat = v_all.reshape(b_, t_, nn * dv)
        else:
            v_flat = v_all
        wind_v, _ = gather_windows(v_flat, self.span, offs, True)
        if v_per_dot:
            wind_v = wind_v.reshape(b_, t_, self.span, nn, dv)
        dist_idx = (-offs).clamp_min(0)
        rel = self.rel_emb(dist_idx)                 # [w, d_q]
        if per_dot:
            wind_k = wind_k_raw + rel[None, None, :, None, :]
        else:
            wind_k = wind_k_raw + rel[None, None]
        return wind_k, wind_v, valid.to(device)

    # ------------------------------------------------------------------
    def _verifier_features(self, pi: torch.Tensor, gamma: torch.Tensor,
                           state: torch.Tensor, err: torch.Tensor,
                           w_prev: torch.Tensor | None,
                           log_b_prev: torch.Tensor | None,
                           p: int, device) -> torch.Tensor:
        """Per-dot features for the verifier head: [..., N, 9].

        All label-free and all already computed inside the pass loop (the
        oracle only ever TRAINS the head — see train/losses.py — it is not an
        input). Pass 1 uses neutral values for the not-yet-existing weight
        and region entropy. Leading dims are agnostic: callers pass either
        [B, T, N, ...] or a row chunk [c, N, ...].
        """
        from models.verifier import verifier_features
        n = gamma.shape[-1]
        top = pi.argmax(-1)                                  # [..., N]
        same = (top.unsqueeze(-1) == top.unsqueeze(-2)).float()
        agree = (same.sum(-1) - 1.0) / max(n - 1, 1)         # [..., N]
        state_norm = state.norm(dim=-1) / math.sqrt(self.d_s)
        if w_prev is None:
            w_feat = torch.full_like(gamma, 1.0 / n)
        else:
            w_feat = w_prev
        if log_b_prev is not None:
            h_region = consensus.entropy(log_b_prev)         # [...] leading dims
        else:
            h_region = torch.zeros(gamma.shape[:-1], device=device)
        pass_frac = torch.tensor(p / self.n_passes, device=device)
        return verifier_features(gamma, w_feat, agree, state_norm, err,
                                 h_region, pass_frac)

    # ------------------------------------------------------------------
    def _pass_consensus(self, log_pi_c, gamma_c, trust_term_c, trust_prev_c,
                        state_c, err_c, w_prev_c, log_b_prev_c, dot_mask,
                        p: int, tau_p: float, hard_mode: bool, floor: float,
                        ablate_dot: int = -1,
                        pool_only_dot: int = -1):
        """One row-chunk of the per-pass consensus (see the chunking note in
        `forward`). Inputs/outputs carry a leading chunk dim instead of
        [B, T]: log_pi_c [c, N, V], gamma/trust_term/trust/w [c, N],
        state [c, N, d_s], err [c, N, 3], log_b_prev [c, V]. Returns
        (trust_c, w_c, log_b_c, v_out_c, err_next_c)."""
        pi = log_pi_c.exp()
        v_out = None
        if self.use_weights:
            # loo/JS are computed ONCE here and reused for the error feature
            # of the next pass (spec 04 = same numbers either way; computing
            # them twice cost ~30% of the forward). The _fast variant reuses
            # log_pi for the JS entropy terms (last-bit differences only).
            if (self.compile_consensus and self.n_dots >= 2
                    and self.pooling == "log_linear" and dot_mask is None
                    and ablate_dot < 0 and pool_only_dot < 0):
                # fused path (torch.compile): the whole [c, N, V] chain in
                # one graph. tau/floor as 0-dim tensors so per-step annealed
                # floats are data, not recompile-triggering guards. Verifier
                # features stay eager (they need pi before the core); their
                # verdict folds in as v_scale * v_out (zeros when absent —
                # bit-exact x + 0 = x).
                dtype, device = log_pi_c.dtype, log_pi_c.device
                if self.verifier is not None:
                    feats = self._verifier_features(
                        pi, gamma_c, state_c, err_c, w_prev_c, log_b_prev_c,
                        p, device)
                    v_out = self.verifier(feats).squeeze(-1)     # [c, N]
                    v_scale_t, v_out_t = self.v_scale, v_out
                else:
                    v_scale_t = torch.zeros((), dtype=dtype, device=device)
                    v_out_t = torch.zeros(gamma_c.shape, dtype=dtype,
                                          device=device)
                tau_t = torch.tensor(tau_p, dtype=dtype, device=device)
                floor_t = torch.tensor(0.0 if hard_mode else floor,
                                       dtype=dtype, device=device)
                trust_in = trust_prev_c if trust_prev_c is not None \
                    else torch.zeros_like(gamma_c)
                trust_c, w_c, log_b_c, err_next = _compiled_consensus_core(
                    log_pi_c, gamma_c, trust_term_c, trust_in,
                    self.alpha, self.beta, v_scale_t, v_out_t,
                    self.rho, tau_t, floor_t, self.n_dots,
                    pi if self.verifier is not None else None,
                    mode=self.compile_mode)
                return trust_c, w_c, log_b_c, v_out, err_next
            scores, loo, js = consensus.compute_scores_fast(
                pi, log_pi_c, gamma_c, trust_term_c, self.alpha, self.beta,
                return_parts=True)
            if self.verifier is not None:
                # E6: the verifier's trust judgment joins the consensus
                # scores (scaled — it must EARN influence from small).
                feats = self._verifier_features(
                    pi, gamma_c, state_c, err_c, w_prev_c, log_b_prev_c,
                    p, log_pi_c.device)
                v_out = self.verifier(feats).squeeze(-1)         # [c, N]
                scores = scores + self.v_scale * v_out
            trust_c = consensus.update_trust(trust_prev_c, scores, self.rho)
            w_c = consensus.compute_weights(
                trust_c, tau_p,
                floor=0.0 if hard_mode else floor,
                bias=(self.consensus_balance_bias[p - 1]
                      if self.balanced_consensus else None))
            err_next = consensus.error_features_from_parts(pi, loo, js)
        else:
            trust_c = None
            w_c = consensus.uniform_weights(self.n_dots, pi)   # rung E0
            if p < self.n_passes:      # only a LATER pass needs these numbers
                crowd = consensus.leave_one_out_mean(pi)
                js_own = consensus.js_from_parts_fast(pi, log_pi_c, crowd)
                err_next = consensus.error_features_from_parts(pi, crowd, js_own)
            else:
                err_next = None

        if dot_mask is not None:      # dot dropout: excluded dot gets 0
            w_c = w_c * dot_mask
            w_c = w_c / w_c.sum(-1, keepdim=True).clamp_min(1e-9)
        if ablate_dot >= 0:
            # Diagnostic only (never used in training): drop one dot from
            # the prob-space pool and renormalise, matching the hidden path.
            keep = torch.ones_like(w_c)
            keep[..., ablate_dot] = 0.0
            w_c = w_c * keep
            w_c = w_c / w_c.sum(-1, keepdim=True).clamp_min(1e-9)
        if pool_only_dot >= 0:
            # Diagnostic only: force the prob-space pool to one-hot so the
            # dot is judged alone through the trained pool path.
            w_c = torch.zeros_like(w_c)
            w_c[..., pool_only_dot] = 1.0

        if self.pooling == "mixture":
            b_mix = consensus.pool_mixture(pi, w_c)
            log_b_c = (b_mix / b_mix.sum(-1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-12).log()
        else:
            log_b_c = consensus.pool_log_linear(log_pi_c, w_c)
        return trust_c, w_c, log_b_c, v_out, err_next

    def _update_consensus_balance(self, usages) -> None:
        """Apply one detached, label-free routing-balance update.

        `usages[p]` is the mean routing weight per dot over the batch for
        pass p. The controller moves each pass's logit bias opposite to the
        usage error, so a dot that absorbs the region is gradually taxed and
        an underused dot is gradually promoted. No labels, targets or
        hard-coded dot roles are involved; the update is skipped entirely in
        eval and on diagnostic/dropout passes.
        """
        if not self.balanced_consensus or not usages:
            return
        if len(usages) != self.n_passes:
            raise RuntimeError(
                "balanced_consensus expected one usage row per pass; got "
                f"{len(usages)} for {self.n_passes} passes")
        target = 1.0 / self.n_dots
        with torch.no_grad():
            for p, usage in enumerate(usages):
                err = (usage.detach().to(self.consensus_balance_bias.dtype)
                       - target)
                self.consensus_balance_bias[p].sub_(self.balance_rate * err)
            self.consensus_balance_bias.clamp_(
                -self.balance_clip, self.balance_clip)

    # ------------------------------------------------------------------
    def _pass_hidden(self, gamma_c, trust_term_c, trust_prev_c, dot_mask,
                     tau_p: float, floor: float):
        """One pass of the shared-head gate (hidden mode). All ops are
        [., N]-scale — no vocab-space tensor exists in this path. Weights
        come from the same learned scalar projections as the prob-space
        consensus (gamma / trust_term + trust accumulation), with the
        JS-disagreement and verifier terms dropped (the committee study
        bounded their value at ~0.047 bpc; they were the dominant cost).

        Returns (trust_c, w_c)."""
        scores = self.beta * gamma_c + trust_term_c
        trust_c = consensus.update_trust(trust_prev_c, scores, self.rho)
        t = trust_c.clamp(-20.0, 20.0)
        w = F.softmax(t / max(tau_p, 1e-6), dim=-1)
        if floor > 0.0:
            wf = w.clamp_min(floor)
            w = wf / wf.sum(-1, keepdim=True).clamp_min(1e-9)
        if dot_mask is not None:
            w = w * dot_mask
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        return trust_c, w

    # ------------------------------------------------------------------
    def _forward_hidden(self, rows: torch.Tensor, emb_table: torch.Tensor,
                        tau0: float, hard_mode: bool, floor: float,
                        training: bool, ablate_dot: int = -1,
                        pool_only_dot: int = -1) -> dict:
        """Shared-head mode (rung E11): dots produce hidden states; a
        learned gate pools them; ONE tied head reads the pooled state.

        Passes 1..P-1 skip the per-dot vocab GEMM entirely; the LAST pass
        materializes per-dot logits once (the oracle/metric machinery and
        the boosted-dot losses consume [., N, V] there — train-time only
        cost, and a single GEMM + log-softmax instead of the old chain)."""
        device = rows.device
        b, t = rows.shape[0], rows.shape[1]
        n = self.n_dots
        f = b * t

        def _read_rows(r):
            return self.read_ln(r) if self.read_ln is not None else r

        if self.interleave:
            winds = None
            comp = None
            caches = [None] * self.n_passes
        elif self.fused_read:
            winds = None
            comp = self._compact_memory(_read_rows(rows))
            shared = {} if self.cache_attention else None
            caches = [shared] * self.n_passes
        else:
            comp = None
            one = self._window_memory(_read_rows(rows), device)
            winds = [one] * self.n_passes
            shared = {} if self.cache_attention else None
            caches = [shared] * self.n_passes

        state = self.dots.initial_state((b, t))
        trust = None
        w_prev = None
        state_prev = None
        per_pass = []
        err = torch.zeros(b, t, n, 3, device=device, dtype=rows.dtype)
        e_state_last = None

        dot_mask = None
        if training and self.dot_dropout > 0 and torch.rand(()) < self.dot_dropout:
            k = int(torch.randint(0, n, ()))
            dot_mask = torch.ones(n, device=device, dtype=rows.dtype)
            dot_mask[k] = 0.0

        for p in range(1, self.n_passes + 1):
            if self.interleave:
                wind_k, wind_v, valid = self._window_memory(
                    _read_rows(rows), device)
            elif self.fused_read:
                wind_k = wind_v = valid = None
            else:
                wind_k, wind_v, valid = winds[p - 1]
            attn_cache = caches[p - 1]
            tau_p = tau0 * (self.kappa ** (p - 1))
            if p == 1:
                h_pool = torch.zeros(b, t, n, self.d_s, device=device,
                                     dtype=rows.dtype)
            else:
                pooled = torch.einsum("bfn,bfnd->bfd", w_prev, state_prev)
                h_pool = pooled[:, :, None, :].expand(b, t, n, self.d_s)
            last = (p == self.n_passes)
            lean = self.head_last_only and not last
            want_pi = last and self.per_dot_logits
            want_e = not lean
            if self.fused_read:
                out = self.dots(
                    None, None, None, h_pool, err,
                    round_idx=p - 1, state=state,
                    emb_table=emb_table, attn_cache=attn_cache,
                    want_log_pi=want_pi, want_e_state=want_e,
                    k_rows=comp[0], v_rows=comp[1],
                    rel_weight=self.rel_emb.weight,
                    fused_backend=self.window_read_backend)
            else:
                out = self.dots(wind_k, wind_v, valid, h_pool, err,
                                round_idx=p - 1, state=state,
                                emb_table=emb_table, attn_cache=attn_cache,
                                want_log_pi=want_pi, want_e_state=want_e)
            state_prev = out.state
            if last:
                e_state_last = out.e_state

            gam = out.gamma
            if self.c_agree is not None:
                mstate = out.state.mean(dim=2, keepdim=True)
                cos = torch.nn.functional.cosine_similarity(
                    out.state, mstate.expand_as(out.state), dim=-1)
                gam = gam + self.c_agree.view(1, 1, n) * cos
            tr_c, w_c = self._pass_hidden(
                gam, out.trust_term,
                trust.reshape(b, t, n) if trust is not None else None,
                dot_mask, tau_p, 0.0 if hard_mode else floor)
            if self.use_weights:
                trust = tr_c
            w = w_c
            if ablate_dot >= 0:
                keep = torch.ones_like(w)
                keep[..., ablate_dot] = 0.0
                w = w * keep
                w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
            if pool_only_dot >= 0:
                w = torch.zeros_like(w)
                w[..., pool_only_dot] = 1.0

            if self.interleave and not last:
                upd = torch.einsum(
                    "bfn,bfnd,ndv->bfv", w, out.state,
                    self.dots._sel(p - 1, self.dots.p_out))       # [B,T,d]
                rows = rows + self._post(upd)

            if lean:
                log_b = None
            else:
                h_mix = torch.einsum("bfn,bfnd->bfd", w,
                                     out.e_state)               # [B, T, d]
                h_mix = self._post(h_mix)
                if self.head_ln is not None:
                    h_mix = self.head_ln(h_mix)
                logits = self._head_logits(h_mix.reshape(f, self.d), emb_table)
                log_b = F.log_softmax(logits, dim=-1).reshape(b, t, -1)

            w_ent = -(w * w.clamp_min(1e-12).log()).sum(-1, keepdim=True)
            w_top = w.max(-1, keepdim=True).values
            err = torch.cat([w.unsqueeze(-1), w_ent.unsqueeze(-1).expand(b, t, n, 1),
                             w_top.unsqueeze(-1).expand(b, t, n, 1)], dim=-1)

            per_pass.append({"weights": w, "log_b": log_b,
                             "gamma": out.gamma, "state": out.state,
                             "tau": tau_p,
                             "verifier": None})
            w_prev = w

        w_final = per_pass[-1]["weights"]
        summary = torch.einsum("bfn,bfnd->bfd", w_final, state_prev)

        if hard_mode and self.use_weights:
            w_hard = consensus.hard_top_m(w_final, self.hard_top_m)
            h_mix = torch.einsum("bfn,bfnd->bfd", w_hard, e_state_last)
            h_mix = self._post(h_mix)
            if self.head_ln is not None:
                h_mix = self.head_ln(h_mix)
            logits = self._head_logits(h_mix.reshape(f, self.d), emb_table)
            log_final = F.log_softmax(logits, dim=-1).reshape(b, t, -1)
            w_out = w_hard
        else:
            log_final = per_pass[-1]["log_b"]
            w_out = w_final

        if self.per_dot_logits:
            e_f = e_state_last.reshape(f * n, self.d)
            log_pi = F.log_softmax(e_f.matmul(emb_table.t()),
                                   dim=-1).reshape(b, t, n, -1)
            per_pass[-1]["log_pi"] = log_pi

        return {"log_b": log_final,
                "region_summary": summary,
                "weights": w_out,
                "per_pass": per_pass,
                "state_final": state_prev}

    # ------------------------------------------------------------------
    def forward(self, rows: torch.Tensor, emb_table: torch.Tensor,
                tau0: float = 1.0, hard_mode: bool = False,
                floor: float = 0.0, training: bool | None = None,
                ablate_dot: int = -1, pool_only_dot: int = -1) -> dict:
        """rows [B, T, d] -> the region's consensus and diagnostics.

        floor: the per-dot weight floor eps (spec 04 section 3); callers hand
        0.1/N during training and 0 for the final phase / inference.
        """
        if training is None:
            training = self.training
        if self.head_mode == "hidden":
            return self._forward_hidden(
                rows, emb_table, tau0, hard_mode, floor, training,
                ablate_dot=ablate_dot, pool_only_dot=pool_only_dot)
        return self._forward_prob(
            rows, emb_table, tau0, hard_mode, floor, training,
            ablate_dot=ablate_dot, pool_only_dot=pool_only_dot)

    def _forward_prob(self, rows: torch.Tensor, emb_table: torch.Tensor,
                      tau0: float, hard_mode: bool, floor: float,
                      training: bool, ablate_dot: int = -1,
                      pool_only_dot: int = -1) -> dict:
        if self.interleave:
            # only the fast path implements the between-pass re-read; the
            # prob-space path would silently read stale keys (and its
            # consensus machinery is unused by every arm anyway).
            raise NotImplementedError(
                "interleave is implemented in _forward_hidden only; set "
                "head_mode='hidden' (or fast_dot_math=True)")
        device = rows.device
        b, t = rows.shape[0], rows.shape[1]
        n = self.n_dots

        if self.fused_read:
            comp = self._compact_memory(rows)
            winds = None
        else:
            comp = None
            one = self._window_memory(rows, device)
            winds = [one] * self.n_passes
        shared = {} if self.cache_attention else None
        caches = [shared] * self.n_passes
        state = self.dots.initial_state((b, t))
        trust = None
        w_prev = None
        state_prev = None
        log_b_prev = None
        per_pass = []
        balance_usages = []

        # chunked consensus (speed opt 4): rows per consensus slice; 0 or
        # >= f disables chunking (single slice = the pre-opt-4 math exactly).
        # DEFAULT OFF: measured on the bench (results/bench_opt4_bf16.json,
        # vocab2/batch16/V=2048), chunk 64 was a 1.9x SLOWDOWN (10.13 vs
        # 5.43 s/step) — the [B,T,N,V] temporaries fit RAM, so slicing only
        # breaks GEMM batching. Keep the knob for memory-tight big-vocab
        # runs where the same block approaches GB scale.
        f_total = b * t
        chunk = f_total
        try:
            cz = int(os.environ.get("IECNN_CONS_CHUNK", "0"))
        except ValueError:
            cz = 0
        if 0 < cz < f_total:
            chunk = cz

        # dot dropout (spec table at E4: "5% of steps, one random dot masked
        # per region"): active only in training; the SAME dot is masked across
        # this region's passes so the region behaves as if the dot were absent.
        dot_mask = None
        if training and self.dot_dropout > 0 and torch.rand(()) < self.dot_dropout:
            k = int(torch.randint(0, n, ()))
            dot_mask = torch.ones(n, device=device, dtype=rows.dtype)
            dot_mask[k] = 0.0

        for p in range(1, self.n_passes + 1):
            if self.fused_read:
                wind_k = wind_v = valid = None
            else:
                wind_k, wind_v, valid = winds[p - 1]
            attn_cache = caches[p - 1]
            tau_p = tau0 * (self.kappa ** (p - 1))
            if p == 1:
                err = torch.zeros(b, t, n, 3, device=device, dtype=rows.dtype)
            if p == 1 or not self.use_weights:
                h_pool = torch.zeros(b, t, n, self.d_s, device=device, dtype=rows.dtype)
            else:
                pooled = torch.einsum("bfn,bfnd->bfd", w_prev, state_prev)  # [B,T,d_s]
                h_pool = pooled[:, :, None, :].expand(b, t, n, self.d_s)
                # ^ every dot reads the SAME pooled opinion (spec 01, input table)
            if self.fused_read:
                out = self.dots(
                    None, None, None, h_pool, err,
                    round_idx=p - 1, state=state,
                    emb_table=emb_table, attn_cache=attn_cache,
                    k_rows=comp[0], v_rows=comp[1],
                    rel_weight=self.rel_emb.weight,
                    fused_backend=self.window_read_backend)
            else:
                out = self.dots(wind_k, wind_v, valid, h_pool, err,
                                round_idx=p - 1, state=state,
                                emb_table=emb_table, attn_cache=attn_cache)
            state_prev = out.state

            # ---- consensus + pooling, chunked over rows (speed opt 4) ----
            # The [., N, V] chain (exp, loo, JS, scores, weights, pool) is
            # memory-bound: whole-tensor it streams hundreds of MB through a
            # small L3 several times per pass. In `chunk`-row slices the
            # working set stays cache-hot and the big temporaries (loo, m,
            # logm) exist only per chunk. chunk == f reproduces the previous
            # single-slice math op-for-op (same ops, same order); only the
            # pooling GEMM's reassociation differs (last bit).
            f = b * t
            log_pi_f = out.log_pi.reshape(f, n, -1)          # contiguous views
            gamma_f = out.gamma.reshape(f, n)
            trust_term_f = out.trust_term.reshape(f, n)
            state_f = out.state.reshape(f, n, self.d_s)
            err_f = err.reshape(f, n, 3)
            w_prev_f = w_prev.reshape(f, n) if w_prev is not None else None
            trs, ws, lbs, vos, ens = [], [], [], [], []
            for i in range(0, f, chunk):
                sl = slice(i, min(i + chunk, f))
                tr_c, w_c, lb_c, v_c, en_c = self._pass_consensus(
                    log_pi_f[sl], gamma_f[sl], trust_term_f[sl],
                    trust[sl] if trust is not None else None,
                    state_f[sl], err_f[sl],
                    w_prev_f[sl] if w_prev_f is not None else None,
                    log_b_prev[sl] if log_b_prev is not None else None,
                    dot_mask, p, tau_p, hard_mode, floor,
                    ablate_dot=ablate_dot, pool_only_dot=pool_only_dot)
                trs.append(tr_c); ws.append(w_c); lbs.append(lb_c)
                vos.append(v_c); ens.append(en_c)
            if self.use_weights:
                trust = torch.cat(trs, 0)
            w_f = torch.cat(ws, 0)
            log_b_f = torch.cat(lbs, 0)
            v_out = torch.cat(vos, 0) if self.verifier is not None else None
            # error features for the NEXT pass, computed now (chunk-wise) so
            # this pass's pi/loo never have to be kept whole
            if p < self.n_passes:
                err = torch.cat(ens, 0).reshape(b, t, n, 3)
            w = w_f.reshape(b, t, n)
            log_b = log_b_f.reshape(b, t, -1)
            if (self.balanced_consensus and training
                    and dot_mask is None and ablate_dot < 0
                    and pool_only_dot < 0):
                balance_usages.append(w_f.detach().mean(dim=0))
            per_pass.append({"log_pi": out.log_pi, "weights": w,
                             "log_b": log_b, "gamma": out.gamma,
                             "state": out.state, "tau": tau_p,
                             "verifier": (v_out.reshape(b, t, n)
                                          if v_out is not None else None)})
            log_b_prev = log_b_f
            w_prev = w

        self._update_consensus_balance(balance_usages)

        w_final = per_pass[-1]["weights"]
        summary = torch.einsum("bfn,bfnd->bfd", w_final, state_prev)  # [B, T, d_s]

        if hard_mode and self.use_weights:
            w_hard = consensus.hard_top_m(w_final, self.hard_top_m)
            log_final = consensus.pool_log_linear(per_pass[-1]["log_pi"], w_hard)
            w_out = w_hard
        else:
            log_final = per_pass[-1]["log_b"]   # [B, T, V] (log_b_prev is the
            w_out = w_final                     # chunk-layout [f, V] twin)

        return {"log_b": log_final,              # [B, T, V] region consensus
                "region_summary": summary,       # [B, T, d_s] for the next memory
                "weights": w_out,                # [B, T, N]
                "per_pass": per_pass,
                "state_final": state_prev}
