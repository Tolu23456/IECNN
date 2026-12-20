# Architecture as implemented (2026-12)

This is the **as-built** description of the model that is being trained on
enwik8, not the original design spec. For intent, see `papers/`; for why parts
of it were removed, see `docs/why_behind.md` and `docs/lean_iecnn.md`.

The live mechanism arms are the hidden-head block frontier and its SwiGLU
variant:

```
iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c
iecnn-n3-x5-p1-ln-decay-d128-w341-rr2-c-glu
```

The suffix-index and other shortcut arms from earlier campaigns were physically
removed on 2026-12-18; configs that still actively request those mechanisms fail
loudly at construction. Historical numbers remain in the ledgers.

Arm names are generated, not hand-written: the string is a readable encoding of
`n_dots` / `n_passes` / cell / dimensions / block / extra mechanisms. The
registry is `scripts/ab_small.py` (`ARMS` dict); the config builder is
`scripts/arm_specs.py:iecnn`.

## Data path

Byte-level, vocab 256 (the tied `nn.Embedding` in `models/iecnn.py`). enwik8,
canonical split: train = bytes `[0, 90 MB)`, val = `[90 MB, 95 MB)`, last 5 MB
never touched. Context `T=256`, batch `B=32` (harness constants, identical for
every arm).

```
tokens ──► base embedding ──► Region (one region, N dots, P passes) ──► head stack ──► logits
```

`models/iecnn.py:IECNN` is a thin shell: it stacks `n_regions` regions, applies
region weighting, and owns the final output. Every current arm is `n_regions=1`.

## The dot population (`models/dot.py:DotPopulation`)

`N=3` dots share one parameter set. Per pass `p`, each dot `n` has:

- a **query** `q[p, n] ∈ R^{d_q}` (`self.q`), orthogonally initialised;
- a scalar **confidence / weight** that the consensus uses.

A dot does not own an attention matrix. All dots read the *same* gathered
window (next section) and differ in the query they score it with, plus their
state.

### How a pass reads memory

The live read is a local contiguous causal window. The last `span=8` positions
are gathered once (`models/memory.py:gather_windows`) into `[B, T, w, d_q]`, a
single relative distance embedding is added, and every dot scores that tensor
with its own query: `scores[b,t,n,w] = <k[b,t,w], q[n]>`. This is one GEMM over
the whole population — the read is a small fraction of MACs (see
`lean_iecnn.md`), and this is deliberate. The old global prefix read, content
query, and alternate window geometries were removed on 2026-12-18.

The gathered keys come from one place:

```
_project_keys(rows)  # models/region.py
    = w_k(rows)                              # shared across dots
    + U_n (V_n^T rows)   if k_residual > 0   # per-dot rank-r key residual
```

Opt-in fused read (`model.fused_read: true`, `model.window_read_backend:
python|rust|auto`): `Region._compact_memory` keeps the compact projected rows,
and `models/memory.py:window_read` turns the relative embedding into a
per-slot score bias, runs the causal softmax on the small `[B,T,N,w]` score
tensor, and contracts values slot-by-slot from the padded row stream. This
avoids materializing `[B,T,w,D]` key/value windows. The default `fused_read:
false` keeps the gathered path bit-identical. The Rust backend is the
dependency-free `memory_rs/` cdylib (CPU fp32 C ABI, forward+backward);
`python` is the canonical reference and `auto` falls back to it when the
library is unavailable. Fused read rejects incompatible flags (`interleave`,
`read_heads>1`, non-soft read, `no_lag0`, reference dot math).

Opt-in balanced consensus (`model.balanced_consensus: true`, prob head only):
each pass has a detached `[P,N]` logit bias added after temperature scaling
in `consensus.compute_weights`. During training, after each non-diagnostic
forward, the bias moves opposite to the pass's mean dot usage
(`consensus.balance_rate`, clipped by `consensus.balance_clip`), promoting
underused dots without labels or fixed roles. It starts at zero, is not
updated in eval, and adds no state_dict entries when off.

Matched full clean A/B (2026-12-20, seed 0, 25,000 s): the baseline scored
1.62361 full-val bpc with effective_dots 1.55; balanced consensus scored
1.64629 with effective_dots 1.00 and weights collapsed onto dot 3. The
detached bias saturated at its ±5 clip while the learned trust scores adapted
past it, so this prototype is a documented negative result and stays
default-off.

`k_residual` is a **tested and rejected** mechanism (2026-12-10,
`-kres8`/`-kres4` arms). It is zero-initialised in `U`, so step 0 is
value-identical to the shared-key model. It lost by +0.0050/+0.0078 bpc at +6%
step time, and a weight-space probe showed the residual learned but the key
participation ratio stayed 1.61 → 1.67 of 16 (`reports/kres_900s0.md`). The
mechanism remains in the code as a flag-gated, off-by-default experiment; clean
mode rejects it.

## The block (post-pool)

After the dots settle, their distributions are pooled (`pooling="log_linear"`),
and the pooled summary goes through the **post-pool block**, which is the main
parameter and compute lever:

- `head_post=512`, `head_post_layers=5` — a 5-layer residual MLP-ish stack at
  width 512 (`x5`);
- `read_ln`, `head_ln` — LayerNorm before the read and on the head;
- `post_glu` — optional SwiGLU (`w2(silu(w1 u) * w3 u)`) in the post-pool
  block, flag-gated off by default; at `head_post=341` it is iso-param/iso-MAC
  with the 512-wide GELU block and is the live block-side experiment;
- `reread=2` (`rr2`) — two extra re-read passes after pooling, with their own
  small QKV (`rr_q/rr_k/rr_v`) and spans;
- the head is **tied** by default; `per_dot_logits=False` means dots emit
  features, not 256-way logits (per-dot logits cost compute and never paid here).

The block is the only lever that has repeatedly moved bpc at this scale. The
read mechanisms are affordable but, so far, nearly inert.

## Removed shortcuts

The suffix-copy/global-copy channels, n-gram bias, id/key lags, content-query
paths, global/prefix reads, alternate windows, slot tables, messages and other
shortcut mechanisms were physically removed from IECNN on 2026-12-18. They are
not merely disabled in clean mode: old configs that actively request them raise
`ValueError` at model construction. Historical measurements remain in
`DECISIONS.md` and `reports/`.

## Consensus and pruning (`models/consensus.py`)

Dots are combined by learned weights; `use_weights=True`. A dot's influence can
fade (the historical "pruning"), but no dot is deleted. Measured effective
population is ~2.93 / 3, i.e. the committee is *not* using three independent
opinions — this is the observation behind the "dots learn only a few small
things" line of experiments.

## What was removed, and why (do not rebuild these)

These were measured and lost. They are also in the do-not-reopen list in
`DECISIONS.md`; keep that list as the source of truth.

- **Heavy cell (78% of MACs).** Replaced by the lean GRU (`lug`) cell.
- **Per-dot content query (`query_per_dot`)** and the other read shortcuts:
  removed from the code entirely.
- **Per-dot key residual (`k_residual`).** Worse at equal wall clock and equal
  tokens, at +6% step time; the learned residual does not separate the key
  spaces (PR 1.61 → 1.67 of 16). The last read-side lever; retained off by
  default and rejected by clean mode.
- **Wider dot cell (`ds128`).** Flat-to-worse: cell capacity is not the
  constraint. Together with the two rows above, **every read-side axis is
  closed**.
- **Regions >1, UBM at this scale.** Never paid at 835k.
- **Messages, global/prefix reads, suffix/global copy, content queries,
  alternate windows, slots, ngram bias, id/key lags, head skip/rank.** Removed
  from the code; old configs requesting them fail loudly.

## Where to look in code

| Concern | File |
|---|---|
| dot population, reads, per-pass recurrence | `models/dot.py` |
| window gather, region rows | `models/memory.py` |
| keys/values, block, head, removed-key guards | `models/region.py` |
| top-level assembly | `models/iecnn.py` |
| consensus / weights | `models/consensus.py` |
| arm registry + training loop + audits | `scripts/ab_small.py` |
| config builder | `scripts/arm_specs.py` |
