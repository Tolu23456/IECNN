# Architecture as implemented (2026-12)

This is the **as-built** description of the model that is being trained on
enwik8, not the original design spec. For intent, see `papers/`; for why parts
of it were removed, see `docs/why_behind.md` and `docs/lean_iecnn.md`.

The current frontier arm is:

```
iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3g4
  835,378 params   ~0.0275 s/step (T4)   enwik8 1.6786 / 1.6781 (seeds 0/1)
```

and the matched control used for mechanism A/B is the same arm without the
suffix index:

```
iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c     ~1.83 bpc at 900 s
```

Arm names are generated, not hand-written: the string is a readable encoding of
`n_dots` / `n_passes` / cell / dimensions / block / extra mechanisms. The
registry is `scripts/ab_small.py` (`ARMS` dict); the config builder is
`scripts/arm_specs.py:iecnn`.

## Data path

Byte-level, vocab 256 (`models/base_embed.py` → `models/base_out.py`). enwik8,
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
- a **state update** `u_q` (`self.u_q`) that maps the dot's own hidden state into
  query space, so a dot can ask a question that depends on what it already
  concluded (`_forward_fast`, `_forward_reference`);
- a scalar **confidence / weight** that the consensus uses.

A dot does not own an attention matrix. All dots read the *same* gathered
window (next section) and differ only in the query they score it with, plus
their state.

### How a pass reads memory

Two structurally different reads:

1. **Window read (local).** The last `span=8` positions are gathered once
   (`models/memory.py:gather_windows`) into `[B, T, w, d_q]`, a single relative
   distance embedding is added, and every dot scores that tensor with its own
   query: `scores[b,t,n,w] = <k[b,t,w], q[n]>`. This is one GEMM over the whole
   population — the read is a small fraction of MACs (see `lean_iecnn.md`), and
   this is deliberate.
2. **Global prefix read (unbounded).** `_global_ctx` computes, for each dot, a
   score against every earlier position and a causal prefix scan over them
   (`cumsum`; `scan_mode="hillis"` is the alternative). Cost is `O(T)` per dot
   rather than `O(T²)` because the scan replaces the `[B,T,T]` matrix. This is
   where the long-range capability comes from.

The gathered keys and the prefix keys both come from one place:

```
_project_keys(rows)  # models/region.py
    = w_k(rows)                              # shared across dots
    + U_n (V_n^T rows)   if k_residual > 0   # per-dot rank-r key residual
```

`k_residual` is a **tested and rejected** mechanism (2026-12-10,
`-kres8`/`-kres4` arms). It is zero-initialised in `U`, so step 0 is
value-identical to the shared-key model. Its purpose was to test whether dots
can differ in *what they look up*, not only in *what they ask*: `query_per_dot`
varied only the query while all dots shared `w_k`, and it also lost. Both lost:
`kres` by +0.0050/+0.0078 bpc at +6% step time, and a weight-space probe showed
the residual learned but the key participation ratio stayed 1.61 → 1.67 of 16
(`reports/kres_900s0.md`). The read axis is closed; the mechanism remains in the
code as a flag-gated, off-by-default experiment.

## The block (post-pool)

After the dots settle, their distributions are pooled (`pooling="log_linear"`),
and the pooled summary goes through the **post-pool block**, which is the main
parameter and compute lever:

- `head_post=512`, `head_post_layers=5` — a 5-layer residual MLP-ish stack at
  width 512 (`x5`);
- `read_ln`, `head_ln` — LayerNorm before the read and on the head;
- `global_decay` — a learned per-slot decay on the global read;
- `reread=2` (`rr2`) — two extra re-read passes after pooling, with their own
  small QKV (`rr_q/rr_k/rr_v`) and spans;
- the head is **tied** by default; `per_dot_logits=False` means dots emit
  features, not 256-way logits (per-dot logits cost compute and never paid here).

The block is the only lever that has repeatedly moved bpc at this scale. The
read mechanisms are affordable but, so far, nearly inert.

## Suffix index (`sc3g4`, the headline mechanism)

An exact causal match index over the raw byte stream. At each position it looks
up the longest previously-seen suffix match and offers that as a **copy
candidate**, mixed into the output by a learned gate:

- `suffix_copy=4` — max match length tracked;
- `suffix_copy_slope` — a learned score sloping by match length;
- `suffix_copy_global` — the pointer is available to the global read too.

This is a **capability change**, not an efficiency win: the dot model gets
unbounded causal exact-match retrieval while the transformer anchor sees only
`T=256` bytes. It must always be disclosed as such (see the 2026-12-04 entry in
`DECISIONS.md`, including the fact that ~98% of eval pointers land inside val's
own prefix — strictly causal, but not the same information budget as the
anchor).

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
- **Per-dot content query (`query_per_dot`).** Worse in two seeds at equal wall
  clock *and* equal tokens, and collapses all dots onto ~`t-1`.
- **Per-dot key residual (`k_residual`).** Worse at equal wall clock and equal
  tokens, at +6% step time; the learned residual does not separate the key
  spaces (PR 1.61 → 1.67 of 16). The last read-side lever.
- **Wider dot cell (`ds128`).** Flat-to-worse: cell capacity is not the
  constraint. Together with the two rows above, **every read-side axis is
  closed**.
- **Regions >1, messages, UBM at this scale.** Never paid at 835k.
- **Uniform `k_lag`, extra read heads, `gate_agree`, global-exact attention,
  linear-attention global read, span 12/16, ngram bias, id lags.** All measured
  losses or non-movers.

## Where to look in code

| Concern | File |
|---|---|
| dot population, reads, per-pass recurrence | `models/dot.py` |
| window gather, region rows | `models/memory.py` |
| keys/values, block, head, suffix index | `models/region.py` |
| top-level assembly | `models/iecnn.py` |
| consensus / weights | `models/consensus.py` |
| arm registry + training loop + audits | `scripts/ab_small.py` |
| config builder | `scripts/arm_specs.py` |
