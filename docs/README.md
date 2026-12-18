# Documentation map

This repo has three generations of writing in it. Read them in this order:

1. **[`docs/architecture.md`](architecture.md)** — what the model *is* today, as
   implemented (the 835k, N=3 dot frontier). Start here.
2. **[`docs/clean_lane.md`](clean_lane.md)** — the clean UBM-only lane with
   independent dot memory and shortcut guards.
3. **[`docs/protocol.md`](protocol.md)** — how an experiment is run, priced and
   believed. The rules that make the numbers in `DECISIONS.md` comparable.
4. **[`STATUS.md`](../STATUS.md)** — the live map: what is running now, what
   just landed, what is next. Newest entry at the top.
5. **[`DECISIONS.md`](../DECISIONS.md)** — the append-only ledger: every
   measured batch, its numbers, its verdict, and what it falsified.
6. **[`RUNBOOK.md`](../RUNBOOK.md)** — copy-paste commands.
7. **[`reports/`](../reports/)** — one long-form report per campaign.

## Which doc is authoritative

| Question | Authoritative source |
|---|---|
| What runs today? | `models/` + `scripts/ab_small.py` (code), then `docs/architecture.md` |
| What is being tried right now? | `STATUS.md` (top entry) |
| Has this been tried? Did it work? | `DECISIONS.md` (search the mechanism name) |
| Exactly how was a number produced? | the `reports/*.md` for that campaign |
| What is the current best number? | `STATUS.md`, then `reports/lit_scan_*.md` for the frontier arm |
| Original design intent | `papers/` (design-era, **not** as-built) |

## The archive (deliberately kept, not maintained)

These are **design history**, not current documentation. They describe the
original 4-region / 5M-parameter / UBM-tokenizer plan, or the pre-Kaggle
`e11b` training lane. They are useful for *why* the architecture looks the way
it does and should not be updated to match the code.

- `papers/00_overview.md` … `papers/08_evaluation.md` — the v0.1 specification.
  Several mechanisms in it were never built or were removed on measurement
  (regions >1, messages, UBM at this scale). Treat every claim as "intended".
- `docs/why_behind.md` — 2026-11-18 analysis of why the 1.7M `e11b` lane was
  behind a transformer. The diagnosis still holds, but the numbers are from a
  different lane and are not comparable with the current 90/5 split.
- `docs/lean_iecnn.md` — the compute audit that killed the heavy cell. Its
  conclusion (the read is ~0.2% of MACs; the cell and head are the cost) is
  still the reason the current work targets the block.
- `ideas/`, `agentic prompts/` — working notes and the agent brief.
- `notes.md` — empty placeholder.

## Conventions used in the ledgers

- **bpc** — bits per character on the held-out split, byte-level, so bpc ==
  bits per byte.
- **`bpc@eqtok`** — bpc interpolated to the token count that *every* arm in the
  session reached. Use this, not raw `bpc_final`, whenever arms ran at
  different tokens (a throttled host buys fewer tokens per second).
- **flags-off identity** — every mechanism must be a no-op with its flag off,
  and (where it has a zero-init factor) an exact no-op at step 0.
- **`DRY k/k`** — the kernel's per-arm build + one fwd/bwd + val + pointer audit
  pre-flight. No timed arm starts unless every arm passes.
- **`data_fp`** — fingerprint of the exact train/val byte ranges. Two runs are
  only comparable when this matches.
