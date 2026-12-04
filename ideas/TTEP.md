# The Thousand Eye Protocol (TTEP) — draft v0

A generation benchmark for tiny byte-level language models on TinyStories.
Status: **proposal**, not yet run. No GPU until the protocol is agreed.

## Why it exists

`bpc` measures next-byte prediction. It cannot show whether a 0.8M-parameter
model *writes a story*, and this campaign already measured the disagreement:
two arms can sit 0.03 bpc apart and differ by "the the the" vs a sentence. The
long-text probe also found that **cross-prompt LCS is the only statistic that
caught a mode collapse** — within-sample repetition, d2 and self-bpc were all
blind to it, and a falling self-bpc marked drift *into* a groove. TTEP turns
that lesson into a benchmark: many prompts, one generation each, and the score
rewards following the prompt without collapsing to a shared attractor.

## Corpus and split

- Corpus: `roneneldan/TinyStories`, byte-level, `V = 256`.
- Source of record: the **parquet rows** (one story per row), not the 1.9 GB
  flat text file. The HF dataset-server confirms 21,990 valid stories, so the
  prompt set is drawn from rows, not from separator parsing.
- Train: a **fixed, seeded 100 MB story-level sample** of the train shards,
  written to `tiny_train.txt` with `<|endoftext|>` between stories and a
  recorded sha256. A story-level sample, not the file prefix: the shards may
  be ordered, and a prefix would silently be one slice of the generator's
  prompt distribution.
- Eval and prompts: the official validation shard (19 MB, 21,990 stories),
  disjoint from train. No overlap is possible because they are separate
  official splits.
- Why 100 MB: the global index is ~2 bytes/position of output tables plus a
  ~25–50 bytes/position build peak, so 100 MB is ~200 MB of tables and ~3–5 GB
  peak (fits a 14 GiB T4); 1.9 GB would be ~3.8 GB of tables and a 50–90 GB
  build peak, which does not fit. 100 MB also gives ~2.7 epochs at 900 s, the
  same regime as the enwik8 900 s runs.
- `data_fp` must hash the exact train bytes and the prompt file, and the row
  must carry `B/T/VALW/VALSTRIDE/GCOPY_HIST/GCOPY_CAP/k` (A5 Round 5: the
  current `data_fp` omits the protocol).

## The thousand eyes

- **1000 prompts**, drawn once from the valid split and frozen as
  `data/ttep_prompts.txt` with a sha256. Every submission uses the same file.
- Each prompt is the **first sentence** of a held-out story, 32–128 bytes,
  ending at `.`/`!`/`?`, deduplicated by its first 64 bytes.
- A prompt must contain at least one capitalized token (a name or place) so
  retention is measurable; otherwise it is skipped.
- The prompt is fed verbatim; the model writes the continuation.

## Decode (fixed for every arm)

Byte-level, temperature 0.7, top-k 40, seed 1234, max 512 bytes, stop after
4 sentence-ending marks or a blank line. Batched across prompts (B = 32) so
1000 stories cost ~16k batched forwards, not 512k sequential ones. The online
copy index (`models.generate.OnlineCopyIndex`) runs per sequence, so batching
does not change it.

## Metrics (deterministic; no LLM judge)

| id | name | definition | direction |
|---|---|---|---|
| R | retention | fraction of the prompt's capitalized tokens (names/places) that appear in the continuation; fallback to non-stopword content tokens if none | higher |
| D | diversity | `1 − mean pairwise LCS / mean length` over the 1000 continuations, plus `collapse_rate` = fraction of pairs with LCS ≥ 64 B | higher |
| F | fluency | bpc of the continuation under a **frozen order-5 byte n-gram** trained on the train split, conditioned on the prompt | lower |
| S | structure | fraction of continuations with ≥2 sentence marks that end at a sentence boundary within the budget | higher |
| C | cost | wall-clock seconds per 1000 stories and MACs/story | lower |

`F` is deliberately a **model-free reference**, not the candidate and not the
transformer: a candidate cannot improve its own score by being the scorer. The
order-5 n-gram is trained once on the train split and frozen with the prompt
file.

**No composite is hidden.** Report all five. If a single leaderboard number is
required, the proposed fixed score is

```
TTEP = 0.35 R + 0.25 D + 0.25 (1 − F / F_unigram) + 0.15 S
```

with `F_unigram` the order-0 bpc on the valid split, and `C` reported beside it
(never folded in). The weights are a disclosed choice, not a measurement.

## Fairness protocol

- One session, same wall clock, same `B/T`, same `data_fp`, same prompt file,
  same decode. Every claim is in-session.
- **The transformer is no longer a generator.** The generation anchor is the
  same dot architecture with the index off (`sc3ev`, or `sc3g4` with the
  channel shut), so every TTEP claim is "index vs no index" *inside the dot
  family*. The transformer may appear only as an optional frozen reference
  scorer, never as a contestant.
- Architecture claims need ≥2 seeds or a margin above seed noise. The 360 s
  screen / 900 s confirm discipline carries over.
- Report `bpc_final`, `bpc@eqtok`, tokens and `s/step` beside TTEP, so the
  generation claim and the bpc claim describe the same run.

## Index condition (the one real fork)

`sc3g4`'s channel is a precomputed table; generation now builds it online. Two
tracks, both reported:

- **Track A — streaming (default headline):** the index sees only the prompt
  and the bytes the model has already written. No external memory. This is the
  harder claim and the one a reader will find surprising.
- **Track B — memory:** the index is seeded with the same 4 MB train history
  the eval table was built over, i.e. retrieval-augmented decode. This matches
  how the arm was trained and isolates "can it use a memory" from "can it
  bootstrap a memory from 128 bytes".

A win in Track A is the result worth publishing. Track B is the upper bound.

## Compute budget

- Train each arm for 900 s (360 s only for a screen). The 100 MB corpus and
  the 0.8M model are in the calibrated regime.
- Generate 1000 × 512 bytes batched. Estimate ~30–60 s on a T4 per arm; measure
  it rather than assume.
- Index build: ~1 GB of tables, ~2 min, outside the timed training budget but
  reported with the claim (the same F11 disclosure as the bpc headline).

## Deliverables

1. `scripts/ttep_prompts.py` — build and freeze the 1000 prompts + sha256.
2. `scripts/ttep_eval.py` — batched generation, online index, the five metrics.
3. `scripts/ttep_ngram.py` — frozen order-5 reference scorer.
4. `kernels/ttep-*.ipynb` — one Kaggle kernel per session, same 90/5 discipline.
5. A TTEP table in `STATUS.md` and a ledger row per session.

## Open decisions (need a yes/no before GPU)

1. **Composite:** keep the five metrics only, or the fixed weighted score above?
2. **Fluency reference:** order-5 byte n-gram (model-free, recommended) or a
   frozen small transformer?
3. **Index tracks:** run both A and B, or A only?
4. **Train slice:** 100 MB (recommended, comparable to enwik8) or larger?
