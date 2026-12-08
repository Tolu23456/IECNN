# UBM token-in / byte-out hybrid — 2026-12-06

**Verdict: build Option 2** — the only cheap (3.3x fewer MACs/byte, 3.59x
text/step) AND byte-exact (a name's first byte is a free 256-way choice) design.
Anchor `x5-rr2`: 829,760 MACs/token, 835,378 params.

## Chosen design
- **In:** base ids via `CompositionalBaseEmbedding`: a base row = sum of shared
  256 byte rows along `parts`, zero new vocab params.
- **Backbone:** unchanged `x5 rr2 3-dot lug` per base; optional `rows=`;
  `rows=None` bit-identical (tested).
- **Out:** parallel per-base byte decoder (untied `d_s→256`, zero-init rank-8
  prefix) emits the next base's expansion.
- **Copy:** `suffix_copy` on raw bytes (3-byte cue, 2-byte gap intact),
  re-attached at byte level; backbone copy off.
- **Guardrail:** each base's first byte is its own `is_start` slot, so a name's
  first byte is emitted alone; whole-base scoring is out.

### What is not solved yet: generation

This prototype is **teacher-forced**. During training the target base's length
comes from the tokenizer, so `is_start` and the block layout are free. At
sampling time nothing says when the current base ends: the decoder has no
end-of-base output, so it cannot close a base and advance the backbone. Two
fixes, neither implemented:

* a one-scalar `end_of_base` head on `h` (1 parameter), trained on the corpus's
  base boundaries; sample bytes until it fires, commit the base, run one
  backbone step;
* an online re-tokenizer: emit bytes, re-encode the last 32 bytes with UBM, and
  commit bases far enough behind the frontier to be stable (no new parameters,
  but a bounded lag in the coarse state).

Until one exists, the efficiency numbers are **training/step and bits/byte**,
and the first-byte guarantee is a **scoring** property. A generation claim
needs the end head plus a sample probe. This is also the honest answer to
"why not just use the tokenizer": UBM token boundaries are not causal, so a
pure base-output model must either predict a whole base id (disqualified by the
first-byte guardrail) or decide the boundary after the bytes exist. The byte
decoder exists to keep that decision at the byte level.

## Four options (v4 3.59 chars/base)
| design | params | MACs/byte | chars/256 | s/step | 1st byte |
|---|---|---|---|---|---|
| 1 byte+base-read | 835k | ~840k | 256 | 1.00 | yes |
| **2 token-in/byte-out** | **863k (+3.3%)** | **249k (3.3x↓)** | **919 (3.59x)** | **1.08 (1.10–1.12 wall)** | **yes** |
| 3 base-head | 1.85M (+122%) | 514k (1.6x↓) | 919 | 2.22 | **no** |
| 4 pure BPE | 1.82–2.87M | 514k | 919 | 2.22 | **no** |

## Measured, real TinyStories val
2.0 MB, 1,998,807 chars (`reports/ubm_hybrid_stats_2026-12-06.json`).

| vocab | V | chars/tok | named-X (mean; 3+) | cost |
|---|---|---|---|---|
| v1 | 512 | 2.040→2.024 | 1.003; 2/1221 | −0.8% |
| v3 | 4096 | 3.318→3.128 | 1.368; 161/1221 | −5.7% |
| v4 | 8192 | 3.589→3.353 | 1.598; 265/1221 | −6.6% |

Free v4 swallows ≥3 bytes of 21.7% of real names (265/1221), 9/200 generated;
the guard forces one exposed byte. Zero exposure impossible.

## Pre-registered 360 s screen
One session/corpus/`data_fp`, same seed: `x5-rr2` vs v4 free hybrid.
**GO** = chars/step ≥1.5x at s/step ≤1.15x, bits/byte not worse beyond seed
noise, params ≤+10%, first-byte test green; k=0 recall is a no-regression check
(0/20), not the gate. Screening only; ≥2 seeds for claims.

## Files / commits
`models/base_embed.py`, `models/base_out.py`, `models/iecnn.py`,
`scripts/finetune_ts_bases.py`, `scripts/measure_ubm_hybrid.py`,
`tests/test_ubm_hybrid.py`; commits `a58dbbc` probe, `f284f43` models,
`720a0b3` train, `bae94a0` tests.

## Unfinished / next
No local torch: runner and torch tests compile/skip, never run; byte copy not
end-to-end exercised. **Next:** one Kaggle CPU smoke:
`finetune_ts_bases.py --vocab UBM/vocab_v4.json --smoke --steps 120`.
