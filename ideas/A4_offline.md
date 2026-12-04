# A4 — offline findings

_(draft-in-progress; being extended. Numbers marked TODO are placeholders, never claims.)_

**Bottom line** (≤5 lines)
- **The clamp at ext=8 is the biggest unexamined modelling choice on the global arm.** With a global k=4 index the extension distribution has a long tail the windowed arm never had (windowed: 10.8% of firing positions reach 8+; global: TODO%), so `min(ext,8)` collapses every one of those positions to the same gate logit while the gate's sweep optimum on the windowed arm sat at b≈0.25–0.29 per unit ext — i.e. the parameter is at its optimum **inside the clamp**, never tested beyond it. This is a mechanism candidate, not a retune: the input mapping changes, not a tuned value.
- **The 0.0138 windowed oracle is the wrong ceiling for the global arm** (sc3g4 −0.0845 vs sc3ev). TODO: global per-position oracle.
- **Residual decomposition (windowed, deployed vs per-position oracle): TODO** — concentrated vs diffuse verdict.
- Faithfulness / alignment: every table below states its requirement class (model-free vs needs-checkpoint) and its assertion. TODO.
- Corrections to the record: TODO.

## Findings

### 1. Clamp audit — global k=4 extension distribution (model-free)
**What I measured.** TODO: build a global last-occurrence table for k=4 over an enwik8 val slice with 4 MB of train history prepended; record (extension capped for reporting, follower correctness) at each of the 160×256 protocol positions; report the share and accuracy of ext buckets 0..7, 8, 9–15, 16–31, 32–63, 64–127, 128+.

**Table.** TODO.

**What it means.** TODO (mechanism vs artefact).

**What it would take to use it.** TODO (arm, expected bpc, cost).

### 2. Deployed-vs-oracle residual, decomposed (needs checkpoint)
TODO.

## Decomposition of the 0.0038 residual
TODO — explicit verdict: concentrated (worth a mechanism) or diffuse (family closed).

## Corrections to the record
TODO.

## Artifacts
| path | requirement class | py_compile |
|---|---|---|
| `scripts/probe_idea_a4_clamp.py` | model-free | TODO |
| `scripts/probe_idea_a4_residual.py` | needs-checkpoint | TODO |

## What I could not do
TODO.
