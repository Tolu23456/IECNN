# Report: P04 Where does the skill come from?
**Correction note (2026-12-30):** The 0.08 bpb pooled-sd noise threshold referenced in this report was withdrawn; under the corrected 1-seed paired rule a difference <0.03 bpb is UNCLEAR (the A−B 0.0174 bpb gap is inside that band, but B−A still falls 0.3174 bpb short of the pre-registered >=0.30 gate regardless of noise). The metric values below are unchanged historical records.
**In one sentence:** On T4, removing dot beliefs from the chain readout does not hurt (B 3.1922 is 0.0174 bpb better than full A 3.2096, well inside the 0.08 bpb noise threshold), while removing the chain readout costs 0.8419 bpb (C 4.0515), so **dots contribute essentially nothing and the chain readout carries the skill**.
**Status:** DONE
| Run | bpb | params | steps | seeds | wall s | record file |
|---|---:|---:|---:|---:|---:|---|
| A full chain + dot beliefs | 3.2096 | 62,834 | 5000 | 0 | 444.3 | `results/p04_where_is_skill/p04_A_full.fullval.json` (plus `.metrics.json`, `.config.json`) |
| B readout-only chain, uniform unary | 3.1922 | 62,834 | 5000 | 0 | 442.5 | `results/p04_where_is_skill/p04_B_readout_only.fullval.json` (plus `.metrics.json`, `.config.json`) |
| C dots-only factorized | 4.0515 | 46,226 | 5000 | 0 | 382.7 | `results/p04_where_is_skill/p04_C_dots_only.fullval.json` (plus `.metrics.json`, `.config.json`) |
| D frozen train-unigram unary + chain | 3.1951 | 62,834 | 5000 | 0 | 427.2 | `results/p04_where_is_skill/p04_D_unigram_unary.fullval.json` (plus `.metrics.json`, `.config.json`) |

All four runs completed 5,000 steps (`stop_reason="steps"`), batch 32, seed 0, same 200 KB train-only UBM (vocab 543, fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`), 10 MB train / 500 KB val slices, test never read; every checkpoint was evaluated on all **94,418** non-overlapping full-val blocks (`eval_batch_size=256`); total kernel **1800.37 s** (`results/p04_where_is_skill/p04_skill_summary.json`, `p04_skill_manifest.json`, `p04_where_is_skill_kernel.log`). A reproduced P03 seed-0 full-val 3.2096 exactly. D's frozen unigram buffer was verified (`frozen_unigram_verified: true`; add-1 smoothing over 7,704,816 train-slice tokens). C's best step was 4500; A, B, D best step 5000.

Per-spot full-val bpb (`p04_*.fullval.json`):
| Variant | Per-spot bpb |
|---|---|
| A full | [3.2157, 3.2127, 3.1919, 3.2182] |
| B readout-only | [3.2007, 3.1945, 3.1752, 3.1984] |
| C dots-only | [3.4519, 4.0946, 4.2774, 4.3814] |
| D unigram unary | [3.2082, 3.2005, 3.1778, 3.1941] |

A per-round full-val bpb (round-r workspace beliefs substituted into the trained chain law; round 4 equals final bpb): round 1 **3.2250** (unary 4.2617), round 2 **3.2087** (4.2308), round 3 **3.2095** (4.2284), round 4 **3.2096** (4.2283). Round 2 is marginally best; all post-round-1 movement is <0.017 bpb and within noise. A's final dot-belief unary bpb is 4.2283, while C's factorized product final beliefs reach 4.0515 (0.1768 lower), so training dots through the chain did not improve the dot beliefs themselves.

Contributions (`results/p04_where_is_skill/p04_skill_summary.json`):
- **Dots contribute little: A − B = +0.0174 bpb, so the gate margin B − A = −0.0174 bpb** (uniform unary beats dot beliefs; full is 0.0174 bpb worse, short of the pre-registered B − A >= 0.30 bpb margin by **0.3174 bpb**, and inside 0.08 noise).
- **Chain readout carries the skill: C − A = +0.8419 bpb** (A − C = −0.8419; factorized dots-only is 0.84 bpb worse than full).
- D unigram chain minus A: A − D = +0.0145 bpb; B − D = −0.0030 bpb (D also beats full A, slightly beats B).

**Predicted vs got:** Pre-registered prediction: A ~3.21, B 3.5-3.7, C ~4.2, D ~3.4-3.6, dots 0.25-0.45 bpb and B−A >= 0.30 at risk. Got A 3.2096, B **3.1922**, C **4.0515**, D **3.1951**, and **B−A = −0.0174 bpb** (A−B = +0.0174; uniform-unary chain beats full), short of the 0.30 gate margin by **0.3174 bpb**. Expected 30-40 min; kernel took 1800.37 s (30.0 min).
**What surprised me:** Both B (uniform unary) and D (frozen train unigram unary) beat full A on every spot. Even the frozen unigram chain is as good as the full dot-belief chain. Settlement rounds barely change final bpb after round 2. The readout is doing nearly all of the work in the current N=1 config.
**What I changed (commit):** Added `unary_source` (`"dots"` default, `"uniform"`, `"unigram"`), frozen unigram buffer and `record_round_beliefs`/`record_round_bpb` evaluation in `src/iecnn/torch_model.py` and `src/iecnn/train.py`, four variant configs in `configs/g4open/p04_*.json`, tests, and `kaggle/p04_where_is_skill_body.py` (commit `5c3e591`); fixed the tiny-UBM vocab assertion in `tests/test_torch_model.py` (commit `0ae771b`, CI 67 passed plus smoke and 30-step copy gate green). Saved records under `results/p04_where_is_skill/`, updated `summary.md`, `results/README.md`, `docs/results.md`, `.context/decisions.md`, and this report.
**What I did not check:** Seed 0 only (so 0.017 bpb variants are single-seed noise differences); no baseline rerun (P03 fixed full-val anchors reused, seed 0 2.9807); no 20,000-step runs, no generation samples, no N>1 or arm changes, no full-corpus unigram (D uses the 10 MB train slice only), and no test split.
**Recommended next step:** Run `pack/prompts/P05_n_sweep.md` on `experiments/g4-open`; given this N=1 result, explicitly test whether multiple dots and specialization can make dot beliefs contribute, and keep treating the current dots as non-contributing until B − A clears the pre-registered >= 0.30 margin above noise.
