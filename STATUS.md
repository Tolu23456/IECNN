# IECNN status — 2026-12-13

## 2026-12-13 — `sc3ev` confirm: primary passes, capacity anchor wins

* **Ran the pre-registered confirm session on both seeds** (`iecnn-sc3ev-confirm-s0-gpu`,
  `-s1-gpu`; checkout `85a41be`, T4, `data_fp a23bcd55c7/afc1109404`,
  clean `DRY 4/4`, 900 s/arm, `MARK_S=450`). Arms: `tf-swa-c`,
  `tf-d128-l3-c`, copy-shut `x5-rr2-c`, `x5-rr2-c-sc3ev`.
* **Primary PASS**: `sc3ev - tf-swa-c` = **-0.0296 / -0.0245** at equal wall
  clock (**-0.0720 / -0.0647** at the common token floor). Third session in
  the same direction; the windowed-copy read reproduces.
* **Control PASS**: copy-shut `- tf-swa-c` = **+0.0468 / +0.0459**, so the
  session is comparable.
* **Capacity prediction FAILED**: `tf-d128-l3-c` (691,840 params, **0.83x** the
  dot arm) beats `tf-swa-c` by **0.0958 / 0.0847** despite ~20% fewer tokens,
  and beats `sc3ev` by **+0.0662 / +0.0602** at equal wall clock and
  **+0.0428 / +0.0399** at equal tokens. The dot arm's step is also 25-27%
  slower (0.0278 vs 0.0223 s/step).
* **Verdict**: the gap is **capacity/parameter efficiency**, not the copy read
  and not throughput. Per the pre-registration, `tf-d128-l3-c` becomes the
  honest comparator and the claim narrows to **"beats the 408k 1x anchor"**;
  the earlier "target met" was against an under-parameterized `tf-swa-c`.
* Report `reports/sc3ev_confirm_2seed.md`; ledger row appended; checkpoints and
  logs retained under `checkpoints/sc3ev-confirm-s0/` and `-s1/` (gitignored).

## 2026-12-10 — the read axis is closed; block-only from here

* **Ran (`iecnn-kres900s0-gpu`, seed 0, clean `DRY 3/3`, step-0 loss 5.616 on
  all arms, `MARK_S=450`)**: per-dot low-rank **key** residual against the
  matched `x5-rr2-c`. `bpc@eqtok` at the common 251.07M tokens: base **1.8968**;
  `kres8` 1.8979 (**+0.0011**); `kres4` 1.8991 (+0.0023). At equal wall clock:
  base 1.8408, `kres8` 1.8458 (**+0.0050**), `kres4` 1.8486 (+0.0078). The
  per-dot key read also costs **+6% step time** (0.0277 -> 0.0294 s/step), so a
  per-token tie would still be a wall-clock loss.
* **The falsifier fired.** A stdlib weight-space probe
  (`scripts/probe_key_geometry.py`) shows the residual *did* learn (14-17% of
  `||w_k||` on dot 0, near-orthogonal residuals), but the key participation
  ratio stays **1.605 -> 1.674/1.686 of 16** and the between-dot key difference
  spans only **1.17-1.36 of 3** directions. In-session pointer geometry is
  unchanged (`distinct_per_pos` 2.91/2.87/2.88).
* **Verdict: the read axis is CLOSED.** All three ways to grow a dot have now
  failed -- what it asks (`qpd`), how much cell it has (`ds128`), what it looks
  up (`kres`). A dot is a lag reader: a few nearly-parallel directions over a
  shared window, with a ~2.9/3 effective committee. Commit to **Option A,
  block-only**. Revised order: (1) SwiGLU at 2/3 width (iso-param/iso-MAC);
  (2) dot dropout / expert pressure, judged on `alone_bpc`; (3) signed copy
  gate, priced **offline** with a pre-registered >=0.002 out-of-fold delta
  against a re-solved unsigned gate; then MoD, then a ~3-scalar per-dot horizon
  bias. Report: `reports/kres_900s0.md`; ledger row + new order in
  `DECISIONS.md`.

## 2026-12-10 — dot-function experiment in flight

* **`query_per_dot` added**: each dot owns a separate `d x d_q` content-query
  projection instead of sharing one (`query_from_input`). Zero-init, so the
  flags-off model and step 0 are bit-identical; +6,144 params at the frontier.
  Tests in `tests/test_query_per_dot.py` (bit-identity, shape, per-dot
  disagreement, param delta, every dot's query slice gets gradient).
* **Kernel hygiene hardened again**: `mk_kernel.py` now clones into `/tmp`
  (keeps `/kaggle/working` lean), refuses a checkout that lacks the mechanism,
  and bounds the timed run in the *driver* (`run_bounded`), not only inside
  the arm. Covered by `tests/test_preflight.py`.
* **Ran (`iecnn-qpd900s0-gpu`, seed 0, clean: `DRY 4/4`, no slow-gate
  abort, four RESULT rows)**: the 2x2 against the matched `x5-rr2-c`
  control -- base, `qpd`, `ds128`, `ds128+qpd` -- 900 s each on the
  canonical 90/5 split. Equal-wall-clock `bpc_final` and geometry in
  `reports/qpd_2x2_seed0.md`. Headline: `qpd` is **worse** (`+0.0136` bpc)
  and its read **collapses toward one lag** (`distinct_per_pos` 2.9 -> 2.43;
  `dot_dist_back` `[4.33,1.97,0.07]` -> `[1.11,1.26,0.23]`); `ds128` is
  within noise (`+0.0015`). The session ran with `MARK_S=0`, so there is no
  `bpc@eqtok`, and the arms differ by up to 5.9% in tokens -- `ds128`/
  `ds128+qpd` are **not** resolved at equal wall clock.
* **Ran (`iecnn-qpd900s1-gpu`, seed 1, clean `DRY 4/4`)**: same four arms,
  `MARK_S=450`, so `bpc@eqtok` is now real at the common **267.22M-token**
  floor. Δ vs base at equal tokens: `qpd` **+0.0209**, `ds128` **+0.0103**,
  `ds128-qpd` **+0.0018**. Two-seed verdict: `qpd` is a reproducible loss
  (worse in both seeds at wall clock and at equal tokens, and it collapses
  the read in both); `ds128` is not a win; `ds128-qpd` is a tie. **No arm
  beats base: the query axis is exhausted and cell capacity is not the
  constraint.**
* **Ran (`iecnn-kres900s0-gpu`, seed 0)** — superseded by the result at the top
  of this file: it did not pay. The pre-registration below is kept for the
  record. The last untested "grow the dot" axis -- a per-dot low-rank **key**
  residual (`k_residual`, rank 8 and 4, zero-init U, +3,456/+1,728 params,
  applied in both the window and the global prefix read) against the matched
  `x5-rr2-c`. Three arms, `MARK_S=450` for an equal-token read. This was the
  falsifier: if it is flat and the key participation ratio stays ~1.5, the read
  axis is closed for good.
* **GPU: ~1.5 h left after seed 1** (refresh Sat 2026-12-12 00:00 UTC); the
  kres kernel used ~47 min of it.
* **Independent audit (read-only, no torch)**: found and fixed a P0 in the
  shared content-query fast path (`0855307`); four silent-no-op flag
  combinations now raise; `suffix_copy>=8` is refused; the legacy
  `kaggle_runner90.py` carries the clone-in-`/tmp` + preflight + driver-bound
  guards. The qpd arms themselves were never hit. Details and the open
  session risks (`MARK_S=0`, slow-gate exit 0, 40,960-byte val) are in
  `reports/audit_2026-12-10.md`.
* **Literature scan**: ranked shortlist in `reports/lit_scan_2026-12-10.md`.
  The main contradiction to the current design: all three dots share
  `w_k`/`w_v`, so only the *query* was ever differentiated. The next priced
  arm is a per-dot low-rank **key** residual (rank 8, zero-init second
  factor), which gives each dot its own address space; then SwiGLU at
  iso-param, then a signed copy gate priced offline. Cell swaps and aspect
  routing are rejected on measured/tiny-scale evidence.
  **Superseded — see the top of this file:** the key-residual arm ran
  (`kres900s0`) and lost; the read axis is closed and SwiGLU is now the next
  arm.

## 2026-12-08 — what actually ran today

* **The 360 s screen is dead (2026-12-09), and it measured no GO.** The worker
  had already cloned `main` before the anchor `--minutes` fix landed, so the
  anchor arm ran **11.8 h** (2,208,950 steps at 0.0192 s/step) into the 12 h
  session limit and the kernel was cancelled. The two hybrid arms did finish,
  but their summaries are unrecoverable: a finished-session log keeps only its
  last ~3.9 MB (ours begins at `anchor_step` 1.77M), and the output listing
  cannot be paged because `/kaggle/working` held the whole clone (5,500 files;
  page 0 did not return in 260 s). What survives is the anchor:
  **2,040 bytes/step at 0.0192 s/step = 106.8 kB/s**, train loss
  0.7368 nats/byte = **1.063 bits/byte** after ~141 epochs of the 32 MB slice.
  Guardrails now live in `scripts/preflight.py` (assert the fix marker, keep
  the workdir lean, bound each arm in the driver with `run_bounded`).
* **This closes the byte/UBM line.** The hybrid runs end-to-end on CPU at 10k
  steps (degenerate, 2.26 bpc) and its GPU throughput question was never
  answered; no further GPU budget goes to it. The from-scratch
  attention/recurrence core is deliberately **deferred by decision
  (2026-12-09)**, not started.
* **Name-start weighting is now validated end-to-end on CPU**
  (`iecnn-ts-smoke-weights`, torch host): 200-story corpus 81,233 bytes,
  weights **exactly the same length**, 5,386 weighted bytes, 600 names,
  169 openings, 57 drills; `used_names.txt` 600 names; the probe excluded all
  600; one weighted step ran (loss 2.6061, bpc 1.0141 vs base 1.0139 on this
  val slice); `SMOKE_OK`. A real-occurrence alignment check through
  `weight_index` gives **weight 10 at the name's first byte and 1 at the byte
  before it** -- the off-by-one is right on the actual corpus, not just on
  synthetic input.
* **Two bugs would have burned GPU slots and are fixed.** (1) The weighted
  gather indexed a CPU weight table with a `device=dev` index: an illegal
  placement that raises on the first CUDA step and is invisible on CPU. (2) The
  byte anchor ignored `--minutes` and ran to `--steps`, i.e. until the session
  limit, writing no summary. Both now have tests (`name_weight_batch` offset
  test, `--steps 1e8 --minutes 0.05` stops at 44 steps and writes a summary).
* **Torch suite on the CPU host: 20 passed, 1 skipped** (CUDA-only).
  `tests/test_copy_names.py` had never executed anywhere -- it failed at
  *collection* on a torch-free box -- and three of its tests were wrong or
  over-strict. Real data facts they exposed: five of the ten story templates
  never mention `{c}`, so a chosen name can be **unused** in its own story
  (documented; the builder is deliberately unchanged so the earlier arms stay
  comparable), and the fixed G/H probe prompts were not exclusion-aware (now
  filtered).

## UBM hybrid (CPU smoke run; 360 s GPU screen queued)

* **Chosen: token-in / byte-out (Option 2).** UBM base ids via a compositional
  embedding (base row = sum of the shared 256 byte rows, zero new vocab params),
  the unchanged `x5-rr2` backbone per base, a parallel per-base 256-way byte
  decoder, and `suffix_copy` on the **raw byte** stream (3-byte cue / 2-byte
  initiation gap unchanged).
* **Cheap and byte-exact.** Real TinyStories val: v4 **3.589 chars/base**
  (3.353 guarded, -6.6%), so 256 bases cover **919 chars/step**;
  **249k vs 830k MACs/byte (3.3x cheaper)**, params **863k (+3.3%)**.
* **First-byte guardrail is enforced in code.** Every base's first byte is its
  own `is_start` slot, so a novel name's first byte is a free 256-way choice.
  Whole-base designs (Option 3 base-head, Option 4 pure BPE) are disqualified.
* **CPU smoke passed** (`iecnn-ts-bases-smoke` v7, 60 steps, batch 4, 128
  positions): 861,746 params, **1,848.8 bytes/step at 0.0732 s/step** vs the
  matched byte anchor's 512 bytes at 0.0571 s. That is **3.61x text/step,
  1.28x s/step, 2.82x text/s, 0.355x seconds per byte**. The GO is
  **chars/s >=1.5x** (restated 2026-12-08: the old ">=1.5x text/step at
  <=1.15x s/step" pair caps any throughput gain at 1.30x and would have failed
  a 2x-speedup mechanism). The smoke passes at 2.82x chars/s; the literal
  s/step clause would have failed at 1.28x, and both are reported.
* **Packing is mandatory for the byte head.** The first implementation ran the
  head over `T x MB` block slots (MB=32 for v4: 4,064 slots for 443 bytes) and
  cost 0.215 s/step. Compacting to the real bytes cut it 2.95x with the same
  loss.
* **Generation unblocked without a boundary head.** UBM re-encoding is stable
  only at chunk boundaries (300/300 vs 83/300 at arbitrary cuts), so
  `models/stream_tokenizer.py` freezes closed chunks and carries the one open
  chunk as raw byte bases: the id expansion always equals the bytes produced
  and history never rewrites. 0.30 ms/byte, byte-exact including invalid
  UTF-8. `scripts/sample_hybrid.py` samples one byte at a time and scores the
  same k=0/1/2 same/swap recall grid as the copy-name probe.
* **In flight:** 360 s GPU screen, v4 hybrid vs matched byte anchor plus a
  copy-off diagnostic.

Full note: `reports/ubm_hybrid_2026-12-06.md`;
stats `reports/ubm_hybrid_stats_2026-12-06.json`.

## TinyStories: what the copy-name run settled

Base for every number here: the 7 h `sc3ev` checkpoint (835,378 params, 3 dots,
1.0015 bpc on natural TinyStories).

* **The earlier "29.6% -> 44% -> 56% name retention" was list recall.** On
  unseen names those checkpoints score **0.00** and substitute the nearest
  entry of the 80-name training list (`Zephyr -> Zorp`, `Quorra -> Quill`).
* The unique-name fine-tune (`iecnn-ts-copyname`, T4, 150 min, 750,000 names
  each used once, 80 MB TinyStories replay) moves the natural-probe name
  retention **0.077 -> 0.385** and the prompt-name set B **0.00 -> 0.41**
  (0-45 min mean), at **+0.043 bpc** (1.0139 -> 1.0567).
* **It is echo, not binding.** The credit comes from copying the prompt's own
  bytes (53-73-byte contiguous spans); late training invents a consistent new
  name (`Trousttr`, `Yeaststo`) instead of reading the prompt's, so B decays to
  0.18 while the direct "say it again" probe H rises 0.36 -> 0.77. Novel-frame
  prompts C stay **0.00** in all 30 evals, and also 0.00 in every eval of the
  45 min diverse-opening arm (199,991 name-initial starts), so the restart is
  not a data-coverage artifact. Pre-registered verdict: **PARTIAL**.
* **The failure is exactly a two-byte initiation gap, not a copy failure.**
  Free-running recall of a name that is in the prompt and asked for directly:
  **0/20 unprimed, 3/20 with 1 byte, 18-19/20 with 2 bytes, 0/20 swap** (a name
  not in context, so chance is 0). A corpus audit found 4-6 of the original 21
  probe names had been trained on; the filtered rerun reproduces the rates
  (`reports/recall_audit_2026-12-08.json`). `suffix_copy` matches a 3-byte
  suffix, so it needs `k-1 = 2` bytes before it can lock on. At k=0 the model
  also re-asks the question (` your name?" The rabbit...`) instead of entering
  the name slot. Teacher-forced: **0.01-0.02 bits**
  for the first byte when the earlier occurrence is adjacent, **~7 bits** across
  a 45-byte gap, where the name beats an anagram of itself by only **1.8-2.1
  bits**; lowercasing collapses that to 0, so the trace keys on capitalisation.
* **C=0 survived its format test.** The diverse-opening arm (45 min, 199,991
  name-initial story starts) kept C at **0.00 in every eval**, so the EOT
  restart is not the cause: on `Yiedbroa found a tiny penguin...` it restarts
  the story and keeps the content but drops the name; on `Realzru opened the
  rusty gate...` it writes `The rabbit...`. The remaining cause is the missing
  first byte.
* **Next lever:** a supervised pointer loss on the existing `suffix_copy` gate
  at name-start positions (labels are free: every name repeats 3-6x), which
  supplies the cue without reopening `dynamic_query`. Primary metric = the
  recall probe, not val bpc. QA/chat comes after, and needs the same cue.

Full write-up: `reports/copy_name_2026-12-06.md`. The sections below are the
enwik8 campaign and are unchanged.

## The position in one paragraph

**The global suffix index is the headline, confirmed at 900 s on two seeds.**
One session, canonical 90/5 split, common 262.05M tokens: `tf-swa-c` **1.7958**,
`x5-sc3g4` **1.6786 / 1.6781** (seeds 0/1), `x5-sc3ev` **1.7634 / 1.7654**. So
the dot model with unbounded causal exact-match retrieval is **0.1173 ahead of
the transformer** (mean of two seeds, both negative) at equal wall clock, and
**0.0861 ahead of the windowed dot arm** (paired −0.0848 / −0.0873) while
running **2.1–2.5% faster per step** on **2.0–2.2% more tokens**. At matched
tokens the gap is −0.0867 / −0.0947 on the raw live-marker curve (a like-for-
like raw delta, ~0.04 above the SWA level; not the same protocol as the paired
number). It reaches **2.00 bpc in 14.0/14.3T MACs
vs the transformer's 47.4T (3.3x less compute)** and **1.90 bpc in 21.9/22.2T
vs 89.9T (4.1x)**. The gap is largest early (18M tokens: 1.972 vs 2.103) and
decays to 0.085 at the endpoint — the same shape as every lever here.

**This is a capability change, not a same-input efficiency win, and the claim
must say so.** The dot model reads a precomputed suffix index (build ~1–2 min,
2.5–3 GB peak, ~450 MB of per-position tables, outside the timed budget); the
transformer reads 256 bytes. At eval **98% of the pointers land inside val
itself** and only 0.8% in the prepended 4 MB of train, so the measured quantity
is *unbounded causal retrieval from the eval prefix* — legitimate for a
compressor with memory, not a leak (strictly `s < t`; copy accuracy 50.7%, not
~100%). The arm also fits train harder (gap +0.0156/+0.0170 vs ±0.002).

**The dots are not spare, so the planned diversity penalty is cancelled**
(`iecnn-dots-audit`, CPU, the four saved 900 s checkpoints, channel shut). Every
dot is load-bearing: drop-one costs **+0.22…+4.67 bpc**, effective N is
**2.94–2.97 of 3**, and the committee is **0.80–0.95 bpc better than the
per-position best single dot**. The distance-0 dot is the input residual and the
most load-bearing (+3.8…+4.7); the two memory readers sit at different horizons
and their labels swap by seed, and one is worth ~0.22 while the other is worth
~1.3. So "all dots learn and none is spare" is measured, not assumed. The one
weakness is co-adaptation, not a dead unit: a single dot through the trained
pool→head stack decodes at 5.9–6.8 bpc and the per-dot logits are untrained
(`per_dot_logits=False`), so the negative oracle headroom is a statement about
the joint head, not about per-dot quality. A diversity term would push apart a
committee that is already using all three; it is pruned before being built.

**Windowed baseline, still the right arm if the index is disallowed.** At 900 s,
common 274.28M tokens: `tf-swa-c` 1.7917, `x5-sc3ev` **1.7630 / 1.7700**,
`x5-sc3e` 1.7725 / 1.7736 — ahead of the transformer at equal wall clock by
**0.0252** (both seeds negative) on 32% fewer tokens, and ahead at matched MACs
at every budget (25T −0.100, 50T −0.064, 75T −0.038, 100T −0.024, 125T −0.017,
150T −0.013). To 2.00 bpc `sc3ev` needs **25.2/26.5T vs 46.7T** (1.85x) and to
1.90 **57.4/63.3T vs 91.5T**. `x4-sc3e` remains the compute-capped arm below
~100T (24.7/26.3T to 2.00 bpc) but is +0.016 behind at the endpoint.

**What paid for its own compute**, each confirmed on two seeds in-session:
`reread` (−0.033), head capacity `x5` (−0.046), the exact-match copy channel
`suffix_copy` (−0.0506), its match-extension slope `sc3e` (−0.0120),
**extension-based SELECTION `sc3ev` (−0.0095/−0.0036, mean −0.0066 at 900 s;
−0.010 at matched 50–75T)**, and **the GLOBAL suffix index `sc3g4`
(−0.0848/−0.0873, mean −0.0861 at 900 s; −0.0867/−0.0947 at matched tokens,
with a 2.1–2.5% *cheaper* step)** — the largest mechanism since the copy
channel itself. `sc3ev` was the first mechanism here that converted a post-hoc
price (−0.0062…−0.0076) into a trained win instead of shrinking; `sc3g4`
reproduced its 360 s screen (−0.0845) to 0.002, so the frozen-base probe is
calibrated for this family. The copy channel is a **real induction mechanism**,
not a mixture trick: replacing its pointer with a random earlier position costs
−0.1448 and is worse than shutting the gate. **Plain voting over duplicate
matches is closed** (they are the same coincidence, not independent evidence);
extension-based *selection* is the successor and **now confirmed trained, not
just priced** — zero parameters, coverage unchanged, **−0.0066 equal wall clock
/ −0.010 at matched MACs**.

**Depth-down is closed at the endpoint**: `x3-sc3e` trains the most tokens of
any 360 s arm (140.9M) and still lands 1.8506, +0.028 behind `x5-sc3e` and
+0.019 behind `x4-sc3e`. x3/x4 remain the compute-capped arms below ~60T
(x3 is the cheapest to 2.00 bpc, 25.0T) but they are not endpoint candidates.

**Honest framing:** this is a small-scale, ≤2.0 bpc, T4 result. The per-MAC
advantage decays with budget (0.10 at 25T to 0.018 at 150T) and the curves are
not shown to cross beyond the measured range, so the claim is
compute-efficiency at ~2.0 bpc, not eventual superiority.

## What the decoder actually uses: a specialist channel, a 2+spare committee

`iecnn-genablate` (CPU, same weights, one inference change at a time, same
prompt and seed). Faithfulness is exact: recomputed val bpc **1.7740 / 1.7728**
for `x5-sc3e` s0/s1 vs `bpc_final` 1.774/1.7728, and 1.7972 for `tf-swa-c` vs
1.796 — the saved weights are the SWA average, so `bpc_final` is the reference,
not the last raw marker.

| Q1 repeated random pattern, greedy 16B | match | run | tf bpc |
|---|---|---|---|
| `full` | **1.000** | 16.0 | **0.654** |
| `off` (gate shut) | 0.008 | 0.0 | 9.844 |
| `slope0` (b=0, level kept) | 0.078 | 1.2 | 2.701 |
| `scram` (random pointer) | 0.008 | 0.0 | 10.537 |
| `tf-swa-c` control | 0.021 | 0.0 | 8.106 |
| drop dot 0 / 1 / 2 | 1.000 each | 16.0 | 0.655/0.652/0.653 |

- **The channel is worth 9.19 bpc on its niche and 0.006 on ordinary text**
  (Q2: 1.7354 full vs 1.7410 off, 192 positions). The 0.012 aggregate is small
  because the niche is small, not because the mechanism is weak.
- **The slope is 22% of the niche bpc but 92% of its behaviour**: flattening it
  costs 2.05 bpc yet drops exact continuation from 1.000 to 0.06–0.08 — the
  flat 14.6% copy weight leaves the right byte in the mixture but no longer
  winning the argmax. The level term is the other 7.14 bpc.
- **Induction is orthogonal to the dots**: dropping any single dot leaves
  match 1.000 / run 16.0 / bpc 0.652–0.655.
- **PARALLEL channels at different k pay, and not for the reason k selection
  failed** (`iecnn-copy-multik`, held-out weights). k=3 and k=4 fire on the
  same positions but usually disagree about *which occurrence* to copy, so
  running both hedges: **k3+k4 −0.0079/−0.0080**, adding k=2 **−0.0102/−0.0100**
  on s0/s1 (weights fitted on one parity half of the windows, scored on the
  other, both folds). Fitted weights ≈ (w2, w3, w4) = (0.02, 0.10, 0.25).
  Implemented as the flag-gated `suffix_copy_ks` arm family (`sc3e4`,
  `sc3e42`); gates start shut so each arm is its own control.
- **History length, not k, is the binding constraint on the copy channel**
  (`iecnn-hist-probe`, model-free). A global index lifts k=4 to **96.9%
  coverage at 55.4% accuracy — 53.7% of all positions copied right, vs 14.7%
  for the deployed windowed k=3 channel**. k=6: 85.7/60.7; k=8: 67.3/64.7;
  k=12: 32.0/72.0. One global k=4 channel subsumes the k family because its
  extension is the longest-match signal, and it is **cheaper per step** — the
  `[B,T,T]` compare is precomputed, leaving two gathers. Being priced against
  a trained base `p` by `probe_global_copy.py` before any implementation.
- **The single-pointer copy family is exhausted at 256 bytes**
  (`probe_pointer_rules.py`, model-free). At the same 23.3% coverage: `recent`
  63.0%, `maxext` (`sc3ev`) 63.8%, **`fallback` (k=4 pointer else maxext)
  63.6%**, `ext1` alone 70.9% at 15.6%, and a **hedged two-opinion copy
  66.4%**. The hedge's +2.6 points is the ~0.005 bpc per token that the
  additive arms buy — and it needs mass on two opinions, which is the 1.5–2.2%
  step cost. No single-pointer rule captures it. Family headroom is bounded by
  the 0.0138 oracle, of which 0.0100 is already taken.
- **Adding a copy opinion does not pay, in either implementation**
  (`iecnn-ev4-360-gpu`). `sc3ev4` — the k=4 pointer derived from the existing
  scan — costs **+2.2% of step time** (worse than the +1.7% second
  `[B,T,T]` pass it was meant to replace) and ties at equal wall clock
  (1.8115 vs 1.8111) while winning −0.0049 per token. The cost is launch-bound
  ops on small tensors, not arithmetic. **Additive parallel-k is closed**;
  the live form is *replacing* the pointer rule (`ext1 if ext1 exists else
  maxext`), which keeps 23.3% coverage, adds no mixture mass and no parameters,
  and is what the trained mixture actually chose (k=4 primary, k=3 fallback).
- **The coverage/accuracy wall is real, and the copy channel is not broken**
  (`iecnn-pf-frontier`, model-free, 40,960 val positions). The estimator
  is within 1.4 points of its match set's ceiling (k=3: recent 63.0% vs
  majority-follower 64.4%), and the channel is worth **+0.0677 bpc** on a
  trained checkpoint. But **no selector on the k=2 set clears 63.0% above 23.3%
  coverage**: ranked by follower share, 84.4% at 5% coverage, 72.4% at 10%,
  **53.9% at 23.3%**, 43.9% at 44.7%. So "more parallel k / more opinions" from
  the same match set is closed by proof. Two live routes remain: **confidence
  gating** (follower share is a stronger precision signal than match length,
  and is computable from the vote scan's own candidates) and **extending the
  match set** rather than the estimator — coverage is capped by the 256-byte
  window, so a global last-occurrence index is the only way to get both.
- **The k=4 opinion is CONFIRMED at matched compute, but the second pass does
  not pay at equal wall clock** (`iecnn-ch900-gpu`, 900 s, 2 seeds each, common
  247.80M). `sc3e4` **1.7720/1.7724** (spread 0.0004) vs `sc3e`
  **1.7831/1.7714** (spread 0.0117): paired −0.0111/+0.0010, mean −0.0051, and
  `sc3e` seed 0 is a 0.011 outlier, so the wall-clock contrast cannot resolve
  0.003. At matched MACs the same arm is ahead on **both seeds at 7–8 of 8
  checkpoints** (mean −0.006 at 50–100T) and reaches 1.90 bpc in **65.5/59.9T
  vs 72.7/70.4T** (10–15% less compute). The gate diagnostic says why the gain
  is small: with both channels trained, the **k=3 extension ramp collapses**
  (b=+0.0028, gate 0.0276) while **k=4 takes the mass** (b=+0.2558, gate
  0.0407) — the model treats them as **substitutes, not additions**. So the
  value is the *longer-match pointer*, and the correct form is a **one-scan
  `ext≥1` pointer at `sc3ev` cost (+0.4%), not a second `[B,T,T]` pass (+1.7%)**.
- **A second exact channel is priced by STEP TIME, not MACs** (`iecnn-ks360-gpu`).
  At 360 s `sc3e4` (k=3 + k=4) is −0.0041/−0.0059 at matched 50–75T MACs but
  only −0.0025 at equal wall clock, while its `bpc@eqtok` 1.8658 is the best of
  any arm: each extra channel costs ~1.5% of step time (the `[B,T,T]` int64
  temporaries), and that is the price that decides. **The k=2 channel is
  closed** — `sc3e42` is slower *and* worse than `sc3e4`, matching its 0.02
  fitted weight. `sc3e4` goes to a 900 s two-seed pair contrast.
- **The k of the k-gram is settled at 3** (`iecnn-copy-k`, frozen weights,
  s0/s1 agree to 0.0011). Coverage / accuracy / post-hoc ceiling gain:
  k=2 44.7% / 41.7% / +0.0280, **k=3 23.3% / 63.0% / +0.0563**,
  k=4 15.8% / 71.2% / **+0.0581**, k=5 11.9% / 73.8% / +0.0517,
  k=6 9.1% / 77.7% / +0.0471. The ceiling peaks at k=4 but by **+0.0018**, and
  as *deployed* (learned gate, no retraining) every k≠3 loses: k=2 +0.0308,
  k=4 +0.0035, k=6 +0.0179. Longer context is a stricter match, so coverage
  falls faster than precision rises. Compare the levers: slope 0.0120,
  selection 0.0062–0.0076, k **0.0018 at its ceiling** — context *length* is
  not the lever; weighting and choosing among existing matches is.
- **The falsifier holds**: flip one byte of the second copy (no k-gram matches)
  and the behaviour collapses to 0.016 while the teacher-forced gain falls from
  −9.19 to −6.41 bpc. It is exact-match continuation, not pattern completion,
  and `tf` cannot do it at all (8.11 bpc) — a real capability difference.
- **And it transfers to natural text, partially** (`iecnn-longtext` v3). A real
  48-byte val segment repeated twice, decoded **greedily**: the channel
  reproduces **25 B verbatim** (18/48 positions) with the gate open and **8 B**
  with it shut, on **both seeds, with byte-identical output** —
  `now, formed the population, and becanow, formed `. `tf-swa-c` gets 3/48 and
  its 18-byte substring is just `population of the population`. So induction is
  graded on prose (52%) rather than all-or-nothing, which is the same statement
  as 9.19 bpc on the niche vs 0.006 on prose. Sampled position counts are not a
  usable metric here (~40% match by chance).

**The dots are a two-dot committee plus a spare**, and the shape is the same on
the model's own generated text as on real text (drop-one +0.168/+1.265/+3.932
self vs +0.138/+1.300/+3.762 real on s0; +1.059/+0.096/+4.316 vs
+0.962/+0.150/+4.171 on s1; mixture beats the best single dot by 1.44/1.23 bpc).
The distance-0 dot is essential in both seeds (drop +3.9/+4.3) and the best
solo dot (2.66/3.02 vs 5.57–5.69); one long-range dot carries real independent
value; the third is nearly redundant — **but which index is the redundant one
swaps between seeds** (spare = dot 0 at +0.17 on s0, dot 1 at +0.10 on s1). So:
division of labour yes, stable per-index meaning no. **Do not build index-based
routing.**

### And the gate parameters are already at their optimum

`iecnn-slope-ablation` fixes every weight of the trained `sc3e` and changes only
the slope at eval (faithfulness exact: analytic == model to 4 dp, 1.7740 /
1.7728):

| | s0 | s1 |
|---|---|---|
| learned a / b | −1.7684 / +0.2884 | −1.7679 / +0.2864 |
| coverage / copy accuracy | 23.3% / 63.0% | 23.3% / 63.0% |
| whole channel (gate shut) | **+0.0653** | **+0.0623** |
| slope only (b=0, a kept) | **+0.0132** | **+0.0129** |
| sweep optimum | b=0.25 (+0.0005) | b=0.25 (+0.0004) |

The eval-only control reproduces the trained two-seed difference (−0.0120) to
0.001, so the batch result is the mechanism. And **nothing is left in the
parameters**: b is within 0.0005 of its sweep optimum on both seeds, a is
optimal given b (a = −2/−1/0 costs 1.7746/1.7811/1.8184), and no cell of the
2-D grid beats the learned point by more than 0.0005.

Copy accuracy by extension is what the slope exists to exploit: **49.5% at
extension 0 → 87.5% at 8+**, with the gate rising 0.146 → 0.632. The 8+ bucket is
10.8% of all firing positions. The scalar arm is not `sc3e` with b=0 — it runs a
0.241 flat gate (a=−1.1447), which recovers 0.0047 of the difference, and that
is why the trained gap (0.0085/0.0155) is smaller than the b-ablation (0.0132).

Consequence for the next mechanism: gate tuning is **closed**. Raising the
average needs more **coverage** — which positions fire, i.e. selection among
multiple occurrences — which is `sc3ev`.

### Selection pays, and the family is nearly used up

`iecnn-selection-trained` (frozen weights, frozen gate, `p` from the same
checkpoint with the gate shut, faithfulness exact on all four):

| checkpoint | single | extpick | **extvote** | oracle | extvote gain |
|---|---|---|---|---|---|
| `x5-sc3e` s0 | 1.7745 | 1.7686 | **1.7683** | 1.7607 | −0.0062 |
| `x5-sc3e` s1 | 1.7732 | 1.7671 | **1.7668** | 1.7592 | −0.0064 |
| `x4-sc3e` s0 | 1.7910 | 1.7845 | **1.7840** | 1.7761 | −0.0070 |
| `x5-sc3` s0 | 1.7828 | 1.7758 | **1.7752** | 1.7665 | −0.0076 |

- Copying the follower of the **longest-extension** occurrence instead of the
  newest is worth **0.0062–0.0076** for **zero parameters** — about half of what
  the entire slope mechanism delivered, and stable while the checkpoints' levels
  differ by 0.018. It fixes 263 and breaks 134 of 9,470 covered positions.
- Gating on the **selected** occurrence's extension adds **+0.0010** (and
  exactly nothing on the scalar arm, which has no slope).
- **The "0.184 oracle / 2.8x still on the table" claim is withdrawn for this
  arm**: that was a *fitted* gate on the checkpoint that never trained the
  channel. With the trained gate the whole family is worth **0.0138**, so
  extvote already captures **45%** and only 0.0076 is left for a better
  selector.
- Because this is an eval-time substitution it is a **lower bound** — a trained
  arm also adapts `p` and the gate. **The 360 s screen confirmed exactly that**
  (`iecnn-ev360-gpu`): `x5-sc3ev` **1.8124** vs `x5-sc3e` **1.8223**, i.e.
  **−0.0099 at equal wall clock on slightly fewer tokens**, and −0.005 at
  matched 25/50/75T — the frozen price (−0.0062..−0.0076) is the matched-MAC
  truth, and the endpoint gain is larger than predicted. It also reaches
  **1.90 bpc in 60.0T MACs vs 65.9T** for `sc3e` (−9%). One seed, so that was a
  screen. **The 900 s two-seed confirm (`iecnn-ev900-gpu`) then settled it:
  −0.0095 / −0.0036, mean −0.0066, both seeds negative** — the pre-registered
  ≈−0.006, and at matched 50–75T the trained gain (−0.013) is *larger* than the
  frozen price, so the frozen number was a floor rather than a ceiling.

### Long continuations: a diagnostic, and one trap

`iecnn-longtext` decodes 350 bytes per prompt (5 prompts, T 0.7, 256-byte
sliding context) and measures the structure instead of eyeballing it. It is a
diagnostic, not a quality argument — the only powered quality comparison in the
ledger is 11-9, p=0.82.

**Pairwise longest common substring across the 5 samples** (mean / max bytes) is
the one statistic that sees a failure the within-sample ones cannot:

| | full | gate shut |
|---|---|---|
| `x5-sc3e` s0 | 11.4 / 33 | 11.0 / 27 |
| `x5-sc3e` s1 | **33.8 / 262** | 31.7 / 158 |
| `tf-swa-c` | 10.0 / 13 | — |

- On **s1**, two prompts with different prefixes become byte-identical from
  their 100th generated byte on (self-bpc agrees to 3 dp). Within-sample d2 is
  blind to it, and shutting the gate leaves 158 B shared, so **neither the
  channel nor the architecture is the cause** — it is seed-level, n=2, one seed
  each way.
- **Do not read a falling self-bpc as improvement.** Every arm and condition has
  a lower self-bpc on its last 100 bytes than its first 100 — *including tf*
  (2.82→1.32, 2.00→1.57). At T 0.7 the sampler reinforces its own most probable
  continuation, so a low late self-bpc marks drift *into* a groove and would
  flatter whichever arm loops hardest.
- Within-sample d2, rep4 and link balance are comparable across arms (dot
  max rep4 3–10 vs tf 4–9; no systematic `[[` imbalance), so the v1 note about
  nested unclosed links does not replicate.

## 2026-11-21 — capacity in the HEAD pays; the POPULATION is a fusion

| 900 s, common 272.23M tok, one session | params | s/step | bpc | bpc@eqtok |
|---|---|---|---|---|
| tf-swa-c | 408k | 0.0185 | **1.7923** | 1.8666 |
| rr2-c | 571k | 0.0206 | 1.8847 | 1.9451 |
| rr3-c | 571k | 0.0224 | 1.8769 | 1.9369 |
| **x5+rr2-c** | 835k | 0.0271 | **1.8383** | **1.8894** |

- **Head capacity (x5) moves TRAIN fit**, not just val: train 1.8677 → 1.8183,
  and the gap to tf halves on both clocks. `x5` pays for its 31% step cost.
  `rr3` is a null (−0.008).
- **Width, not depth.** At 9.1M tokens, `x5`→`x7` at w512 buys 0.0075 for 131k
  params and +5.6% step; `w512`→`w256` costs **+0.074**. Screening only.
- **The collapsed dot is the INPUT PATH.** With `n_passes=1` the cell sees only
  `[ctx, 0, 0, round]` and `ctx` is a softmax average of window *values*, so
  the distance-0 dot is the only route for the current token.
- **`input_res` moves the collapse rather than fixing it.** Injecting `v(t)`
  zero-param removes the distance-0 dot, and at 9.23M tokens all three dots
  then read the same **distance-1** slot (`distinct_per_pos` 2.97 → **1.0**):
  the freed dot does not re-specialise in that budget.
- **But the population is NOT redundant — that claim is withdrawn.** On the
  3 h checkpoint (base 1.8276 reproduced exactly) drop-one costs **+4.60 /
  +1.62 / +0.34** bpc, any dot alone is 4.0–7.9 bpc, and the per-position best
  single dot is 3.05 — 1.22 bpc *worse* than the mixture. Controls: uniform
  weights cost only +0.26 (the head is smooth, so the ablation is not
  fragility), a soft drop of dot 0 to the training floor still costs +4.29
  (not the exact zero), permuting dot identity costs +1.27 with a fixed
  permutation (the first pass said +0.89 because it re-drew the permutation
  every forward, which partly cancels), and time-shuffling the weights +0.36. So dot 0 is the **input path**, dots 1–2 read ~2 and ~2.7
  back, and the three are complementary. The target is to make the input path
  free and force the freed dots apart — **not** to delete dots.
- **Generation, n=8.** Both models peak at T=0.70 for a 0.875-nat target. At
  matched entropy the dot model is **more** varied, not less (d2 0.5900 vs
  0.5204, ~2.2σ), so "its text only looks different because it is sharper" is
  dead — and the blind judge still splits 11-9 for tf. Variety ≠ quality.
- **Where the gap is: INDUCTION AT DISTANCE 9–64.** Two corpus-only buckets on
  the 3 h checkpoints (no retraining). By **copy distance**: the dot model loses
  0.090 / 0.083 / 0.087 bpc at d = 1 / 2-3 / 4-7, **0.151 / 0.162** at
  d = 8-15 / 16-63, only 0.048 at 64-255, and is **0.039 BETTER** beyond 256 —
  72% of the gap outside its 8-slot window. By **induction support** (is the
  answer the byte that followed the last occurrence of this exact 3-byte
  context?): the decisive bucket is *right, d 9–64* — **10.4% of positions,
  carrying 55% of the whole 0.115 gap**, where the dot model is at **1.118 bpc
  against tf's 0.509**. Beyond 64 the two nearly agree (0.991 vs 0.900) on 40%
  of positions. Meanwhile 46% of positions (wrong guess, d>8) carry 9%.
  So the deficit is not uniform capacity: it is one band, and it is exactly the
  band a 8-slot window cannot address. **Do not re-stage the obvious fix:** the
  longer *contiguous* window was already measured at 180 s (span8 2.0564,
  span12 2.0392, span16 2.0577, seed noise 0.024) and its far dot's read
  entropy saturates at span16 (2.53 of 2.77 nats), i.e. extra slots stop buying
  resolution. That is a real, named weakness we currently have no cheap arm for
  — it needs a materially different read, not a wider one. `tf-w3/w8/w32`
  remain the causal control for whether *exact* access is the whole story.
- **The machine is per-host, not per-hour.** The same T4/torch did 0.0170 s/step
  at 10:38 and 0.3551 s/step at 09:00, both alone. A slow run is a bad host:
  absolute bpc from it is void, and an in-session comparison needs the per-arm
  `s/step` to agree within ~10%. The heartbeat prints `s/step` from the first
  minute with a >0.05 s/step abandon threshold for tf — but on this CLI the log
  stream appears only after the kernel ends, so it is a **post-hoc** check, not
  a live abort. A slow host is recognisable in the first line of output once
  the run is over (or via `kaggle kernels output`), and the run is then void.

**Now:** `tf-swa-w3/w8/w32-c` vs `tf-swa-c` price the exact-access horizon on
the healthy pool. The window is **per layer**, so at 3 layers the horizons are
**7 / 22 / 94** — `w3` is the arm matched to the dot model's 8-slot read, and
the other two map the curve. Pre-registered reading (written before the run
finished, so the result cannot be retro-fitted):

| tf-c → tf-w3 change (horizon 7 vs 256) | reading |
|---|---|
| −0.00 to −0.02 | horizon is NOT the gap; the dot model's deficit is in the interaction rule / state, and read-horizon work is closed |
| −0.02 to −0.10 | the gap is partly horizon; compare its size with the dot gap (0.046 at 900 s) |
| worse than −0.10 | a 7-slot transformer is much worse than the 8-slot dot read, so the dots' read is not the problem either and the deficit is elsewhere |

`w8` (22) and `w32` (94) say how fast the horizon saturates: if w22 ≈ tf-c the
transformer only needs a couple of dozen positions, and the dot model's 8-slot
read is the handicap; if w94 is still behind tf-c, exact access is worth much
more than 8 and no window arm will match.

**Status of that batch: still unmeasured, but the blocker is now known and
fixed.** Two pushes were aborted at the gate (`tf-swa-c` at **0.3562** then
**0.3663** s/step), and the cause was not the host: those kernels were pushed
with `mark_s=0`, which made the arm run a full validation inside every step (see
the withdrawn machine caveat above). With the guard in place the ladder is
re-queued with the `suffix_copy` screen, same batch, same anchor, unchanged.

## CONFIRMED AT 900 s, TWO SEEDS: suffix_copy −0.0506, dot model ahead of tf

`iecnn-sc9-gpu`, one healthy session, 900 s/arm, common 254.20M tokens:

| arm | seed | tokens | s/step | bpc | bpc@eqtok |
|---|---|---|---|---|---|
| `tf-swa-c` | 0 | 378.19M | 0.0195 | **1.7956** | 1.8726 |
| `x5+rr2-c` | 0 | 265.85M | 0.0278 | 1.8419 | 1.8909 |
| `x5+rr2-c-sc3` | 0 | 254.20M | 0.0290 | **1.7868** | 1.8284 |
| `x5+rr2-c` | 1 | 265.53M | 0.0278 | 1.8372 | 1.8897 |
| `x5+rr2-c-sc3` | 1 | 254.29M | 0.0290 | **1.7831** | 1.8295 |

Channel effect per seed **−0.0551 / −0.0461** (mean −0.0506) for **+4.3%**
compute, ~10x the within-pair seed spread; equal-token **−0.0625 / −0.0602**.
Versus the transformer at equal wall clock: **−0.0088 / −0.0125** (mean
−0.0107), both seeds negative, with 33% fewer tokens.

**Read it precisely — and the per-MAC question is now measured, not assumed.**
The earlier line here ("per-MAC the family is still 0.03–0.05 behind") described
the *plain* arm and was wrongly applied to the accepted one. Interpolating the
logged raw eval markers (the SWA endpoint is 0.045–0.061 better than the last
raw marker on *every* arm, so it is excluded from the comparison) gives bpc at
matched **total MACs**:

| total MACs | `tf-swa-c` | `x5` plain | `x5-sc3` s0 | `x5-sc3` s1 |
|---|---|---|---|---|
| 10T | 2.3561 | 2.2980 (−0.058) | **2.2701 (−0.086)** | 2.2868 (−0.069) |
| 25T | 2.1070 | 2.1070 (±0.000) | **2.0319 (−0.075)** | 2.0340 (−0.073) |
| 50T | 1.9840 | 2.0145 (+0.031) | **1.9396 (−0.044)** | 1.9478 (−0.036) |
| 100T | 1.8816 | 1.9394 (+0.058) | **1.8772 (−0.004)** | 1.8798 (−0.002) |
| 160T | 1.8436 | 1.9055 (+0.062) | **1.8424 (−0.001)** | 1.8448 (+0.001) |

MACs needed to reach a raw bpc: **2.10** tf 26.1T vs 18.1T/18.8T (1.4x less);
**2.00** 45.9T vs 31.2T/30.6T (1.47x); **1.95** 63.9T vs 43.5T/49.3T (1.3–1.5x);
**1.90** 87.6T vs 73.1T/81.9T (1.1–1.2x).

So with the channel the dot model is **ahead at matched compute from 10T to
~125T**, by 0.086 down to 0.004, and tied within seed noise by 150–160T. Without
the channel it is tied at 25T and behind 0.03–0.06 above 50T. The mechanism, not
the architecture family, is what buys the per-MAC win — and the win is
compute-limited-regime, closing at the top of the measured range.

All three pre-registered conditions are satisfied: 900 s confirm, scrambled
control (−0.1448), second seed. The mechanism is accepted.

## CONFIRMED AT 900 s, TWO SEEDS: extension slope −0.0120, tf gap −0.0226

`iecnn-c900-gpu`, one session, 900 s/arm, seven arms, common 255.55M tokens:

| arm | seed | tokens | s/step | bpc |
|---|---|---|---|---|
| `tf-swa-c` | 0 | 362.04M | 0.0204 | **1.7960** |
| `x5-sc3` | 0 | 258.66M | 0.0285 | 1.7825 |
| `x5-sc3` | 1 | 259.11M | 0.0285 | 1.7883 |
| `x5-sc3e` | 0 | 256.07M | 0.0288 | **1.7740** |
| `x5-sc3e` | 1 | 255.55M | 0.0289 | **1.7728** |
| `x4-sc3e` | 0 | 287.53M | 0.0257 | 1.7904 |
| `x4-sc3e` | 1 | 287.44M | 0.0257 | 1.7894 |

Slope effect −0.0085 / −0.0155 (mean **−0.0120**) for +1.1% step; seed spread
0.0058 (sc3) vs 0.0012 (sc3e). Versus tf at equal wall clock: **−0.0220 /
−0.0232**, about double the previous margin.

At matched total MACs `x5-sc3e` is ahead of tf at **every** budget (25T −0.094/
−0.100 … 150T −0.018/−0.019). `x4-sc3e` is the best arm at **low compute**
(25T: 1.9987/2.0047 vs 2.0188/2.0126 vs tf 2.1124), crossing sc3e near 100T.
MACs to 2.00 bpc: tf **48.3T**, x5-sc3e **29.1/27.1T**, x4-sc3e **24.7/26.3T**
— **1.8–2.0x less compute**. But at the 900 s endpoint x4 is +0.0164/+0.0166
behind x5-sc3e, so depth is a fixed-budget lever, not the headline.

## Voting is closed; extension-based SELECTION has headroom

`iecnn-copy-vote` on the unadapted checkpoint (40,960 positions, k=3, up to 3
earlier occurrences):

| channel | coverage | accuracy | gate gain (OOF) |
|---|---|---|---|
| single pointer | 23.1% | 62.9% | +0.0661 |
| last two must agree | 5.7% | 87.6% | +0.0325 |
| majority of 3 | 9.0% | 65.5% | +0.0368 |
| pick longest extension | 23.1% | 63.7% | +0.0743 |
| vote among max-extension | 23.1% | 64.3% | **+0.0793** |
| oracle (any occurrence right) | 15.6% | 100% | +0.1841 |

Voting fails for a concrete reason: where >=2 occurrences exist (n=3,689) the
single pointer is *already* 63.6% right, so duplicate 3-grams are the same
coincidence rather than independent evidence — majority voting fixes 2.5% of the
single pointer's errors and halves coverage. Using extension to **choose** the
occurrence fixes 5.6–7.5% at full coverage.

The oracle gap is the strategic number: 12.5% of single-wrong positions have the
right byte among their candidates and extvote finds 7.5%, so pointer selection
has ~1.4x its delivered gain unclaimed and a 2.8x ceiling. Priced post-hoc on an
unadapted model, which has over-predicted 4.5x before, so it is a screen target.

## 360 s screen: the extension gate and depth both pay (one seed, superseded)

`iecnn-ext360-gpu`, 360 s/arm, one seed, `data_fp a23bcd55c7/afc1109404`,
common 104.08M tokens: tf **1.8880**, `x5-sc3` **1.8354**, `x5-sc3e`
**1.8208**, `x4-sc3` **1.8451**, `x4-sc3e` **1.8322**.

- **Extension slope** (`sc3e`): −0.0146 at depth 5, −0.0129 at depth 4, for
  +1.1–1.2% step. Above seed noise, consistent across depths.
- **Depth 5→4** (`x4`): +0.0097 / +0.0114 bpc at each arm's own endpoint for
  −11% step and −16% params, i.e. ~13% more tokens in the same clock. Per MAC
  it is not a loss: at 10T `x4-sc3e` 2.1788 vs `x5-sc3e` 2.2210, at 20T 2.0312
  vs 2.0486, at 40T 1.9432 vs 1.9531, crossing only at ~50T (1.9320 vs 1.9287).
- Per-MAC deltas vs tf at 10/20/30/40/50/60T: `x5-sc3e` −0.116/−0.100/−0.090/
  −0.079/−0.059/−0.048; `x4-sc3e` −0.159/−0.118/−0.099/−0.089/−0.056/−0.043.

Confirm queued: 900 s, two seeds each for `x5-sc3`, `x5-sc3e`, `x4-sc3e`,
against an in-session `tf-swa-c`.

## suffix_copy pays at 360 s, and the dot family now beats the transformer

One healthy session, 360 s/arm, one seed, `data_fp a23bcd55c7/afc1109404`:

| arm | params | tokens | s/step | bpc | bpc@eqtok |
|---|---|---|---|---|---|
| `tf-swa-c` | 408,288 | 154.06M | 0.0192 | **1.8810** | 2.0209 |
| `tf-swa-w3-c` (horizon 7) | 408,288 | 157.89M | 0.0187 | 2.0787 | 2.1554 |
| `tf-swa-w8-c` (horizon 22) | 408,288 | 157.28M | 0.0188 | 2.0041 | 2.0859 |
| `x5+rr2-c` | 835,376 | 107.01M | 0.0276 | 1.8994 | 1.9635 |
| **`x5+rr2-c-sc3`** | 835,377 | 101.90M | 0.0290 | **1.8339** | **1.8907** |

`suffix_copy` buys **−0.0655** at equal wall clock and **−0.0728** at equal
tokens for **+5.1%** per-step compute, and puts the dot family **0.047 ahead of
the transformer** at equal wall clock. The pointer audit of the sc3 arm is
identical to its control (dots still at `dist_back` [4.0, 1.99, 0.0]), so the
gain is a new path, not a rescue of the collapsed dot.

The **scrambled-pointer audit has passed** (`iecnn-scramble-check`): with every
parameter, the mixture and the learned gate (0.2616) held fixed, replacing the
pointer with a random earlier position costs **−0.1448 bpc** (1.8339 → 1.9787)
and is **worse than forcing the gate shut** (1.8930). The gain is in the band:
right d 9-64 goes 1.2011 → 0.6053, while wrong guesses get *worse* (+0.0760 on
wrong d>8) — a scalar gate cannot see correctness and pays for its false
positives. So the margin is the **match**, not a peaked prior.

It also demonstrates the post-hoc caveat: on the model trained with the channel
the best constant gate is **0.00** (mixing now hurts) even though shutting the
gate costs 0.059 — the value is in the weights, so offline ceilings
under-estimate a trained channel (ceiling 0.052, delivered 0.0655).

One pre-registered gate remains: the **900 s confirm with seed-1 twins** in one
session (`iecnn-sc9-gpu`, running).

The horizon ladder also landed: truncating the transformer to a 7- or 22-token
horizon costs **+0.198 / +0.123**, far more than the dot model's whole gap, so
exact long-range access is where the value is — the premise the copy channel
exploits.

**The channel's ceiling, measured before the screen finished** (offline, no
training, `scripts/probe_copy_ceiling.py`): the 3-gram copy is valid at **98.1%**
of positions and correct at **52.1%** of those, and mixing it into the trained
model's own distribution at the best constant gate is worth **+0.0874 bpc** on
x5+rr2-c inside the model's own 256-token window (1.8383 → 1.7499 at g=0.18;
unwindowed it would be +0.0984, and only **36.7%** of positions have their most
recent 3-gram match inside 256), **+0.0949** on rr2-c, and **+0.0424** even on
the transformer. The **implemented** channel (the model's own `_suffix_copy` on
the same windows) is lower: 23.3% valid but 63.0% right where valid, ceiling
**+0.0515** on x5 / **+0.0575** on rr2-c — the corpus row credits matches that
sit before the window's start, which the arm cannot see. With a **random earlier pointer** the best gate is 0.00 and
the gain is **0.0000** on all three, so the margin is induction, not a peaked
prior. A per-position gate would be worth **+0.519** on x5, i.e. a constant gate
leaves most of the channel unused — that is the follow-up, not the first test.
A gate fitted only on **observable** features (match distance × model entropy,
2-fold out-of-fold) is worth **+0.1235**, already above the constant gate's
0.098, so the follow-up has a concrete form — **but only on corpus pointers.** Against
the channel the arm actually runs (in-window matches only), the same 2-fold
feature gate adds **+0.007** over the scalar (+0.0582 vs +0.0515 on x5), which is
inside the screen's noise: the scalar captures the channel, and the feature gate
is **deprioritized by measurement**. The rest of the oracle's 0.52 is only
reachable by knowing "is this guess right", which is the target itself.
Caveat: p does not adapt here, so this is an upper bound for a trained arm.

**Third pre-registration, for the `suffix_copy` screen** (`tf-swa-c`,
`tf-swa-w3-c`, `tf-swa-w8-c`, `x5+rr2-c`, `x5+rr2-c-sc3`, 360 s, one session,
one seed). The mechanism is a single learned gate on an exact 3-gram pointer, so
the screen can only do three things:

| outcome (x5+rr2-c-sc3 vs x5+rr2-c, same s/step) | reading |
|---|---|
| worse or flat (≥ −0.01) | the channel does not pay at this budget: reject it, log it, and do not tune the gate — the tests already rule out a silent no-op, so a flat result is a real verdict |
| better by 0.01–0.04 | a peaked-prior effect is not excluded; run `scripts/probe_suffix_copy.py` on the checkpoint (true vs scrambled pointers) before any further spend |
| better by > 0.04 | candidate, not result: 900 s confirm plus the scrambled-pointer control, and only then a second seed |

The point of the screen is that **`scrambled` must be worse than `true`** for
this to be induction rather than a mixture trick. If true ≈ scrambled on the
trained checkpoint, the mechanism is closed regardless of the bpc margin.

**The pre-registration below was written before the numbers, and the numbers
came back on the first branch -- so the reading is fixed, not chosen: head
capacity does not reach the band.** tf − x5 is 0.0460 total and the 9–64 band
contributes **−0.0531 (115% of the gap)**, while only **18%** of the rr2 → x5
gain lands in the band (44% is "wrong guess d>8", where x5 is now **better than
tf** by 0.0200, and 33% is "right d>64"). So the extra two head layers buy
mostly positions where induction *fails*, and the band still sits at **1.105
bpc against tf's 0.593** on 10.4% of positions. Consequences, both recorded:
**do not buy more width/depth for the band** (that includes the staged
`x5w768l4`/`x5w1024l3`), and the band is now a *read* problem whose defining
property is addressing the previous occurrence of the *context* — which no arm
in the family does directly.

Original pre-registration (`iecnn-gap-s900`, dataset `iecnn-ckpt-s900`): The 3 h result was
measured with a 3-layer head; the 900 s frontier arm has 5, and its gap is four
times smaller (0.046 vs 0.115). So the induction bucket table can separate
"capacity buys induction" from "the band is the read":

| what the pairwise table shows | reading |
|---|---|
| the 9–64 band still carries most of the **tf − x5** gap, and most of the **rr2 → x5** gain is outside it | head capacity does NOT reach the band. Stop buying width/depth for this; the band needs a different read (and that read is the next mechanism to design, not another arm in this family) |
| most of **rr2 → x5**'s gain falls in the 9–64 band | capacity does buy induction; further capacity is justified, and the width-by-depth arms are the right purchase |
| the band's share shrinks with the head for both reasons (band empties AND the rest shrinks) | mixed; report the two shares separately, no single-number claim |

Either way the result is a **causal check on the copy-distance story**, because
x5 and rr2 differ only in head depth, not in what the dots read. That is the
cleanest in-family control available without retraining.

The compute map (`scripts/flops_audit.py`) says why this is the right question and
not another capacity purchase: `x5+rr2-c` is **1.93×** the tf anchor's MACs/token
and **79% of it is the post-MLP head**, while the window read is **0.14%** and the
shared key/value projections 0.7%. So the read is cheap to *extend* and the head
is expensive: doubling the head costs ~50% and +655k params (`w1024` =
**3.45×** the anchor). But cheap is not sufficient — the longer contiguous
window is measured dead (see the induction entry above), so the compute map's
actionable consequence is the opposite direction: **width is the expensive
thing, so if capacity is bought it should be bought by trading depth away**
(`x5w768l4` / `x5w1024l3`, both 2.23× the anchor against x5's 1.93×).

One thing this does **not** measure: the dot model's horizon is not really 8.
Its window read is 8 exact slots, but the global decayed read is a prefix
attention with `g_decay` initialised at sigmoid(4.6) ≈ 0.99 and learned, i.e. a
fuzzy memory of ~100+ positions. So these arms price *exact* access beyond 7
positions; a large tf-w3 penalty would mean exact long-range access matters,
not that the dot model can only see 8 tokens.

The same session runs `x5+rr2-c`, so all three tf points and the dot point share
one machine. The population audit (`scripts/probe_population.py`) then answers
the other half — whether three dots are one dot's worth of function — on the 3 h
checkpoint, with no retraining.

## History — 2026-11-20: the constraint was the HEAD, and the gap halved

Three results landed, all on the canonical 90/5 split with an in-session
transformer anchor. They change what the campaign is doing.

**1. Head capacity pays — the first arm to move TRAIN fit.** 900 s/arm,
compiled, common 272.23M tokens:

| arm | params | s/step | tokens | bpc | bpc@eqtok | train |
|---|---|---|---|---|---|---|
| tf-swa-c | 408k | 0.0185 | 398.41M | **1.7923** | 1.8666 | 1.7920 |
| rr2-c | 571k | 0.0206 | 357.83M | 1.8847 | 1.9451 | 1.8677 |
| rr3-c | 571k | 0.0224 | 329.65M | 1.8769 | 1.9369 | 1.8682 |
| **x5+rr2-c** | 835k | 0.0271 | 272.23M | **1.8383** | **1.8894** | **1.8183** |

x5 adds 264k params, costs 31% more per step and therefore sees 24% fewer
tokens — and still wins by **0.046 wall / 0.056 equal-token**, with train bpc
down 0.049. The in-session gap to tf goes **0.092 → 0.046** (wall) and
**0.079 → 0.023** (tokens). So "the head is not the constraint" is dead: the
dot model was underfitting in its head stack, not only in its dots. rr3 is a
null against rr2 (-0.0078, one seed, inside the dot noise floor).

**2. The channels are asymmetric: value is full, key is 4× too wide.** Exact
subspace truncation at the weights on 3 h rr2-c (base and restored both
1.8276): `v` 32 dims cost +0.633 at 24/32 and +1.78 at 16/32 — every dim is
load-bearing, so there is no slack to reclaim. `k` 16 dims hold **80% of their
variance in ONE dimension** and PCA-4/16 costs +0.008 — it is over-provisioned,
not starved. `s` 96 is distributed (PR 41). Random/prefix bases are always
worse than PCA at equal k, so the channel is organised. Do not read "in use"
as "insufficient": the `d_v=64` arm is the direct test of whether more width
helps, and it is running.

**3. Generation does not support the dot model.** 20 unseen prompts, matched
seeds. rr2's text is more varied (distinct-2 0.583 vs 0.491) and a judge liked
one pair of it — but the cross-scoring kills the claim: tf finds rr2's samples
*less* likely (1.587) than its own (1.188), and prefers its own sample on 19/20
prompts. A blind judge over 20 balanced pairs splits **11-9 for tf (p=0.82)**.
The extra variety is what higher entropy looks like at fixed temperature
(rr2 H 1.243 nats vs tf 1.174, both calibrated at ECE ≈ 0.007). bpc stays the
metric; generation is not an architecture argument.

**Width, not depth.** A 9.1M-token screen separates the two: halving the head
block to w256 costs **+0.074 bpc** (x5 2.2436 → 2.3177), while adding two more
blocks at w512 buys **0.0075** for 131k params and 5.6% step time. `head_post=512`
stays; more depth is not a lane.

**The collapse is an input path, not a dead specialist.** With `n_passes=1` the
cell's input is `[ctx, 0, 0, round]`, and `ctx` is a 32-dim softmax average of
window *values* — so the only route from the current token into the state is a
dot that attends to distance 0. That is exactly the dot every audit finds
collapsed (`frac_end` 0.97–1.00), and it costs 1/3 of the population. `input_res`
adds `v(t)` to every dot's ctx: zero parameters, one add, flag-off
bit-identical. Running at 900 s against the x5 control — the audit on that arm
answers "does the third dot come back?" independently of machine speed.

**Machine caveat — WITHDRAWN, the "throttled hosts" were a marker bug.** The
same `tf-swa-c` arm that does 0.0185 s/step did 0.336 s/step in sessions pushed
with `mark_s=0`, and `MARK_S=0` made `el >= next_mark` true at **every** step:
each session ran a 160-window validation inside every training step. Every slow
log has `len(curve) == steps`; the one healthy log has `len(curve) == 1`, and
the arithmetic matches exactly (tf 0.3363 − 0.0176 = 0.319 s of validation per
step; x5 0.7623 − 0.027 = 0.735, ratio 2.3 ≈ 5 head layers vs 1). No host
throttling is evidenced. Fixed with a `MARK_S > 0` guard; `ARM_SLOW_GATE` is
kept as a **rate** test whose message points at per-step validation first.

## History — 2026-11-19 snapshot (numbers superseded by the table above)

**The dot model is a fast-start model with a ceiling at ~1.93 bpc, and it is a
CEILING IN THE TRAINING FIT, not in the data.** Same protocol, 900 s/arm:

| arm | tokens | **epochs** (of 60 MB) | val bpc | train bpc |
|---|---|---|---|---|
| tf-swa | 290.0M | 4.83 | **1.8406** | 1.8020 |
| x3/w512 | 357.1M | 5.95 | 1.9683 | 1.9026 |
| x5/w512 | 265.7M | 4.43 | 1.9317 | 1.8572 |

The dot model sees **1.2–1.4 more epochs than the transformer and still fits the
training set worse** (1.86–1.90 against 1.80). Val−train gap stays 0.04–0.07 on
both, so nothing is memorising: the model is *underfitting*, and capacity per
step — not tokens per second, not data volume — is what is binding. That is the
single most useful sentence in this file.

The gap is also budget-dependent, monotonically: dot −0.014 at 180 s, +0.043 at
360 s, +0.14 at 900 s. The crossover is ~200–260 s of wall clock, so **every
180 s "beats tf" row in the ledger was measured on the dot model's side of it**.
The 180 s budget is retired for architecture claims; 360 s is the floor (and two
360 s sessions reproduced the frontier to 0.0006 bpc, so the within-session claim
threshold there is ~0.01, not 0.024).

## What lifts the plateau — three routes, in order

1. **Cheaper steps (compile).** Root cause found: `gather_windows` branched on
   tensor data (the plain-window fast path), which is a hard dynamo guard
   failure, so every compiled dot run silently fell back to eager. With the
   decision moved to config time, `torch.compile(fullgraph=True)` now compiles
   the whole region (CPU-verified; GPU A/B running). If the 25% the transformer
   gets is available here too, the step gap becomes the whole story.
2. **Cheap extra mixing (`reread`) — MEASURED, +0.032 bpc.** The head is
   pool→MLP×3: a transformer block with the mixing sublayer deleted.
   `interleave` restored it at full cell price and lost (+0.10 bpc, +68% step);
   `reread` does it with one causal span-8, single-head read of the block's own
   output between blocks — zero-init so step 0 is bit-identical to the frontier
   arm. At 360 s: rr1 1.9904 (+6% step), rr2 1.9735 (+16%), against 2.0051 for
   the matched frontier. **Confirmed at 900 s (long5): rr2 1.9333 vs x3 1.9662,
   and rr2 did it with 19% fewer tokens** — at equal compute the gap is ~0.045,
   so this is the rare mechanism that pays for its own step cost.
3. **Capacity per step at long budgets.** x5/w512 beat x3/w512 by 0.037 at 900 s
   (the opposite of 180 s), so the long-budget shape favours depth; the untested
   version of that is **more dots** (N=4–5), which the ledger only ever rejected
   at 180 s.

## The read cannot bind — and the fix is one shift

A synthetic associative-recall probe (`scripts/binding_probe.py`, chance
5.0 bpc) says the frontier cannot **instance-bind** at all, and that one shift
fixes it. Final binding bpc after 2000 CPU steps, same data/seed/budget:

| arm | binding bpc | what it proves |
|---|---|---|
| **frontier** (static q, 1 pass) | 3.933 | barely above chance 5.000 |
| `qi1` (query = previous row) | 4.045 | the *wrong* shift is worse than nothing |
| `p2` + `dynamic_query` | 4.192 | depth / state-query do not help |
| **`kl1` (key = previous row)** | **0.000** | the right shift solves it exactly |
| `kl1p2` | 0.000 | and depth adds nothing on top |
| tf d96/4h/3l | 3.159 | the transformer does not solve it in this budget |

The circuit that is missing is induction, and the code makes it impossible by
construction: the score is `q_n · k_t` with `q_n` a constant, so the read can
only ask "does the token at this fixed offset match my pattern" — a fixed
horizon (the measured 0/2/5-back dots). Induction needs **key[s] = x[s−1]**
with **value[s] = x[s]**, so that a query built from the current token
retrieves what *followed* an earlier occurrence of it. That is `k_lag=1`: one
shift of the key stream, zero parameters. `kl1` hits 0.011 bpc by step 250 and
0.000 by step 500; the leak check (targets that are random by construction)
stays at 5.01 for every arm, so nothing is contaminated.

Lagging the *query* instead (`q_shift=1`) matches `x[s]` and returns `x[s]`
itself — 4.045 bpc, i.e. the wrong-shift control that turns the probe from a
tuning comparison into a mechanism proof.

The dot population was never the problem: the same three dots with the same
head solve the task the moment the key stream is delayed.

**Resolved at 360 s: the lag is innocent and the content query is the cost.**
Same session (`dis1`, common 104.01M tokens): x3/w512 **2.0050**; the missing
control `qi0` (frontier + `query_from_input`, **no lag**) **2.0429**; `kl1-nx`
(the same query **plus** the lag) **2.0312**. So the shared content query alone
costs **+0.0379** (and +0.0491 at equal tokens), and adding the lag *recovers*
**0.0117** of it (0.0168 at equal tokens). bind2's 0.0196 was the query with
the induction gain only partly offsetting it — not a price paid for the lag.

The audit also kills the "the committee collapsed" explanation: `qi0` keeps
distinct_per_pos 2.72, `kl1-nx` drops it to 2.00 with `all_same` 0.126, yet
`kl1-nx` is the *better* arm. Dot distinctness does not track bpc here, the
same dissociation seen with `query_from_input` (batch 24: redundancy fell while
bpc rose) and N=4.

What remains open is narrow and bounded by measurement: the lag's whole value
here is the **0.0117** it recovers, and the region-wide shape applies the
query to all three dots (the +0.0379 cost). A per-dot version (one content
query + one lag on the far dot only, near dots bit-identical) can at best keep
that 0.0117 while avoiding most of the cost — worth one arm only if its step
overhead is ~1-2%, not a lane.

So the probe's lesson is narrower than it looked: the model **cannot** bind,
but at this scale an induction read is worth ~0.012 bpc, and the only
implementation tried so far pays +0.038 for it by broadcasting one content
query to every dot. Binding is not where the ceiling is.

## What the models actually say (same leg, same prompt)

`sample1` trained tf and the frontier arm on the same 360 s leg (tf 1.9532,
dot 2.0075) and decoded the same unseen 120-byte val prompt. Greedy decoding
collapses for both (a loop is the highest-probability continuation at ~2 bpc),
but sampled decoding shows the difference the bpc gap is made of:

- **tf** produces *document structure*: section headers (`== External links ==`),
  templates (`{{main|...}}`), link markup, dates — i.e. a register and a plan
  that run for hundreds of bytes.
- **the dot model** produces locally fluent wiki-ish phrases with the *surface
  tokens* of that structure (`[[Massachusetts]]`, `[[Charles English|Central
  Society]]`) but no plan: links appear as n-gram furniture, not as sections.

That is the same story the probe tells numerically: the dot model has the
statistics of the text but not the variable binding that lets a plan persist.

## Long-corpus protocol (2026-11-19)

From here on, runs use the **canonical enwik8 split**: train = bytes [0, 90M),
val = bytes [90M, 95M), last 5 MB never touched. That is +50% training data over
the 60/5 MB window the first 173 rows used, and it moves the val slice, so
absolute bpc is **not comparable** with those rows: every session re-runs its
own anchor and claims stay in-session.

At 3 h on this corpus, a 900 s-era step time (0.0207 s) gives ~521k steps and
**4.27B tokens, i.e. ~47 passes** over the 90 MB train split. So "more epochs"
is satisfied by the budget, not by a loop change: the harness streams random
windows and `epochs` was never a knob.

Every long run also reports **generation**: 240 bytes decoded greedily and with
top-k 40 / T 0.7 from the first 120 bytes of the val split (seen by neither
arm), printed beside the true continuation. One decode path
(`models/generate.py`) is shared by the harness and the probes, so a sample
from a run and a sample from a probe cannot diverge.

Failure-proofing: every kernel runs `ARM_DRY=1` first -- build each arm, one
fwd/bwd, one val pass, the pointer audit, a generation -- and refuses to start
the timed run unless all arms pass. The dry pass now places the model on `DEV`
(it used to build a CPU model, feed it a CUDA batch and "fail" on exactly the
machine the check exists for).

## Frontier

At the 360 s screening budget (in-session tf 1.9639–1.9729):

| arm | params | s/step | bpc | bpc@eqtok |
|---|---|---|---|---|
| tf-swa | 408k | 0.0240–0.0265 | 1.9539–1.9729 | 2.021–2.052 |
| **d128 ×3, w512** | 559k | **0.0206–0.0215** | 2.0051–2.0067 | 2.072–2.082 |
| **d128 ×3, rr1** | 571k | 0.0219 | **1.9904** | 2.0528 |
| **d128 ×3, rr2** | 571k | 0.0240 | **1.9735** | 2.0321 |
| d128 ×3, p2 | 559k | 0.0282 | 2.0062 | 2.0609 |

`reread` (a causal span-8, single-head read of the head block's own output
between blocks, zero-init) is the **first mechanism to beat the matched
frontier at 360 s**: rr1 −0.0147 at +6% step, rr2 −0.0316 at +16%. rr2 costs
exactly what tf costs per step and is still 0.020 behind it, so the honest
claim is "0.032 bpc for 16% more step time", not "faster than tf".

At 900 s (long5, same session, common 277.70M tokens): **tf 1.8400 ·
x3 1.9662 · rr1 1.9470 · rr2 1.9333.** rr2 beats x3 by 0.0333 while spending
23% more per step and therefore doing **19% fewer tokens** — at equal compute
the gap is ~0.045. That is the "pay for your compute" test and reread passes
it (most of the ledger does not). It is still 0.093 behind tf, and tf is 19%
faster per step.

At 900 s **compiled** (fr9, seed 0, common 355.75M tokens):

| arm | params | s/step | steps | tokens | bpc | bpc@eqtok | train |
|---|---|---|---|---|---|---|---|
| tf-swa-c | 408k | 0.0202 | 44,569 | 365.11M | **1.8293** | 1.8790 | 1.7885 |
| **d128 ×3, rr2-c** | 571k | 0.0207 | 43,427 | 355.75M | **1.9282** | 1.9764 | 1.8579 |
| d128 ×3, x3-c | 559k | 0.0192 | 46,825 | 383.59M | 1.9688 | 2.0200 | 1.8990 |

**Two seeds at 900 s (s2r9, seed 1, common 285.76M): tf 1.8733 · x3 1.9681 ·
rr2 1.9342.** rr2 − x3 = **+0.0339** here and +0.0329 in long5, with the dot
arms moving only 0.001–0.002 between seeds while tf moves **0.0333**. So reread
is now a two-seed claim (+0.033 ± 0.001), and the uncertainty in "the gap to
tf" (0.061–0.093) lives in the transformer arm, not in the dot arms. The
mechanism is kept.

One structural observation replicates too: in every session exactly one dot
collapses onto the window end (dist_back ~0.0, frac_end ~0.97), but *which*
dot dies is seed-dependent (dot 3 in long5, dot 2 in s2r9, in both the x3 and
rr2 arms). The population therefore runs at **~2 effective specialists out of
3**, which is a symmetry/initialisation fact, not a diversity score.

At 900 s the same two arms are tf 1.8406 vs x3 1.9683, and x5/w512 is 1.9317.
The dot model is **19% faster per step and 23% ahead at 60M tokens**, and behind
by 0.04–0.14 at every budget past ~250 s. Both shapes are still moving.

Structural results that survive every budget check:

- **Wide-and-shallow wins in the fast-start regime** (x3/w512 beats x5/w384 and
  is 14% cheaper per step; hard depth floor at 3), **and inverts at 900 s**,
  where x5/w512 wins. The shape optimum is budget-dependent.
- **The expansion ratio's optimum is above 3**, still monotone at w/d 6.0.
- **p2 is the best model per token in the campaign** (2.0102 vs 2.0265
  bpc@eqtok) and a wash per second — the cleanest evidence that the ceiling is
  *mixing frequency*, not capacity.

## What the dots are (unchanged, and still the novel part)

Measured through the trained path (one-hot pool): the three dots **self-organise
into time horizons** — 0 / ~3 / ~6 tokens back at d192, 0 / 0.8 / 2.8 at d128 —
agreeing on only 6–10% of predictions with ~0.4-nat-separated distributions. The
gate tracks the best dot at d192 (0.385 weight, argmax = best 58.6%) and is
anti-informative at d128; `gate_agree` bought nothing for 12% of the step, so
gate work is closed. Horizons are seed-stable and their labelling permutes, so
per-dot claims must be permutation-invariant.

## Kept

`global_decay`, `read_ln` + `head_ln`, three dots, `global_read`, LUG cell,
B=32, wide blocks (ratio 4.0), depth 3 as the floor, 360 s as the screening
budget.

## Closed (measured, not argued)

`gate_agree`; block sharing; `global_decay_k`; `read_heads=2`; N=2; N=4 on a
contiguous span-8 window; geometric/quad bands; batch size as a throughput lever;
`pool_first`; **span 16 and span 12 (does not replicate at either budget)**;
GRU at both budgets; `share_cell`; untied head; cell LayerNorm; d_s 64;
**N=1** (the cheapest dot is already worth 0.34 bpc on drop, so one dot starts
far behind -- the population is a fusion, see the 2026-11-21 row);
`query_from_input`/`gla`; `ngram_bias`; `head_rank48`; `id_lags`; `head_skip`;
`gate_agree`; **`dist_bias`** (0.0045 < noise); `global_exact` (`gx`);
**`query_from_input` (re-confirmed: `qi0` +0.0379 vs x3)**; the
**content-query + uniform-lag bundle** (`kl1-nx` 2.0312 vs 2.0050; inside it the
lag *recovers* 0.0117 rather than costing).

## Compile — engineering, with a second blocker

Earlier: compile bought tf **25%** and the dot model **0%**, which looked like an
architecture property. It was not the guard. The region died in dynamo at
`models/memory.py:78` on a data-dependent guard (the plain-window fast-path test);
on T4 that surfaced as an `UNPACK_SEQUENCE` size mismatch 60 lines away, which is
why two diagnostics blamed the prefix scan. Fixed by passing the fast-path
decision as a Python bool from the config.

`cmp2` (360 s) then showed the second, independent blocker: **Inductor's CUDA
`SplitScan` lowering dies on the `cumsum` in the global read** (`TypeError: list
indices must be integers or slices, not NoneType`, buffer `[32,256,3]`), so
`x3-c` and `x3-cro` failed at step 0 while `tf-c` ran 29% more steps and gained
0.075 bpc. `gx-c` compiles because the exact read has no scan, but the exact
read itself costs 0.026 bpc, so it is not a substitute. This is a *second*
defect, not the guard: CPU `fullgraph` compiles the scan fine; CUDA does not.

**`scn1` shows the boundary works but keeps only ~40% of the win.** 360 s, same
session: tf 1.9639 -> tf-c 1.8960 (step −22.4%, +29% steps); x3 2.0065 ->
x3-c 2.0003 (step −10.7%, +12% steps). So the dot model now compiles and gains,
but the graph break costs it about half of what compile gives the transformer.

The reframing that matters: **x3-c is now 7.6% faster per step than tf-c and
sees 7% more tokens, yet is 0.104 bpc behind.** The speed claim survives against
a compiled transformer, but only by ~8% — the gap is now entirely quality per
token, not throughput. (And tf-c is 0.028 better at *equal tokens*, replicated
across two sessions, which compile should not do; flagged, unexplained.)

**`hs1` kills that inference.** The Hillis-Steele scan removes the boundary
entirely, and it buys **1.4% of step, 0 bpc**: x3 0.0207 -> x3-c 0.0176
(−15.0%) -> x3-hs-c 0.0173 (−16.4%), against tf's −28.7%. So the graph break was
**never** the missing half; the dot model simply compiles less well (window
gathers and scatter-adds dominate). The lane is closed: keep `cumsum` +
`break_scan` (simpler, and `scan_mode` stays as a tested flag).

**`fr9` (900 s, compiled) sets the real head-to-head.** tf-c 1.8293 vs
rr2-c **1.9282** — a **0.0989** gap, and rr2-c is now **2.5% SLOWER per step**
than tf-c (0.0207 vs 0.0202) because reread's mixing is not free. The 360 s
"dot is faster per step than compiled tf" result was measured on x3 *without*
reread; adding the one mechanism that pays consumes it. Compile still helps
reread (−0.0051 bpc, −22% step), so the frontier is `rr2-c` at 1.9282.

## Running / queued

- `dis1` (done) — tf 1.9833 / x3 2.0050 / **`qi0` 2.0429** / `kl1-nx` 2.0312.
  The shared content query is the cost (+0.0379); the lag recovers 0.0117.
- `fr9` (done, 900 s) — **tf-c 1.8293 / x3-c 1.9688 / rr2-c 1.9282**: the
  compiled frontier. rr2-c is the best dot arm so far; the gap to tf-c is
  0.0989 at 2.5% *slower* steps, so the campaign no longer has a throughput
  claim once reread is in.
- `s2r9` (done, 900 s, seed 1) — tf 1.8733 / x3 1.9681 / rr2 1.9342: reread is
  a two-seed claim (+0.0339 here, +0.0329 in long5).
- `hs1` (done, 360 s) — the Hillis scan is a null: −1.4% step, +0.003 bpc. The
  eager boundary was never the cost; the scan lane is closed.
- `t3h` (done, 10,800 s/arm) — **tf-c 1.7123 vs rr2-c 1.8276**: gap 0.1153 at 4.25B
  tokens (~47 passes). Train bpc tf 1.7119 vs rr2 1.8073 — the dot model is
  behind on FITTING, not on generalising. Generation at 3 h is wiki-shaped for
  both, contentless for both. One dot still collapsed (dot 0 this time).
- `lad2` (done, 360 s, 90/5) — **the `reread_spans` ladder is a NULL**: rr3
  (8/8/8) 1.9345, rr3-lad (2/8/32) 1.9402, rr3-u32 (32/32/32) 1.9543, tf 1.9377.
  A longer horizon buys +0.0038 at equal tokens and costs 0.0057 at equal wall
  clock; uniform 32 costs 0.0198. So reread's gain is another mixing op at the
  same scale, not a missing horizon. Scale hypothesis closed; count (rr2 vs
  rr3 on the same corpus) is the open question.
- **implemented, NOT launched (needs authorization)** — `reread_spans`: one
  exact horizon per reread site. The stack currently reads span 8 at every
  site, which is the dot window's own scale, so the model has window-8 and the
  global decayed bag and nothing exact in between. Arms: `rr3` (8/8/8),
  `rr3-u32` (32/32/32) and `rr3-lad` (2/8/32) — same site count, same
  parameters (rr_* are shared), only the horizons differ, so the session
  separates "more mixing" from "a new scale". Tests pass locally, Kaggle
  suite pending. One 360 s session, 4 arms with the anchor.
- then: the Hillis-Steele scan if the ~10% step is worth chasing, a flavour
  rerun on the saved 900 s weights, and the per-dot lag only if bounded work
  turns up (it is capped at ~0.012).

## The thing to be careful about

Provisional, not settled: **"we beat the transformer"** (true only below ~250 s
of wall clock), the **reread** mechanism (a 360 s *and* 900 s win at one seed;
needs a second seed before it is a claim), and the compile win for the dot
model (compiles with `break_scan`, but keeps only ~40% of tf's win).
Everything else in the ledger has either two seeds or a margin that clears the
within-session noise. The `k_lag` question is settled, in the opposite direction
to the first reading.
