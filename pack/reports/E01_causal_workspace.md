# Report: E01 Causal next-token workspace (K=1)

**In one sentence:** Giving every dot-and-settlement pass the baseline's true previous-token context (K=1, W=15, chain readout OFF) lets dots beat uniform no-dots controls by >3.1 bpb and N=4 beat N=1 by 0.0502 bpb at 5,000 steps, but both variants remain far behind the matched baseline (causal_n4 3.2900 vs 2.9807; causal_n1 3.3402) and the flag-off reference (3.2096), so **verdict: DROP** for advancing this mechanism.
**Status:** DONE

| Run | Full-val bpb | Params | Steps | Seed | Wall s | Record file |
|---|---:|---:|---:|---:|---:|---|
| causal_n1 | 3.3402 | 40,610 | 5000 | 0 | 266.3 | `results/e01_full/e01_full_causal_n1.fullval.json` (plus `.metrics.json`, `.config.json`) |
| causal_n4 | 3.2900 | 64,300 | 5000 | 0 | 268.2 | `results/e01_full/e01_full_causal_n4.fullval.json` (plus `.metrics.json`, `.config.json`) |
| nodots_n1 (uniform control) | 6.8621 | 40,610 | 5000 | 0 | 249.8 | `results/e01_full/e01_full_nodots_n1.fullval.json` |
| nodots_n4 (uniform control) | 6.8621 | 64,300 | 5000 | 0 | 256.6 | `results/e01_full/e01_full_nodots_n4.fullval.json` |
| flag-off reference (previous best) | **3.2096** | 62,834 | 5000 | 0 | 330.8 | `results/e01_full/e01_full_flagoff_ref.fullval.json` |
| baseline anchor | **2.9807** | 64,316 | 5000 | 0 | 119.0 | `results/e01_full/e01_full_baseline.fullval.json` |

All full runs used the fixed protocol: Kaggle T4 (`voidmaster000/iecnn-g4open-e01-causal-full`, version 1, Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, total kernel **1675.21 s**), 200 KB train-only UBM (vocab 543, fingerprint `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229`), 10 MB train / 500 KB val slices, test never used, batch 32, seed 0, 5,000 steps. Every run completed 5,000 steps with `stop_reason="steps"`; params <= 64,316. E01 variants scored the exact **377,672** target positions (94,418 K=4 baseline blocks, 499,996 bytes) with `eval_batch_size=256`; baseline scored the same blocks. Summary/manifest/UBM/log: `results/e01_full/e01_full_summary.json`, `e01_full_manifest.json`, `e01_full_ubm.json`, `e01_full_kernel.log`.

## Screen (1,000 steps, seed 0; `results/e01_screen/`)

Kernel `voidmaster000/iecnn-g4open-e01-causal-screen` version 2 completed in **604.64 s** (version 1 aborted on an overly tight `1e-5` aggregate uniform-bpb tolerance; registered deviation `1.38e-4` bpb, tolerance set to `1e-3` in `cd9d339`; control beliefs are constant uniform independent of dot parameters/inputs; no v1 result recorded). Screen full-val bpb: causal_n1 **3.6622**, causal_n4 **3.7235**, uniform controls **6.8621**, baseline **3.6237**. Contrasts: causal_n1−nodots_n1 **−3.1998**, causal_n4−nodots_n4 **−3.1386**, causal_n1−baseline **+0.0385** (worse), causal_n4−baseline **+0.0998** (worse), n4−n1 **+0.0613** (worse). Under the corrected 1-seed rule all three >0.03 differences are outside the UNCLEAR band: the screen did not win vs baseline and N=4 was worse than N=1 at 1,000 steps.

## Full 5,000-step results

Per-round full-val bpb (`e01_full_*.fullval.json`):
- causal_n1: [**3.3687**, **3.3409**, **3.3405**, **3.3402**] (round-4 = final; unary same because factorized product is the reading; settle 0.9993, mean rounds 3.056, accuracy 0.2219).
- causal_n4: [**3.3778**, **3.3170**, **3.2945**, **3.2900**] (settle 0.6347, mean rounds 3.414, accuracy 0.2272; per-dot claim accuracy [0.1543, 0.1777, 0.1545, 0.1620]).
- nodots_n1 / nodots_n4: all four rounds exactly **6.862072** (uniform expected 6.862210, residual `1.38e-4` from float32 accumulation; accuracy 0, settle 0).
- flag-off reference: [**3.2250**, **3.2087**, **3.2095**, **3.2096**], unary [4.2617, 4.2308, 4.2284, 4.2283], settle 0.9956, accuracy 0.1123.
- baseline per-spot bpb: [2.9751, 2.9912, 2.9739, 2.9828], accuracy 0.2871.

E01 K=1 has one spot per target token, so its per-spot bpb equals its overall bpb (3.3402 / 3.2900); the per-round curves above show the settlement gain. N=4 starts worse after round 1 than N=1 (3.3778 vs 3.3687) then gains 0.0878 bpb over four rounds, versus 0.0286 bpb for N=1, and finishes 0.0502 bpb better than N=1.

Contrasts (`e01_full_summary.json`):
- causal_n1 − nodots_n1 = **−3.5219**; causal_n4 − nodots_n4 = **−3.5720** (dots clearly carry usable belief skill under causal context).
- causal_n1 − baseline = **+0.3594** (worse); causal_n4 − baseline = **+0.3093** (worse).
- n4 − n1 = **−0.0502** (N=4 better than N=1 at 5,000 steps; single seed, so not a 3-seed final claim).
- causal_n1 − flag-off best = **+0.1306**; causal_n4 − flag-off best = **+0.0804** (both worse).
- flag-off reference − P04 A = **0.0** exactly (3.2095936623000982 reproduced; round bpb exactly matches P04 A). Baseline anchor reproduces P03 seed-0 2.9807369367731975 exactly. Flag added with `causal_workspace`/`uniform_dots` default off (commit `4ad211d`; import fix `6cf6358`; tolerance `cd9d339`); CI green on `1819399` before the full launch.

**Predicted vs got:** Pre-registered prediction was 5,000-step N=1 ~3.55, N=4 ~3.45 (N=4 0.05–0.15 better), still far worse than current best 3.2096 and baseline 2.9807; 1,000-step screen N=1 ~3.9–4.2, N=4 ~3.8–4.1; uniform controls ~6.86 at every step. Got N=1 **3.3402** (better than predicted by 0.21), N=4 **3.2900** (better by 0.16), N=4 better by **0.0502** (inside predicted direction/magnitude), still worse than current best by 0.1306/0.0804 and baseline by 0.3594/0.3093. Screen got 3.6622/3.7235 — better than predicted but both lost to baseline 3.6237. Disproof conditions: dots beat uniform controls by >0.03 (true by >3.1); N=4 did not fail the `>=0.03` M3 check at 5,000 steps (it beat N=1 by 0.0502), though at 1,000 steps N=4 was worse by 0.0613; both 5,000-step variants are far above the current best and baseline, so causal workspace does not win. No leakage-test failure (CI leakage tests pass).

**Speed cost:** causal_n4 total wall 268.2 s (train 240.8 s, full eval 29.7 s) vs baseline 119.0 s (train 91.6 s, eval 0.8 s) = **2.25× total wall / 2.63× train**; causal_n1 266.3 s = **2.24×**. Compared with the flag-off reference (330.8 s), causal_n4 is 0.81× wall but 0.0804 bpb worse; flag-off eval (94,418 K=4 blocks) is 16.0 s vs E01 K=1 29.7 s.

**Verdict: DROP** for advancing causal next-token workspace: although it proves dot+settlement can use true causal context (huge margin over uniform controls) and N=4 recovers a 0.0502 bpb edge over N=1 at 5,000 steps, both variants lose by 0.0804–0.1306 bpb to the previous best flag-off IECNN and by 0.3093–0.3594 bpb to the matched baseline on the full target positions. The flag-off ablation reproduces the previous best exactly, so the loss is not an implementation regression. Because this is seed-0 only, the N=4 vs N=1 edge is not a final 3-seed claim and no 3-seed follow-up is warranted given the large deficit to baseline; record paths are in `results/e01_screen/` and `results/e01_full/`.

**What I changed (commit):** Added score-0 modified E01 code/configs in previously recorded commits (`4ad211d`, `6cf6358`, `cd9d339`), saved screen and full records under `results/e01_screen/` and `results/e01_full/`, updated `summary.md`, `results/README.md`, `docs/results.md`, `.context/decisions.md`, and wrote this report. No change to baseline/data/UBM/metric; `main` untouched.

**What I did not check:** 3-seed confirmation of E01 or N=4 vs N=1, 20,000-step runs, generation samples, full-corpus runs, or test split; no change to stable G4 (`causal_workspace` remains default off on the experiment branch only).
