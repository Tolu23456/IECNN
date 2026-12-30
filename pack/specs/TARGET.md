# Target and scorecard

## Where things stand (from summary.md and docs/results.md, 2026-12-23)
| Run (seed 0) | IECNN | Baseline | Gap |
|---|---:|---:|---:|
| 5,000 steps, best strict | 3.2123 | 2.9718 | 0.24 |
| 20,000 steps | 3.0753 | 2.5935 | 0.48 |
Three-seed baseline means: 2.9878 (5k, 256-block historical), 2.6062 (20k). Fixed full-val 5k baseline mean is 3.0137 (P03). Units: bits per byte, lower is better.

## Four warnings
1. Best configs use N=1. One dot cannot compete, specialise or disagree.
2. Unary (dots only) bpb was 4.23 while full chain bpb was 3.21 in the arch6 best. About 1 bpb comes from the chain readout, which runs after settlement.
3. At 20k the first spot alone was 3.08 vs 2.54. Prefix understanding is weak.
4. In the 20k run IECNN took 1,253 s of wall time, the baseline 172 s. Equal compute is far from met.

## G4-open passes only if ALL are true
- [ ] Mean validation bpb over seeds 0,1,2 is below the baseline mean, and every seed pair is below.
- [ ] Parameters <= 64,316. Same UBM fingerprint, slices, training tokens and steps.
- [ ] Also passes at equal wall-clock on the same device (baseline gets the same seconds).
- [ ] Holds at 5,000 AND 20,000 steps.
- [ ] N >= 4 dots.
- [ ] Each ablation below is worse by >= 0.03 bpb, on every seed:
      one dot; one round (Rmax=1); plain averaging instead of settlement; identical dot views/shared cells.
- [ ] The full model beats "readout only" (dot beliefs replaced by uniform) by >= 0.30 bpb.
- [ ] Leakage test passes.

The 0.03 and 0.30 margins were chosen for this pack. Change them only BEFORE seeing results.

## P03 fixed evaluation and noise threshold (2026-12-30)
- **Fixed evaluation for all later work:** score **all non-overlapping blocks of the 500 KB val slice = 94,418 blocks** (tokenized val 377,675 tokens, K=4; `eval_blocks=94418`). `configs/g4open/ref_iecnn.json` and `ref_baseline.json` now set `eval_blocks=94418`; do not use the 256-block subset for later comparisons (P02 historical records used the pre-P03 256-block configs at commit `d146bcf`).
- P03 5,000-step full-val anchors (seeds 0,1,2; `results/p03_noise/`): IECNN **3.2385 ± 0.0417** bpb (seeds [3.2096, 3.2197, 3.2863]); matched baseline **3.0137 ± 0.0374** bpb (seeds [2.9807, 3.0060, 3.0544]). Seed 0 full-val: IECNN 3.2096 vs baseline 2.9807.
- Why fixed: the 256-block estimate differed from full-val by up to 0.0749 bpb per run and understated baseline seed spread (256-block sd 0.0661 vs full-val sd 0.0374). Original P02 256-block anchors (3.2123 / 2.9718) remain historical records.
- **Noise rule (corrected 2026-12-30; supersedes the earlier 0.08 bpb rule):** comparisons are paired by seed, so use the sample sd of the per-seed paired differences, not the pooled per-model sd. The earlier 0.08 bpb rule (`2 × pooled full-val model sd 0.0396`) ignored the pairing and folded between-model/between-seed spread into the comparison noise; it is withdrawn.
  - P03 full-val paired differences (baseline − IECNN; seeds 0,1,2): `[-0.228857, -0.213645, -0.231898]`; mean `-0.224800` bpb; paired difference sd `0.009779` (~0.010). This is the P03 IECNN-vs-baseline paired sd, not an E01 control sd.
  - **1-seed screen:** a difference under `0.03` bpb is **UNCLEAR**, not KEEP or DROP.
  - **Final claims:** use 3 paired seeds; report the mean difference, all three paired differences, and a 95% t-interval (df=2, t=4.303). The interval must exclude zero.
  - **Ablation gates:** remain `>= 0.03` bpb on every seed. The `0.30` bpb readout-only gate is unchanged.
  - P03 pairs were IECNN vs baseline. When 3-seed E01 pairs exist, recompute the paired sd for IECNN vs its own control; do not reuse the P03 paired sd.
