# Target and scorecard

## Where things stand (from summary.md and docs/results.md, 2026-12-23)
| Run (seed 0) | IECNN | Baseline | Gap |
|---|---:|---:|---:|
| 5,000 steps, best strict | 3.2123 | 2.9718 | 0.24 |
| 20,000 steps | 3.0753 | 2.5935 | 0.48 |
Three-seed baseline means: 2.9878 (5k), 2.6062 (20k). Units: bits per byte, lower is better.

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
