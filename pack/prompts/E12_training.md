# E12 Fair training recipe

**Goal:** Part of the gap may be optimisation.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Sweep lr, cosine schedule, weight decay, gradient clipping, batch size.
3. Give the baseline exactly the same number of sweep trials.
4. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
5. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Baseline cannot be given equal trials.
