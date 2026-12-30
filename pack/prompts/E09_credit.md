# E09 Credit for contribution

**Goal:** Scoring dots alone rewards copies of each other.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Target bid from leave-one-out value: loss without dot d minus loss with it, detached.
3. Alternative: boosting-style, each dot trained on what the others miss.
4. Compare with current advantage target.
5. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
6. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
A dot collapses to zero claims.
