# E07 Gated dot memory

**Goal:** A plain tanh recurrence forgets too fast.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Per-dot state scanned over the prefix with a single update gate, or a leaky state with learned per-unit decay. Try both.
3. Count the added parameters.
4. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
5. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
No gain at 5,000 and 20,000 steps.
