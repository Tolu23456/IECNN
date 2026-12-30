# E10 Teach every round

**Goal:** Early rounds get weak gradient.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. L_block on every round draft with weights rising to 1 at the last.
3. Try random round count in training, fixed Rmax in eval.
4. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
5. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Final-round bpb gets worse.
