# E06 Dots correct the draft

**Goal:** Later rounds should fix errors instead of repeating guesses.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. After round 1 a claim is a logit correction: q = softmax(log draft + delta_d).
3. Dots receive the draft top-k, support and conflict.
4. Scale the step by (1-u) and report right-to-wrong flips.
5. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
6. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Round 2+ does not lower bpb.
