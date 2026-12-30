# E03 Position-aware prefix reading

**Goal:** Summing tagged tokens blurs order.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Low-rank per-position maps: a = tanh(sum_j P_j E[x_j]), P_j = U diag(v_j) V.
3. Try each dot using a different lag set.
4. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
5. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Gain appears only by breaking the parameter cap.
