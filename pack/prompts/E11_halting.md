# E11 Adaptive rounds

**Goal:** Easy tokens should settle early and save time.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Sweep theta_u, theta_c, theta_delta, q_req on validation only.
3. Plot bpb against average rounds. Skip computation for frozen spots.
4. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
5. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Settle rate is 0 or 100% at every setting: thresholds are not measuring anything.
