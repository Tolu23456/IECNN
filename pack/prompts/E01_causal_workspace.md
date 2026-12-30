# E01 Causal next-token workspace (K=1)

**Goal:** The baseline sees true earlier tokens while the dots do not. Give each dot-and-settlement pass the same information.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Predict one spot at a time with all true previous tokens in the window (context 15, as baseline). Turn chain readout off so dots and settlement carry the prediction.
3. Score the same target positions as the baseline.
4. Keep generation consistent: feed back generated tokens.
5. Note that this gives up joint blank-block filling; also report the K=4 version so the owner can decide.
6. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
7. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Any leakage test fails.
