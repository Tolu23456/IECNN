# E05 Sharpening settlement

**Goal:** Mixtures cannot sharpen when dots agree.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Merge in log space: z = (r log p + sum w_i log q_i)/(r+W); p = softmax((1+g*u_new) z), g >= 0 learned. Clamp logs for stability.
3. Keep the same conflict, support and freeze definitions.
4. Compare: current mixture, log-space g=0, log-space learned g.
5. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
6. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
NaNs persist after clamping, or calibration error doubles without a bpb gain.
