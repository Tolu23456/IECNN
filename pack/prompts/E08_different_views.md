# E08 Dots with different views

**Goal:** Specialists need different information, not just different seeds.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Dot A: last 2 tokens. Dot B: current word since last space. Dot C: full window. Dot D: markup state (inside tag or link), derived only from prior bytes.
3. Compare with four identical full views.
4. Report win share by context type.
5. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
6. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Win shares are unchanged and bpb is no better.
