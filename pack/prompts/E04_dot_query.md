# E04 Per-dot query over shared prefix memory

**Goal:** Each dot should choose what to read.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. Shared memory M_j = E[x_j] + position. Dot query q_d = f(last tokens, state). Read = softmax(q_d M^T / sqrt(e)) M.
3. This is attention, allowed on this branch only. Keep one read per dot per round.
4. Report where each dot looks.
5. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
6. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
Replacing the dots with one plain head on the same read does just as well: the dots are decoration.
