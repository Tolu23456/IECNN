# E02 Shared symbol table, private cells

**Goal:** Private tables waste the budget and starve each dot.

## What to do
1. Write the hypothesis, predicted bpb change and disproof condition in the report first.
2. One table E shared by all dots and tied to the output. Each dot keeps its own cell, tags and state.
3. Spend the saved parameters on N=4 cells.
4. Add mechanics and leakage tests. Screen at 1,000 steps vs the current best; if it wins beyond noise, run 5,000 steps.
5. Run the flag-off ablation and confirm it equals the previous best.

## Done when
- [ ] Flag added, default off
- [ ] Params <= 64,316
- [ ] Verdict: KEEP, DROP or UNCLEAR with record paths

## Report back
Prediction vs result, per-spot bpb, speed cost, verdict.

## STOP if
N=4 still loses to N=1 after this: report pairwise belief overlap.
