# P07 Speed

**Goal:** Close the wall-clock gap before adding features.

## What to do
1. Profile one training step; list the top 5 costs.
2. Vectorize dots as one batched tensor op, remove Python loops and `.item()` syncs; try torch.compile and mixed precision.
3. Prove results match: same seed, loss within 1e-4 for 20 steps before mixed precision, then bpb within noise.
4. Apply equivalent optimisations to the baseline.

## Done when
- [ ] Steps/sec before and after for both models
- [ ] Tests green

## Report back
Profile and speedup.

## STOP if
Results change beyond tolerance.
