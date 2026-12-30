# X01 Loss is NaN or stuck

**Goal:** Find the fault.

## What to do
1. Overfit 32 blocks; bpb should fall near zero.
2. Check logs of zero, gradient norms per part, dead tanh units.
3. Bisect by turning flags off.

## Done when
- [ ] Cause identified with a test

## Report back
Cause and fix.
