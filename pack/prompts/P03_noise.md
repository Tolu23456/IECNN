# P03 Measure seed noise

**Goal:** Know how big a real improvement is.

## What to do
1. Run both reference configs with seeds 0,1,2.
2. Also evaluate on all non-overlapping blocks of the 500 KB val slice and compare with the 256-block estimate.
3. Fix the evaluation block count for all later work.

## Done when
- [ ] Mean and stdev for both
- [ ] Noise threshold written into specs/TARGET.md

## Report back
Table and chosen threshold.
