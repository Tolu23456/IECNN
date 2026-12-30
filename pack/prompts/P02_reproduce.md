# P02 Reproduce the two anchors

**Goal:** Trust the starting numbers.

## What to do
1. Make `configs/g4open/ref_iecnn.json` for z_base_prefix_step (e36,H48,focus_dim=0,N=1,m=4,chain_lags=1,chain_recurrent,chain_hidden=48,prefix_recurrent,prefix_scan_hidden=36,chain_prefix_step,claim=0.25).
2. Run it and the baseline (d=38,h=2,L=2,ff=200) for 5,000 steps, batch 32, seed 0, lr 0.003, warmup 100, 256 eval blocks on T4.
3. Save records and environment versions.

## Done when
- [ ] IECNN within 0.03 of 3.2123
- [ ] Baseline within 0.03 of 2.9718
- [ ] Params 62,834 and 64,316

## Report back
Both numbers, params, wall seconds, per-spot bpb.

## STOP if
Either number is off by more than 0.03. Find the cause first.
