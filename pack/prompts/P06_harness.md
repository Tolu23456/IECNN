# P06 One-command comparison

**Goal:** Make honest comparison the easy path.

## What to do
1. Write `scripts/compare.py --candidate cfg --control cfg --steps N --seeds 0 1 2`: runs both, writes records and a markdown table.
2. Records include git commit, config hash, UBM fingerprint, params by part, steps, wall seconds, device, per-spot and per-round bpb.
3. Add `--equal-seconds` mode.
4. Copy `pack/tools/check_gates.py` into scripts and make records match its fields.
5. Add checkpoint resume.

## Done when
- [ ] Smoke run works on CPU
- [ ] Resume test matches uninterrupted run

## Report back
Usage example and sample table.
