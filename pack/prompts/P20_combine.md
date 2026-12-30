# P20 Combine the winners

**Goal:** Build the strongest candidate without piling up dead parts.

## What to do
1. Start from the current best. Add KEEP mechanisms one at a time, largest gain first.
2. After combining, remove each one in turn; drop any that costs less than noise.
3. Run 3 seeds at 5,000 steps.

## Done when
- [ ] check_gates.py output saved
- [ ] Below baseline or the remaining gap stated

## Report back
Add-one and remove-one table.
