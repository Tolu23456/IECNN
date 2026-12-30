# P01 CI on GitHub Actions

**Goal:** Every push to the branch is checked automatically.

## What to do
1. Add a workflow limited to `experiments/**`: install CPU torch, run all tests, smoke reference, 30-step copy gate.
2. Add `tests/test_leakage.py` if not covered: change targets from position s onward and assert every forward output used for positions <= s is identical, for all s, factorized and chain.
3. Upload logs as artifacts.

## Done when
- [ ] Workflow green
- [ ] Leakage test fails when you deliberately inject a leak, then passes when removed

## Report back
Run link, test counts, proof the leak test can fail.
