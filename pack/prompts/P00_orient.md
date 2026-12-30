# P00 Orient

**Goal:** Know the real state of the repo before touching it.

## What to do
1. List the tree and confirm `src/iecnn/`, `tests/`, `scripts/` exist. Note any mismatch with summary.md.
2. Confirm tag `g4-stable`. Create `experiments/g4-open` from it.
3. Run `python3 -m pytest -q` and `scripts/smoke_reference.py`. Expected locally: 40 passed, 21 skipped.
4. Explain the current model to the owner in under 300 plain words.

## Done when
- [ ] Branch exists
- [ ] Test output pasted

## Report back
Mismatches, test counts, explanation.

## STOP if
Source files or the tag are missing. Ask the owner; do not rebuild from guesses.
