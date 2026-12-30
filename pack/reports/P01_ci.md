# Report: P01 CI
**In one sentence:** Added an `experiments/**`-only GitHub Actions workflow with CPU torch, full tests, smoke reference, 30-step copy gate and uploaded logs, plus a leakage test proven to catch an injected future-target leak.
**Status:** DONE
| Run | bpb | params | steps | seeds | wall s | record file |
|---|---|---|---|---|---|---|
| CI green (initial) | n/a | n/a | n/a | n/a | 44 | https://github.com/Tolu23456/IECNN/actions/runs/52740261874 |
| CI leak-injected (red) | n/a | n/a | n/a | n/a | 36 | https://github.com/Tolu23456/IECNN/actions/runs/52740830303 |
| CI leak-removed (green) | n/a | n/a | n/a | n/a | 59 | https://github.com/Tolu23456/IECNN/actions/runs/52741045826 |
**Predicted vs got:** Expected all tests to pass under CI with torch and the new leakage tests to run; got **63 passed, 4 warnings** in 2.77s (61 existing + 2 leakage tests), smoke reference passed, and 30-step copy gate exited 0 with all gate records uploaded as artifact `ci-logs-52741045826` (13,518 bytes). The first leak-injection run was accidentally green because `pytest | tee` masked the nonzero test exit; fixed with `set -o pipefail`, after which the same injected leak produced a red run.
**What surprised me:** The shell pipeline hid pytest failure; after adding pipefail the injected leak failed exactly as intended.
**What I changed (commit):** Added `.github/workflows/ci.yml` (push on `experiments/**`, CPU torch install, pytest, smoke reference, 30-step copy gate, always-upload logs/gate records), added `tests/test_leakage.py` (factorized and chain target-perturbation checks for every split/spot), ignored `ci-logs/`; commit on `experiments/g4-open` (`a263ae4` plus report/docs commit). Temporary proof branch `experiments/g4-open-leak-proof` was used then deleted.
**Leak proof:** Injected `+ 0.01 * tgt.flip(1).float()` into both return paths of `block_spot_logprob` in `src/iecnn/losses.py` (future targets leaked into every spot score). CI run `52740830303` failed both `test_factorized_no_target_leakage` and `test_chain_no_target_leakage` with `leak: distribution at spot 0 depends on future targets changed from spot 0 onward`. Reverting the injection on the same branch produced green run `52741045826` with **63 passed**.
**What I did not check:** Kaggle GPU/TPU runs (no training changes in this prompt); did not run any enwik8 experiment.
**Recommended next step:** Run `P02_reproduce.md` on `experiments/g4-open`.
