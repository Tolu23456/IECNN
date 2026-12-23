# IECNN v0 specification

Read in this order:

1. [ubm.md](ubm.md) — Universal BaseMapping tokenizer: atoms, bases, parsing, learning, artifacts, tests.
2. [architecture.md](architecture.md) — workspace, dots, coverage rule, and the settlement calculus.
3. [learning.md](learning.md) — objectives, credit assignment, gradient rules, and generation.
4. [protocol.md](protocol.md) — data, evaluation, baselines, fairness rules and gates.
5. [milestones.md](milestones.md) — build order, deliverables and acceptance checks.
6. [results.md](results.md) — recorded Kaggle verification, synthetic gate and enwik8 pilot results with limitations.

Status: **v0 specification and pure documented IECNN reference implementation complete; stable G4 is frozen on protected `main` (`AGENTS.md`). PyTorch mechanics tests pass on Kaggle CPU (current cleaned-G4 validation: 61 passed, 3 warnings; see `results/README.md`). Synthetic gates are a partial pass; the enwik8 short pilot, the longer ≤1-hour seed-0 run, and later recorded diagnostics did not beat the matched Transformer on the documented protocol (see results.md, including prompted completion records). G4 remains not passed; unconstrained experiments belong on separate branches cloned from stable G4.**
