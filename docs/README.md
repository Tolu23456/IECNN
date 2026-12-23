# IECNN v0 specification

Read in this order:

1. [ubm.md](ubm.md) — Universal BaseMapping tokenizer: atoms, bases, parsing, learning, artifacts, tests.
2. [architecture.md](architecture.md) — workspace, dots, coverage rule, and the settlement calculus.
3. [learning.md](learning.md) — objectives, credit assignment, gradient rules, and generation.
4. [protocol.md](protocol.md) — data, evaluation, baselines, fairness rules and gates.
5. [milestones.md](milestones.md) — build order, deliverables and acceptance checks.
6. [results.md](results.md) — recorded Kaggle verification, synthetic gate and enwik8 pilot results with limitations.

Status: **v0 specification and reference implementation complete; PyTorch mechanics tests pass on Kaggle (49 tests). Synthetic gates are a partial pass; the enwik8 short pilot and the longer ≤1-hour seed-0 run did not beat the matched Transformer (see results.md, including prompted completion records).**
