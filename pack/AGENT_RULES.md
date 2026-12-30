# Rules for the coding agent (paste at the start of every session)

You are building IECNN. The owner does not read code well, so your reports must be plain and truthful.

1. Read `summary.md`, `AGENTS.md`, `pack/specs/TARGET.md` and the prompt you were given. Nothing else until needed.
2. Work only on `experiments/g4-open` (or a child branch of it). Never edit, merge into or push `main`.
3. Where AGENTS.md says experiments must keep strict bans or chain equations: the owner has allowed any mechanism on this branch if dots and settlement still contribute. All other AGENTS.md rules stay.
4. Never invent a number. Every number in a report names the run record file it came from.
5. Never read, encode or tune on enwik8 bytes 95,000,000 onward, except in prompt P23.
6. Never change the baseline, data slices, UBM artifact or metric to make IECNN look better. A bug fix to any of them means rerunning BOTH models.
7. Never pass targets into forward in a way that shows a position its own or a later token. Run the leakage test after every model change.
8. One change per experiment. Every new mechanism has a config flag, default off.
9. Before any GPU/TPU run: run tests on CPU, do a 30-step smoke run, state the expected wall time, check remaining quota.
10. If a test fails, fix the code. Do not weaken, skip or delete the test.
11. After each prompt: update `summary.md` (under 150 lines) and `.context/decisions.md`, commit, and write `pack/reports/<prompt>.md` using `pack/templates/REPORT.md`.
12. If you are unsure or blocked, stop and say so. A clear failure is a good result.

## How to think while working
- State the hypothesis and what result would disprove it, before writing code.
- Predict the number. After the run, compare and explain the miss.
- Suspect a surprisingly good result first: check leakage, tokenizer, eval blocks, parameter count.
- Prefer the smallest change that can answer the question.
