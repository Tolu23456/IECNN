# G4-open architecture contract

## Must stay
- N >= 4 dots, each with its own cell weights and state.
- A shared workspace that dots write claims into.
- Settlement with support, conflict, inertia and freezing over rounds.
- Target-free prediction: position s uses only tokens before s.

## Free to change (behind flags)
Prefix reading, symbol tables (shared or private), gates, attention-style queries, MLP layers,
merge rule in probability or log space, block size K, readout, losses, optimiser.

## Core equations to start from
W = sum w_i; m = sum w_i q_i / W; conflict k = sum (w_i/W)(1 - overlap(q_i,m))
r = u(1-c); p' = (r p + sum w_i q_i)/(r+W); u' = sat(r+W)(1-k); c' = k; sat(x)=x/(x+1)
Full text: docs/architecture.md sections 2-4.

## Known weakness to test
p' is an arithmetic mixture. Its top probability can never exceed the most confident input,
so several dots agreeing cannot make the answer sharper. See E05.
