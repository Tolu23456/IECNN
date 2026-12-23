# AGENTS.md — stable G4 protection and experiment workflow

This file is the repository's contract for every agent and session. Read it
before editing anything. `main` is the protected, frozen **stable G4** branch
of pure documented IECNN; these rules are mandatory.

## Read first

1. `summary.md` (context map)
2. `docs/architecture.md`, `docs/learning.md`, `docs/protocol.md`, `docs/ubm.md`
   (authoritative specification)
3. `docs/results.md`, `results/README.md` (recorded evidence)
4. `.context/decisions.md` (history and rationale)

## Protected `main` (stable G4)

- **Do not modify `main` without explicit user permission.** This includes
  edits, commits, amends, rebases, resets, merges, cherry-picks, force-pushes,
  deletion and cleanup. Keep the working tree clean.
- No experiments, exploratory code, configs, docs, logs or cleanup may land on
  `main`. Create a separate branch/worktree cloned from the frozen G4 commit
  for all experimental work.
- Only explicitly approved, validated changes may be applied to `main`; record
  the approval and evidence. Never weaken stable G4 to make an experiment fit.
- `experiments/unconstrained-attention` preserves archived attention work.
  Never merge or cherry-pick its attention model/tests/kernels/docs/results
  into `main` without explicit user permission.

## Stable G4 architecture contract

Stable G4 is pure documented IECNN:

- independent dots with private weights, shared workspace, per-dot writes and
  focus, coverage/write selection, settlement calculus and freezing;
- the documented order-aware prefix summary (fold + last + previous, optional
  recurrent prefix scan), settlement/focus equations, and optional documented
  causal chain readout with pair lags, bounded recurrence and prefix step;
- the documented ablations (`prefix_mode="sum"`, `merge_mode="plain_average"`,
  `share_dot_weights`, voluntary-extra write threshold, `writes_per_dot`, etc.).

Stable G4 must not add attention, softmax token-mixing, GRU/LSTM, MLP blocks
or transformer blocks to the IECNN core. Vocabulary belief normalization
`Bel` / softmax over the vocabulary remains allowed. `docs/architecture.md`,
`docs/learning.md`, `docs/protocol.md` and `docs/ubm.md` are authoritative;
code, tests and results must match them.

## Mandatory invariants

- **No target leakage:** `forward(prefix, mask)` receives only the known
  prefix/window and validity mask; targets enter loss/evaluation/decoding only.
  Changing targets must not change any forward output or claim before loss.
- **Fixed protocol:** same enwik8 UBM (trained on training data only), split
  boundaries, fingerprint and slices for comparisons; never read, encode or
  tune on the test split; record manifests and fingerprints with every run.
- **Matched budget:** matched parameters `<= 64,316`, matched training
  tokens/steps/compute, same block protocol for the Transformer anchor.
- **Strict vs unconstrained separation:** unconstrained experimental results
  are never reported as strict-G4 evidence. Keep records separate.
- **"Works" means:** beating the matched baseline at the tested matched budget
  *and* proving documented dots/spots/writes/settlement/blocks/ablations
  genuinely contribute; beating the current G4 best is not sufficient.
- **Hardware split:** the local host has no PyTorch install; keep local checks
  pure Python. Run PyTorch tests/training through Kaggle kernels built with
  `scripts/make_kaggle_kernel.py`.
- After each run, update `summary.md`, `results/README.md`,
  `docs/results.md` (as appropriate) and `.context/decisions.md`; never claim
  a number without its run record. Keep `summary.md` concise and current.

## Unconstrained dot-based experiments

- Experiments use separate branches/worktrees cloned from frozen stable G4.
  Relaxing architecture bans is allowed **only on experiment branches**, but
  the core must stay dot-based and preserve dots, writes, workspace,
  settlement and the chain/prefix-spot equations.
- Pure-attention `AttnLM` work is a ceiling/reference probe only; it is never a
  replacement for G4 or for a dot-based IECNN experiment.
- Compare experimental variants against strict stable G4 and the matched
  Transformer on the documented matched protocol. Document failures and
  negative results honestly.

## Mechanism promotion protocol (fresh-clone confirmation)

If an experiment suggests a mechanism may help, do all of the following before
changing stable G4; no shortcuts:

1. Create a **fresh** clone/worktree from frozen stable G4, apply only that
   mechanism, and test it (mechanics tests plus the matched protocol run).
   Save evidence outside `main`.
2. Delete that fresh clone.
3. Create a **second fresh** clone/worktree from the same stable G4 commit,
   apply the same mechanism and retest it. Save evidence.
4. Document the mechanism, both fresh-clone results and ablation/contribution
   evidence in `.context/decisions.md` (and docs), then obtain **explicit user
   approval** before modifying stable G4.
5. Only after approval, apply the validated mechanism to stable G4 and keep
   docs/tests consistent. Prefer mechanisms that genuinely improve dot-based
   behavior; delete dead or unhelpful optional extensions rather than
   carrying them along.

## Post-G4 cleanup

Once G4 succeeds (under the full criteria above), delete disposable
experimental clones/worktrees; archived branches/records may stay for
reproducibility. Fresh experiments can be recreated later from frozen stable
G4. Final polishing/cleanup follows G4 reaching its best documented state.
