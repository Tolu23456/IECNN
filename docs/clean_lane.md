# Clean UBM lane

The clean lane is the research model for testing whether IECNN can learn useful
specialists without exact-copy or token-identity shortcuts.

## Guarantees

`clean_mode: true` enforces the following:

- UBM token IDs are the only training representation. The model uses the UBM
  vocabulary configured by `ubm.vocab_file`.
- Every dot has its own key projection and value projection. The dot recurrent
  cell, state, query, confidence, and output projection are also dot-specific.
- Inter-region message passing is not part of the model.
- Exact-copy, global-read, n-gram bias, ID-lag, key-lag, content-query,
  input/head identity and alternate-window shortcuts have been physically
  removed from IECNN; old configs that actively request any of them fail loudly
  at model construction time.
- Dot state can carry across positions with `state_carry: true`, giving every
  dot an actual learned recurrent memory rather than only a per-position cell.
- No dot is assigned a human role. Specialization is encouraged only through
  `training.lambda_s`, a label-free objective that combines state
  orthogonality, balanced average usage, and position-varying routing.
- The committed single-region baseline uses the explicit research-medium
  capacity profile `d=192`, `d_q=48`, `d_v=96`, and `d_s=192`. `d_s` is the
  recurrent memory width, `d_q` is the private address/query width, and `d_v`
  is the private value/read width. Clean mode rejects dimensions below the
  conservative floor `128/32/64/128` (`d/d_q/d_v/d_s`) so a future experiment
  cannot accidentally make the dots too small to model temporal patterns.
- Each dot has its own input-to-state and state-to-state recurrent weights,
  state initialization, key/value projections, output projection, query and
  confidence gate. The tokenizer and UBM vocabulary remain shared, as intended.

## Specialization loss

For dot states `s[b,t,n]` and routing weights `w[b,t,n]`, the clean objective
adds the following term to language-model cross-entropy:

```text
L_spec = L_orth + 0.25 L_balance - 0.25 L_route
```

`L_orth` is the mean squared off-diagonal cosine similarity between normalized
dot states at each position. It discourages the four dots from becoming copies
of the same representation, while leaving their norms unconstrained by this
term. `L_balance` is the squared distance between mean routing usage and a
uniform distribution, preventing the easiest solution from being to silence a
dot. `L_route` is the mean variance of each dot's routing weight over positions
and examples, normalized by the maximum categorical variance; its negative
sign rewards routing that changes with the input rather than assigning a fixed
role to a dot.

The training coefficient is `training.lambda_s` (currently `0.02`). The loss
is label-free: it never sees the next-token target and never says that a dot
must represent grammar, punctuation, syntax, or any other human category.
Cross-entropy remains the usefulness constraint. A dot that is diverse but
does not improve prediction is not considered a successful specialist.

This objective is a pressure for *distributed functional diversity*, not proof
of semantic specialization. It can still produce redundant features, unstable
roles, or diversity that is useful only on the training distribution. That is
why clean experiments must report per-dot BPC, mean and variance of routing,
pairwise state cosine similarity, drop-one and alone-through-pool ablations,
and persistence across random seeds and held-out text.

The training CSV records `L_spec` alongside the main loss. A healthy run should
show finite `L_spec`, nonzero gradients for every dot, decreasing or bounded
state similarity, non-collapsed average usage, and routing variance that does
not come solely from numerical noise.

Historical frontier results and shortcut-arm measurements remain in the
ledgers for reproducibility, but the shortcut implementations are no longer in
the model and cannot be silently reused as clean results.

## Configurations

- `configs/clean_ubm_single.yaml`: one region.
- `configs/clean_ubm_multiscale.yaml`: single-region prototype of the
  multi-timescale recurrent dots (`model.state_banks: 4`); the four dot state
  banks start with distinct fast-to-slow decay priors and a learned per-bank
  decay-logit parameter.
- `configs/clean_ubm_balanced.yaml`: single-region prototype of label-free
  balanced consensus routing (`model.balanced_consensus: true`); a detached
  per-pass/dot logit bias counters routing collapse without hard-coded dot
  roles. A matched full clean A/B (seed 0, 25,000 s) was worse: 1.64629 vs
  1.62361 full-val bpc, with usage collapsing to one dot; keep default-off as
  a negative-result prototype.
- `configs/proto_small.yaml`: small v0-corpus CPU overlay for GitHub Actions
  prototype A/B runs (keeps the clean-mode dimension floors; not a standalone
  clean-lane config because `data.corpus` is v0).
- `configs/clean_ubm_two_region.yaml`: two hierarchical regions.
- `configs/clean_ubm_three_region.yaml`: three hierarchical regions.

The first experiment should train all three with the same corpus, UBM
vocabulary, optimizer, token budget, and parameter/compute accounting. Compare
not only final validation bpc but also:

- per-dot validation bpc;
- average and variance of routing weights;
- pairwise cosine similarity of dot states;
- drop-one and alone-through-pool performance;
- whether specialization persists across seeds and held-out text.

A region is not assumed to be sufficient or necessary. The single-region model
is the baseline; the two- and three-region models test whether hierarchical
memory creates additional useful specialization rather than merely adding
capacity.
