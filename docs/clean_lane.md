# Clean UBM lane

The clean lane is the research model for testing whether IECNN can learn useful
specialists without exact-copy or token-identity shortcuts.

## Guarantees

`clean_mode: true` enforces the following:

- UBM token IDs are the only training representation. The model uses the UBM
  vocabulary configured by `ubm.vocab_file`.
- Every dot has its own key projection and value projection. The dot recurrent
  cell, state, query, confidence, and output projection are also dot-specific.
- Dots do not communicate through the message channel.
- Exact suffix-copy, global-copy, n-gram bias, ID-lag, key-lag, global-exact,
  global-linear, and input/head identity shortcuts are rejected at model
  construction time.
- Dot state can carry across positions with `state_carry: true`, giving every
  dot an actual learned recurrent memory rather than only a per-position cell.
- No dot is assigned a human role. Specialization is encouraged only through
  `training.lambda_s`, a label-free objective that combines state
  orthogonality, balanced average usage, and position-varying routing.

The historical frontier and its shortcut arms remain in the repository for
reproducibility, but they cannot be silently reused as clean results.

## Configurations

- `configs/clean_ubm_single.yaml`: one region.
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
