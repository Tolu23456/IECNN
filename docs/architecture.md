# IECNN architecture v0

IECNN is a population of independent tiny networks (**dots**) that jointly fill and refine a block of future token spots in a shared workspace. It is not a stack of layers and does not use attention, softmax token-mixing, GRU/LSTM, MLP blocks or transformer blocks.

## 1. Workspace

- A sequence is a known **prefix** followed by a **block** of `K` blank future spots.
- The model reads only the last `W` tokens of the known prefix; missing positions at the start are masked.
- Each spot `s` holds:
  - belief `p_s` over UBM IDs (valid when filled),
  - support `u_s` in `[0,1]`,
  - conflict `c_s` in `[0,1]`,
  - stability streak and a `settled` flag.
- A blank spot has `u_s = 0` and no usable belief. Filled spots have `u_s > 0`.
- In each round all unresolved spots are refined together. Settled spots freeze for the rest of the block. A block ends when all spots settle or `Rmax` rounds finish.
- Dot focus state resets to zero at the start of each block.

## 2. Dot contract

There are `N` dots, each with its own weights and no shared parameters. Same structure for every dot; independent initialisation. A dot owns:

- private tied symbol table `E_d` of shape `V x e`;
- prefix tags `P_d[1..W]`, block tags `S_d[1..K]`, round tags `T_d[1..Rmax]`, each vector in `R^e`;
- private focus state `h_d in R^H`;
- dot-cell maps (below).

### 2.1 Order-aware prefix summary

For prefix tokens `x_1..x_W` with validity mask `mu_j in {0,1}`, first form
per-position nonlinear tagged features:

    phi_{d,j} = mu_j * tanh(E_d[x_j] + P_d[j])                 in R^e

Let `L = sum_j mu_j`, and let `j_last`, `j_prev` be the indices of the last and
previous valid positions (in increasing position order). The default
`prefix_mode = "tagged"` summary is

    a_d^fold = tanh( (1 / sqrt(max(1, L))) * sum_j phi_{d,j} )
    a_d^last = phi_{d,j_last}
    a_d^prev = phi_{d,j_prev}   (or 0 if fewer than two valid positions)
    a_d      = [ a_d^fold ; a_d^last ; a_d^prev ]              in R^{3e}

If no prefix token is valid, all three blocks are zero. Per-position `tanh`
before pooling plus the last/previous vectors preserve token order, unlike a
single outer sum. The default summary has dimension `3e`. If `prefix_recurrent=True`, a bounded
causal scan over the valid prefix positions adds a running perspective. With
state width `R` (`prefix_scan_hidden > 0`, otherwise `R = e`) and parameters
`A_scan in R^{R x R}`, `B_scan in R^{e x R}`, `b_scan in R^R`:

    s_0 = 0
    s_j = tanh(s_{j-1} A_scan + (E_d[x_j] + P_d[j]) B_scan + b_scan)  for mu_j = 1
    s_j = s_{j-1}                                                    for mu_j = 0
    a_d^scan = s_W O_scan        (O_scan in R^{e x R} when R != e; else s_W)

The scan state `a_d^scan in R^e` is appended to the summary:
`a_d = [ a_d^fold ; a_d^last ; a_d^prev ; a_d^scan ]` in `R^{4e}`
(`prefix_dim = 4e`). `prefix_scan_init_scale` scales the initialization of
`A_scan`.

The legacy order-blind ablation `prefix_mode = "sum"` uses only

    a_d = tanh( (1 / sqrt(max(1, L))) * sum_j mu_j * (E_d[x_j] + P_d[j]) )

which is invariant to permutation of equal-length prefixes and has dimension
`e`. (In that permutation, positional tags only add a per-length bias.)
`share_dot_weights=True` is a diagnostic ablation that broadcasts one dot's
parameter set to all `N` dots.

### 2.2 Spot reading

For a filled spot `k`, its belief is read through dot `d`'s private table:

    r_{d,k} = sum_v p_k(v) * E_d[v]

For a blank spot, `r_{d,k} = 0`. Let `sigma_k = (u_k, c_k, settled_k)` (three scalars). Let `r_{d,s-1}` and `r_{d,s+1}` be zero outside the block.

### 2.3 Per-spot view

For every unresolved spot `s`, dot `d` builds:

    v_{d,s} = [ a_d ;
                r_{d,1}, ..., r_{d,K} ;
                sigma_1, ..., sigma_K ;
                r_{d,s-1}, r_{d,s+1} ;
                S_d[s] ; T_d[r] ; h_d ; sigma_s ]

Let `P = prefix_dim` (`3e` default tagged, `4e` with `prefix_recurrent`, `e`
for the `sum` ablation) and let `F` be the effective focus width (`hidden_dim`
by default, or `focus_dim` when `focus_dim >= 0`; `focus_dim = 0` disables the
focus state and its update maps). The view has dimension

    D = P + (K + 4)e + F + 3K + 3

(the default tagged, focus-on view is `(K + 7)e + H + 3K + 3`). Dot `d` sees
the whole block, its local neighbours, statuses, position/round tags and its
own focus. Spots are processed with the same dot weights in parallel.

### 2.4 Dot cell

With private maps `W_in in R^{H x D}`, `b_in in R^H`, `u_bid, u_conf in R^H`, `b_bid, b_conf in R`, `W_out in R^{e x H}`:

    z_{d,s}      = tanh(W_in_d v_{d,s} + b_in_d)
    bid_{d,s}    = sigmoid(u_bid_d . z_{d,s} + b_bid_d)
    conf_{d,s}   = sigmoid(u_conf_d . z_{d,s} + b_conf_d)
    g_{d,s}      = W_out_d z_{d,s}
    logits_{v}   = E_d[v] . g_{d,s}
    q_{d,s}      = Bel(logits),   Bel(z)_v = exp(z_v) / sum_u exp(z_u)

`Bel` is output probability normalisation only; there is no dot-to-dot or spot-to-spot softmax mixing. Every dot computes `bid`, `q` and `conf` for every unresolved spot, but only selected spots receive writes (see Section 3).

### 2.5 Focus update

Let `C_d^r` be the set of claims dot `d` actually submitted in round `r` (voluntary or coverage-assigned), each `(s, w, q)`. Define:

    claim_summary_d = (1 / max(1, |C_d^r|)) * sum_{(s,w,q) in C_d^r} w * (read_d(q, s) + S_d[s])
    read_d(q, s)    = sum_v q(v) E_d[v]
    draft_change_d  = (1/K) * sum_k (read_d(p'_k) - read_d(p_k))

With effective focus width `F` and private maps `A_d in R^{F x F}`, `B_d, C_d in R^{F x e}`, bias `b_f in R^F`:

    h_d^{r+1} = tanh(A_d h_d^r + B_d claim_summary_d + C_d draft_change_d + b_f)

Initial `h_d^0 = 0`. Focus carries only across rounds of the current block.
`focus_dim = 0` disables the focus state and maps entirely (no `H` term in the
view or focus parameters); `focus_dim = -1` uses `hidden_dim`; a positive
`focus_dim` sets `F`.

## 3. Write selection and coverage rule

`N * m >= K` is required at construction, where `m` is the maximum writes per dot per round.

For each round with unresolved spot set `U`:

1. **Coverage matching (hardest spot first):** every unresolved spot must own at least one required claim. Each dot has `m` slots (indexed by dot then copy). Repeatedly select the unresolved spot with the lowest maximum bid across dots (ties broken by lower spot index) and assign it to the available slot whose dot has the highest bid on that spot (ties broken by lower slot index, i.e. lower dot first). Because every spot can use every slot and `N*m >= K`, the greedy assignment always completes and uses one distinct slot per unresolved spot.
2. **Extra claims (voluntary):** each dot fills remaining slots (up to `m`) with its highest-bid unresolved spots not already assigned to it whose bid is at least `extra_write_threshold` (ties broken by lower spot index). The default threshold is `0`; setting it to `1` disables extras. This makes the write budget selective, e.g. `m = 1` yields exactly one coverage claim per spot/round; with `m > 1` extras are only submitted when their bid clears the threshold.
3. A dot's claim on a spot uses the `q` and `conf` computed for that spot. Bid only controls selection; `w = conf` weights the claim in settlement.

Every dot writes at most `m` spots and every unresolved spot receives at least one claim. Since round 1 has all spots unresolved, no spot can remain blank at commit time. Both the reference (`coverage_assignment`) and the batched PyTorch implementation (`_batched_write_mask`, tensor-only for GPU/TPU) implement this procedure.

## 4. Settlement calculus

Let a spot currently have state `(p, u, c)` and receive claims `(q_i, w_i)`, `w_i in [0,1]`, in one round. Define shared mass:

    O(p, q) = sum_v min(p_v, q_v)            in [0, 1]

`O = 1` for identical beliefs and `0` for disjoint beliefs. Let `W = sum_i w_i`.

### 4.1 If there are claims (`W > 0`)

    m       = (sum_i w_i q_i) / W                       collective claim belief
    k       = sum_i (w_i / W) * (1 - O(q_i, m))         claim conflict
    e       = sat(W) * (1 - k)                          claim support
    sat(x)  = x / (x + 1)
    r       = 0 if blank else u * (1 - c)               draft resistance
    r_own   = 0 if blank else r * p

    p'      = (r_own + sum_i w_i q_i) / (r + W)
    u'      = sat(r + W) * (1 - k)
    c'      = k
    delta   = 1 if blank else 1 - O(p, p')

### 4.2 If there are no claims

- Blank spot: unchanged blank, streak stays 0.
- Filled unresolved spot: `p, u, c` unchanged and `delta = 0`.

### 4.3 Stability and freezing

Let thresholds be `theta_u` (support), `theta_c` (conflict), `theta_delta` (change), and `q_req` consecutive stable rounds.

- A spot's stability streak increases by one when the spot is filled, `u' >= theta_u`, `c' <= theta_c`, and `delta <= theta_delta`; otherwise it resets to zero.
- When the streak reaches `q_req`, the spot becomes `settled` and is frozen for the rest of the block. Settled spots accept no further claims.
- At round start a settled spot is copied unchanged.
- After `Rmax` rounds, an unsettled spot commits from its current belief; it must be filled because round 1 coverage guarantees at least one claim before any spot can settle.

### 4.4 Commit

Deterministic commit chooses `argmax_v p_s(v)` (lowest ID on ties). Sampling may use the same belief with a temperature. The block's output distribution is the product of its final per-spot beliefs.

### 4.5 Ablation merge: plain averaging (not the IECNN law)

For the G4/G3 ablation `plain_average`, claims replace the draft by the confidence-weighted mean and ignore both conflict and inertia:

    p' = m,    u' = sat(W),    c' = 0,    delta = 1 if blank else 1 - O(p, m)

For no-claim spots the previous state and `delta = 0` are preserved. Freezing, stability thresholds and no-claim preservation remain the same, except stability uses `u' >= theta_u` (with `c' = 0`, which satisfies any valid `theta_c >= 0`) and `delta <= theta_delta`. This is implemented by `merge_spot_plain_average` in `settlement.py` and `merge_mode="plain_average"` in the PyTorch model. It exists only as an ablation and is not part of IECNN's settlement law.

## 5. Properties

- **Order-independent merge:** `W`, `m`, `k`, `p'`, `u'`, `c'` depend only on the multiset of claims. Implementations sort claims by dot ID and use accurate summation.
- **Bounded:** beliefs are probability distributions; `u, c, delta in [0,1]`.
- **Agreement reinforcement:** agreeing confident claims give `k = 0`, higher `W`, higher support.
- **Conflict caution:** disagreeing claims raise `k`, lower `u'` and slow settling.
- **Inertia:** a high-support, low-conflict draft has larger `r` and resists change.
- **Freezing:** settled spots are immutable within the block.
- **Completion:** coverage fills every spot in round 1; finite `Rmax` ends the block.

Reference implementation: `src/iecnn/settlement.py`, `src/iecnn/reference_model.py`; PyTorch model: `src/iecnn/torch_model.py`; tests: `tests/test_settlement.py`, `tests/test_model.py`.

## 6. Optional causal chain joint readout

The core equations above define the default factorized law (`joint_mode="factorized"`): the block distribution is the product of the `K` final spot beliefs. The PyTorch model also supports `joint_mode="chain"`, which keeps `forward(prefix, mask)` target-free and changes only how the block law is evaluated from prefix-only factors.

`s` indexes spots `0..K-1` (spot 0 is the immediate next token). Let `U_s = log p_s` be the final unary log-beliefs from the dot workspace, `E = mean_d E_d in R^{V x e}`, and `P_{s-1,l-1} in R^{e x e}` zero-initialized pair maps (`s=1..K-1`, lag `l=1..chain_lags`; `pair_maps` has shape `[K-1, chain_lags, e, e]`, created when `K > 1` and `chain_lags > 0`). Let `y_{s-l}` be an earlier target token, used only in loss/evaluation/decoding, never in `forward`. Then

    logits_0 = U_0                         (+ rec_0 if chain_prefix_step=True)
    logits_s = U_s
               + sum_{l=1..min(chain_lags, s)} E[y_{s-l}] P_{s-1,l-1} E^T
               + rec_s                     (if chain_recurrent=True)

with

    log p(y_s | y_<s, x) = log softmax(logits_s)[y_s]

over the vocabulary `V`. The block log-probability is the sum over `s` and is exactly normalized (`sum_{y_1..y_K} prod_s p(y_s | y_<s, x) = 1`). `block_logprob`, `block_spot_logprob`, `block_argmax`, chain decoding in `generate`, and greedy block decoding evaluate these same conditionals sequentially.

**Bounded chain recurrence.** With `chain_recurrent=True`, prefix context vector `c = prefix_repr in R^{prefix_dim}` per dot, and state width `R` (`chain_hidden > 0`, otherwise `R = e`):

    state_0 = tanh(c Ctx)                         in R^R per dot
    pre_s   = state_{s-1} A + E_d[y_{s-1}] B + b   (s >= 1, per dot)
    state_s = tanh(pre_s)
    rec_s   = mean_d (state_s C_d E_d^T)          in R^V

Parameters `A in R^{R x R}`, `B in R^{e x R}`, `C in R^{R x e}`, `b in R^R`, `Ctx in R^{R x prefix_dim}` per dot, with `chain_rec_init_scale` initialization gain. If `chain_prefix_step=True`, spot 0 first advances the same recurrence with the last valid prefix token `x_W` (a prefix token already visible in `forward`, stored as `joint["chain_last_prefix"]`) before forming `rec_0`; later spots advance from `y_{s-1}` as above. No target token enters `forward`. `chain_lags=0` and `chain_prefix_step=True` both require `chain_recurrent=True`; `chain_prefix_step` adds no parameters.

**Zero-init behavior.** Because `pair_maps` are initialized to zero, the initial chain conditionals equal `softmax(U_s)` at each spot; pair statistics and recurrence residuals are then learned.

**Chain unary ablation (`unary_source`, default `"dots"`).** This diagnostic flag changes only the chain unary term and is allowed only with `joint_mode="chain"`. `"dots"` keeps `U_s = log p_s` from the settled workspace beliefs; `"uniform"` replaces it with the constant `-log V` for every spot and block (readout-only diagnostic); `"unigram"` replaces it with a single frozen vocabulary vector shared by every spot, loaded from train-only token counts (`frozen_unigram_logp` in `src/iecnn/train.py`, add-one smoothing) into a non-trainable `unigram_logp` buffer. The chain recurrence, pair maps, prefix context and token embeddings still train; target tokens still never enter `forward`. Evaluation can optionally record workspace beliefs after each round (`record_round_beliefs=True`) and re-score the block law with those round beliefs (`record_round_bpb=True` in `evaluate`); this is evaluation-only and does not alter training.
