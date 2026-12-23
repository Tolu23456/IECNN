# IECNN architecture v0

IECNN is a population of independent tiny networks (**dots**) that jointly fill and refine a block of future token spots in a shared workspace. It is not a stack of layers and does not use attention, softmax token-mixing, GRU/LSTM, MLP blocks or transformer blocks.

> **Constraint-removal phase note:** the strict bans above define the original
> IECNN v0 core and all results through `docs/results.md` §12. After those
> diagnostics plateaued, the bans were lifted; see `docs/attention.md` for the
> unconstrained attention block LM evaluated on the same matched protocol.
> Unconstrained results are reported separately and are not strict-IECNN claims.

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
single outer sum. The legacy order-blind ablation `prefix_mode = "sum"` uses
only

    a_d = tanh( (1 / sqrt(max(1, L))) * sum_j mu_j * (E_d[x_j] + P_d[j]) )

which is invariant to permutation of equal-length prefixes and has dimension
`e`. (In that permutation, positional tags only add a per-length bias.)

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

With the default order-aware prefix, the view has dimension
`D = (K + 7)e + H + 3K + 3` (the legacy `prefix_mode="sum"` uses
`D = (K + 5)e + H + 3K + 3`). Dot `d` sees the whole block, its local
neighbours, statuses, position/round tags and its own focus. Spots are
processed with the same dot weights in parallel.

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

where the old read of a blank spot is zero and `p'_k` is the post-merge belief. With private maps `A_d in R^{H x H}`, `B_d, C_d in R^{H x e}`, bias `b_f in R^H`:

    h_d^{r+1} = tanh(A_d h_d^r + B_d claim_summary_d + C_d draft_change_d + b_f)

Initial `h_d^0 = 0`. Focus carries only across rounds of the current block.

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

## 6. Optional prefix/joint-readout extensions (implemented and ablated)

The core equations above remain the default factorized law. The PyTorch model additionally supports the following bounded extensions, all of which keep `forward(prefix, mask)` independent of targets:

### 6.1 Prefix feature extensions

Starting from per-position `phi_{d,j}` (§2.1):

- `prefix_lags = L`: for each lag `ell = 1..L`, add the causal shifted transform `1[j>ell] * (phi_{d,j-ell} @ V_{d,ell})` (or the corresponding token embedding shifted before the nonlinearity) inside the pre-`tanh` feature. This gives order-sensitive local n-gram detectors without attention or softmax mixing.
- `prefix_conv_layers > 0` with kernel `Kc`: apply `prefix_conv_layers` residual causal convolution layers over `phi`, `acc = sum_{lag=0}^{Kc-1} shift_right(phi, lag) @ W_layer_lag`, update `phi <- mask * (phi + tanh(acc))`. With `prefix_conv_bidir=True`, the same kernel also reads the right-shifted prefix tokens (prefix is fully known), mixing both directions.
- `prefix_pair_rank=q > 0`: project valid `phi` positions to `q` dimensions with `U = (phi @ A_pair) * mask`, pool `s = sum_j U_j`, and form the low-rank pair interaction `C = (s s^T - sum_j U_j U_j^T) / max(1, L^2)`. A bounded map `tanh(vec(C) @ B_pair + b_pair)` appends `prefix_pair_out` features to the prefix summary.
- `prefix_recurrent=True`: run a bounded causal scan `h_j = tanh(h_{j-1} A_scan + (E[x_j] + P[j]) B_scan + b_scan)` over valid prefix positions (padding preserves state). The final state, optionally projected by `prefix_scan_out` when `prefix_scan_hidden != e`, is appended to the summary alongside fold/recent vectors.
- `prefix_recent = r`: include the last `r` valid `phi` vectors individually (`r=2` gives last+previous; default).

### 6.2 Causal chain joint readout

`s` indexes spots `0..K-1` (spot 0 is immediate next token). Let `U_s = log p_s` be the detached-free final unary log-beliefs from the dot workspace, `E` the (mean or per-dot) symbol table, and `y_{s-1}` the earlier target token (used only in loss/evaluation/decoding, never in `forward`). With `joint_mode="chain"`:

    logits_0 = s_u * U_0
    logits_s = s_u * U_s
               + sum_{ell=1..min(L,s)} E[y_{s-ell}] P_{s-1,ell-1} E^T
               + rec_s
               + ctx_s

where `s_u = chain_unary_scale > 0`, `P` are zero-initialized low-rank pair maps (`chain_lags=L`; `pair_per_dot` keeps private maps averaged over dots), `rec_s` is the optional bounded recurrence (below), and `ctx_s` is optional prefix-conditioned interaction. Each spot conditional is normalized with a softmax over `V`:

    log p(y_s | y_<s, x) = log softmax(logits_s)[y_s]

so the block log-probability is the sum over `s` and is exactly normalized (`sum_{y_1..y_K} prod_s p(y_s|y_<s,x) = 1`). Decoding and greedy `block_argmax` evaluate the same conditionals sequentially.

**Bounded chain recurrence.** With prefix context vector `c = chain_prefix`:

    state_0 = tanh(c @ Ctx)
    pre_s  = state_{s-1} A + E[y_{s-1}] B + b       (+ c Ctx if chain_ctx_every_step)
    state_s = tanh(pre_s)
    rec_s   = mean_d (state_s C_d E_d^T)

Parameters `A in R^{R x R}`, `B in R^{e x R}`, `C in R^{R x e}`, `chain_hidden=R` (default `e`), `chain_rec_init_scale` initialization gain. If `chain_prefix_residual=True`, the prefix-only initial residual `mean_d ((state_0 C_d) E_d^T)` is added to **every** spot, including spot 0, before the per-spot softmax; this uses no extra parameters and no target information. If `chain_prefix_step=True`, spot 0 first advances the same recurrence with the last valid prefix token `x_W` (a prefix token already visible in `forward`, stored as `joint["chain_last_prefix"]`) before forming `rec_0`, and later spots advance from `y_{s-1}` as above; this uses no extra parameters and no target information. `chain_unary_scale=s_u>0` scales the unary log-belief term in every conditional.

**Prefix-conditioned pair interaction.** With `chain_context=True` and rank `r=chain_context_rank`:

    f = tanh(c @ A_ctx)                                  [N,B,r]
    ctx_s = mean_d sum_{ell} ((f * (E_d[y_{s-ell}] G_d)) @ C_{s-1,ell-1,d}) E_d^T

where `G_d in R^{r x e}` projects the previous token, `C` is zero-initialized, and `f` depends only on the known prefix. This provides rank-`r` modulation of target transitions by prefix context without token-mixing softmax.

### 6.3 Undirected MRF readout

`joint_mode="mrf"` stores zero-initialized bilinear pair potentials `Pair_s = E P_s E^T` (`s=0..K-2`). The joint block energy is `sum_s U_s[y_s] + sum_s Pair_s[y_s, y_{s+1}]`, with exact partition `log Z(x)` computed by forward messages in `O(K V^2)` (or O(KV) per message using factorized logits). Targets only enter evaluation of the energy and partition; Viterbi/conditional decoding uses the same factors.

### 6.4 Budget knobs

`focus_dim` (`-1`=use H, `0` disables focus state and its `A/B/C` maps, `>0` sets focus width) and `readout_skip` (direct linear skip from prefix+spot tag to claim embedding `g`) allow parameter reallocation across dot/view/recurrence capacity while keeping independent dot ownership.
