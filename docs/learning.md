# IECNN learning, credit and generation

This document defines the training objective, credit assignment, gradient rules and decoding. Only the target block is ever used as a learning signal; target tokens never enter the forward pass.

## 1. Block example

For a sequence token stream, an example is:

- true prefix: up to `W` tokens immediately before the block (left-padded/masked at sequence start);
- targets: `K` contiguous future tokens `y_1 .. y_K`;
- all `K` spots start blank.

The model runs `Rmax` rounds. Settled spots freeze and receive no further claims. In training, the forward pass always exposes `Rmax` rounds (after a spot settles its write mask is zero); in inference it may stop once all spots settle.

## 2. Quantities collected from the forward pass

For each round `r`, dot `d`, spot `s`:

- claim belief `q_{d,s}^r` and confidence `w_{d,s}^r` for every unresolved spot (computed even if not selected);
- bid `b_{d,s}^r`;
- write mask `z_{d,s}^r = 1` if dot `d` actually claimed spot `s` in round `r` (voluntary or coverage-assigned), else `0`;
- unresolved mask `u_s^r = 1` if spot `s` was unresolved at the start of round `r`.

After the last round, `p_s^*` is the final belief for each spot (frozen belief if settled, current belief otherwise).

Let `CE(q, y) = -log q(y)` in nats.

## 3. Losses

### 3.1 Final block loss

    L_block = (1/K) * sum_s CE(p_s^*, y_s)

The first spot is the immediate next token; all spots are next tokens at their horizons. The product of final per-spot beliefs defines the block distribution, so this loss is the mean negative log-likelihood per spot.

### 3.2 Per-dot claim loss

Every claim a dot actually submits is scored:

    L_claim = (1/N) * sum_d ( sum_{r,s} z_{d,s}^r CE(q_{d,s}^r, y_s)
                                / max(1, sum_{r,s} z_{d,s}^r) )

Dots with no claims in a block contribute zero to this term; their bidding is still trained by `L_bid` and they can earn claims later.

### 3.3 Confidence calibration

Define each claim's quality as normalized skill over the uniform baseline; it lies in `[0, 1]` and does not collapse to `1/V` on large vocabularies:

    Q_{d,s}^r = clamp(1 - CE(q_{d,s}^r, y_s) / log(V), 0, 1)

`Q = 1` when the claim puts full mass on the target (or has zero CE); `Q = 0` when its CE is at least the uniform CE `log(V)`. Train confidence toward `Q` with a squared loss over actually submitted claims:

    L_conf = (sum z * (w - stopgrad(Q))^2) / max(1, sum z)

### 3.4 Comparative-advantage bid learning

A dot should bid where it is relatively better than its peers, not merely where every dot finds the spot easy. For each round and unresolved spot:

    advantage_{d,s}^r = Q_{d,s}^r - (1/(N-1)) * sum_{e != d} Q_{e,s}^r
    target_bid_{d,s}^r = sigmoid(advantage_{d,s}^r / tau)

`tau > 0` is a configurable temperature. Targets are detached:

    L_bid = sum_{r,s} u_s^r * (1 / (N * sum_{r,s} u_s^r))
                         * sum_d (b_{d,s}^r - stopgrad(target_bid_{d,s}^r))^2

For the degenerate single-dot case `N = 1` there are no peers; v0 defines the peer mean as `0.5`, so `advantage = Q - 0.5`.

### 3.5 Write cost

Writing has a cost so dots stay selective and do not claim every spot:

    L_cost = (sum_{b,r,d,s} z_{b,d,s}^r) / (B * N)

i.e. average number of claims submitted per dot per block (across rounds). With the straight-through write mask below its forward value is the exact claim count and its backward pass penalises the bids that opened selected write slots.

### 3.6 Total objective

    L = L_block + lambda_claim * L_claim + lambda_conf * L_conf
               + lambda_bid * L_bid + lambda_cost * L_cost
               + lambda_proposal * L_prop

The optional dense proposal term (`lambda_proposal`, default 0) supervises every unresolved dot/spot/round belief and not only submitted claims:

    L_prop = mean_{r,d,s unresolved} CE(q_{d,s}^r, y_s)

All lambdas are configuration values selected on validation data; no fixed magic values are part of the definition. `tau` is also configurable.

**Batch reduction.** In the PyTorch loss, block loss is averaged over all spots in the batch; claim loss is averaged over blocks and dots of per-dot mean claim CE; confidence loss and bid loss are weighted means over all submitted claims / unresolved `(round, spot)` pairs in the batch; write cost divides total claims by `B * N`. These reduce to the single-block equations above when `B = 1`.

## 4. Gradient and leakage rules

- **No target leakage:** `y` is passed only to the loss. The forward pass receives prefix tokens and masks only; blank spots contain no target information.
- **Top-m/coverage selection with straight-through writes:** the forward pass uses the binary coverage/top-m write mask `z_{d,s}^r`. For backward passes define the straight-through mask

      z~_{d,s}^r = z_{d,s}^r + z_{d,s}^r * (b_{d,s}^r - stopgrad(b_{d,s}^r))

  Its forward value equals `z` exactly; its gradient with respect to a selected bid is 1 (and 0 for unselected entries). Claim/confidence/cost numerators and the claim weights entering settlement use `z~`, while denominators, masks and coverage decisions use the detached hard `z`. All bids also receive the explicit comparative-advantage `L_bid` gradient.
- **Settlement:** do not detach beliefs between rounds. Frozen beliefs keep the graph back to the round in which they settled; final block loss therefore reaches that settlement step.
- **Detached targets:** `Q`, `advantage` and `target_bid` are supervision targets and are detached. Confidence loss also targets detached `Q`.
- **Masks:** padded prefix positions, settled spots and spots outside the block are excluded from bidding, claims and loss. Coverage matching considers only unresolved spots.
- **Dots are independent:** no gradient or parameter sharing between dots (except the explicit `shared_dots` diagnostic ablation). They interact only through the draft.

## 5. Specialisation

Specialisation is not forced with a diversity bonus in v0. It must emerge from:

- comparative-advantage bidding (each dot bids where it beats peers),
- write cost (limited writes),
- coverage matching (someone must cover every spot),
- independent weights and initialisation.

Report per-dot claim accuracy, which dots win which spots, calibration error and concentration of wins across spot/context types. Add load balancing only if measured collapse occurs.

## 6. Inference and generation

### 6.1 Block prediction

1. Start with a blank block of `K` spots and dot focus states zero.
2. Run rounds: dot outputs -> coverage/top-m writes -> settlement -> focus update.
3. Stop early if all spots settle; otherwise stop at `Rmax`.
4. Final block distribution: product over spots of final beliefs `p_s^*`. Deterministic evaluation commits `argmax_v p_s^*(v)` (lowest ID tie-break). Sampling may draw each spot from `p_s^*` with a temperature.
5. Append committed tokens to the prefix, slide the `W`-token prefix window forward, reset focus states, start the next block.

Generation stops at `END`, a requested token/byte limit or a time limit. At the start of a sequence, prefix slots are padded and masked. The pure-Python reference exposes this as `ReferenceIECNN.generate(prefix_ids, max_new_tokens, eos_ids=(END_ID,), temperature=0.0, rng=None)`, with `temperature <= 0` using deterministic argmax. The PyTorch implementation exposes `IECNN.generate(...)` with the same block-by-block factorization (fresh forward per block, focus resets, temperature sampling with a `torch.Generator`) and `BaselineTransformer.generate(...)` as standard causal next-token generation. Both training CLIs accept `--max-seconds` for a hard wall-clock training cap and save post-training prompt completions to `<out>.samples.json` when a `generation` section is present in the config (or `--prompt` is passed).

### 6.2 Readout convention

The default factorised block distribution given the prefix normalises each spot's final belief over the vocabulary and takes the block probability as their product; training uses summed per-spot CE (mean over K spots). Optional joint readouts change only how the block law is formed from prefix-only factors:

- `joint_mode="mrf"`: unary log-beliefs plus undirected rank-e pair potentials define a joint energy with exact partition `log Z(x)` computed from prefix-only factors; `L_block = -(sum_s U_s[y_s] + sum_{s<K-1} Pair_s[y_s,y_{s+1}] - log Z(x))/K`, and targets enter only this evaluation. MAP/conditional decoding uses Viterbi/backward messages.
- `joint_mode="chain"`: causal conditionals `logits_s = s_u*U_s + sum_ell E[y_{s-ell}]P E^T + rec_s + ctx_s (+ prefix_res)` where `rec_s` is the bounded recurrent state over earlier target tokens (`chain_prefix_step=True` prepends the last valid prefix token to that recurrence before spot 0; it is still prefix-only), `ctx_s` is prefix-conditioned low-rank transition modulation, `s_u=chain_unary_scale>0`, and `prefix_res` optionally adds the prefix-initialized recurrent-state residual to every spot including spot 0. Each conditional is softmax-normalized over `V`, so `L_block = -(1/K) sum_s log softmax(logits_s)[y_s]` is exact and per-spot decomposable. Previous target tokens enter only loss/eval/decoding; `forward` produces all joint factors from prefix and masks alone. Greedy block decoding and `block_argmax` evaluate the same conditionals sequentially.

The optional `chain_prefix_residual` and prefix feature knobs (`prefix_lags`, `prefix_conv_layers/kernel/bidir`, `prefix_pair_rank/out`, `prefix_recurrent/scan_hidden`) add no target leakage; see `docs/architecture.md` §6 for equations and `src/iecnn/torch_model.py`/`losses.py` for implementation.
