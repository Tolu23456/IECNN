# IECNN

**Iterative Emergent Convergent Neural Network** — a byte-level next-token
model built from a small population of shared-parameter learners ("dots") that
read memory, answer, and are pooled into one distribution. The current work is
a single-region, 3-dot, 835k-parameter model trained on enwik8 against matched
transformer anchors.

> **Status (2026-12-10): one mechanism is genuinely ahead, the rest of the
> architecture is behind.** The dot model *plus its suffix index* beats the
> in-session transformer anchor on enwik8 (1.6786 / 1.6781 vs **1.7958**, seeds
> 0/1, 900 s/arm, 262.05M common tokens). But the index is unbounded causal
> exact-match retrieval that the `T=256` anchor does not get, so it is a
> capability change and is always reported as such. **Without** the index the
> dot model is behind (**~1.83** vs 1.7958 at 900 s). The read mechanisms are
> affordable but nearly inert: per-dot content queries and a wider dot cell both
> lost, and the effective population is ~2.93 of 3 dots. The post-pool block
> (the `x5` stack) is the only lever that has repeatedly paid.
>
> Every number, including every negative result, is in [`STATUS.md`](STATUS.md)
> (live map) and [`DECISIONS.md`](DECISIONS.md) (append-only ledger). Do not
> trust a claim in this file that is not backed by a row there.

## Read this first

**→ [`docs/README.md`](docs/README.md)** is the documentation map. In short:

| Doc | What it is |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | The model **as implemented** today |
| [`docs/protocol.md`](docs/protocol.md) | How experiments are run, priced and believed |
| [`STATUS.md`](STATUS.md) | What is running / what just landed (newest first) |
| [`DECISIONS.md`](DECISIONS.md) | Every measured batch + verdict + falsifier |
| [`RUNBOOK.md`](RUNBOOK.md) | Copy-paste commands |
| [`reports/`](reports/) | Long-form campaign reports |
| [`papers/`](papers/) | **Design-era archive** (v0.1 spec; not as-built) |
| [`docs/why_behind.md`](docs/why_behind.md), [`docs/lean_iecnn.md`](docs/lean_iecnn.md) | Why the early lanes were behind; where compute went |

## The idea in one minute

- `N=3` dots share one parameter set. Each has its own query, its own recurrent
  state, and a confidence. They do not own separate attention matrices.
- All dots read the **same** gathered window (`span=8`) and the **same** causal
  global prefix scan; they differ in what they ask and what they already believe.
- After each pass the dots' distributions are pooled with learned weights into a
  single answer. Effective population is ~2.93/3 — the committee is nearly
  redundant, which is the central open question.
- The pooled summary then goes through the **post-pool block** (5 layers at
  width 512, two re-read passes). This block is where most of the parameters and
  most of the measured gains live.
- The **suffix index** offers an exact causal match of the current suffix as a
  copy candidate, gated into the output. It is the headline capability win.

See [`docs/architecture.md`](docs/architecture.md) for the real data path and
file references.

## What has been falsified (do not rebuild)

Measured losses or non-movers, each with a ledger row:

- **Per-dot content query** (`query_per_dot`): worse in 2 seeds at equal wall
  clock *and* equal tokens, and collapses all dots onto ~`t-1`.
- **Per-dot key residual** (`k_residual`): worse at both comparison points, at
  +6% step time; the learned residual does not separate the key spaces
  (PR 1.61 → 1.67 of 16).
- **Wider dot cell** (`ds128`): flat-to-worse — cell capacity is not the
  constraint. **All three read-side axes are now closed.**
- **Heavy cell** (78% of MACs), **regions >1**, **messages**, **UBM at this
  scale**, **uniform `k_lag`**, **extra read heads**, **`gate_agree`**,
  **global-exact attention**, **linear-attention global read**, **spans 12/16**,
  **ngram bias**, **id lags**, **`head_rank48`**, **`head_skip`**, **`q_shift=1`**,
  **`dynamic_query`**, **geometric/quadratic bands**, **seclusion**.

The live do-not-reopen list is in [`DECISIONS.md`](DECISIONS.md); treat it as
the source of truth.

## Quickstart

### Local box (no GPU, may have no torch)

The useful local checks are syntax and the torch-free tests:

```bash
cd /home/t85491005/IECNN
python3 -m py_compile models/*.py scripts/*.py tests/*.py
python3 -m pytest \
  tests/test_preflight.py tests/test_repo_hygiene.py tests/test_base_levels.py \
  tests/test_utils_and_config.py tests/test_ubm.py tests/test_ubm_hybrid.py \
  tests/test_stream_tokenizer.py tests/test_name_weights.py \
  tests/test_data_and_ubm_basics.py tests/test_server.py \
  tests/test_k_residual.py tests/test_query_per_dot.py tests/test_flag_guards.py \
  tests/test_key_geometry.py -q
```

The torch-dependent tests (and `tests/test_chaining.py`, which imports
`train/train.py`) only collect on a host with torch; they are the full suite
(`pytest tests/ -v`) in CI / on the GPU image.

### GPU (Kaggle T4)

Training is emitted, not hand-written. Commit and push first — the kernel
clones `main` at run time.

```bash
python3 scripts/mk_kernel.py <tag> 900 "<arm,arm,...>" 0 90000000 90000000 \
  5000000 450 0 /tmp/<tag>
kaggle kernels push -p /tmp/<tag>
kaggle kernels output voidmaster000/iecnn-<tag>-gpu -p /tmp/<tag>_out
```

Only one kernel at a time. Full protocol: [`docs/protocol.md`](docs/protocol.md).

## Repository layout (current)

```
IECNN/
  models/        dot population, region/block, memory, consensus, baselines
  scripts/       arm registry + training loop (ab_small.py), kernel emitter
                 (mk_kernel.py), probes and audits
  tests/         one file per module; torch-free subset runs anywhere
  docs/          as-built architecture, protocol, why-behind, compute audit
  reports/       one long-form report per campaign
  papers/        design-era v0.1 specification (archive)
  ideas/         working notes (archive)
  configs/       YAML configs for the older train/ lane
  server/        zero-dependency read-only dashboard
  UBM/           byte-level tokenizer (v0 = BPE; not used by the frontier arm)
  train/         the older e11b training lane
  results/       generated CSVs/figures
  checkpoints/   git-ignored training artifacts
```

## Glossary

| Term | Meaning |
|---|---|
| Dot | One small learner with its own query, state, and confidence |
| Pass | One round of rethinking; passes share parameters |
| Region | A group of dots forming one stage (all current arms use one) |
| bpc | Bits per character/byte; lower is better |
| `bpc@eqtok` | bpc interpolated to the token count every arm reached |
| `data_fp` | Fingerprint of the exact train/val byte ranges |
| Effective dots | 1 / Σw² of the consensus weights; ~2.93/3 here |
| Suffix index | Exact causal match retrieval offered as a copy candidate |
| `DRY n/n` | Kernel pre-flight: every arm built, trained one step, evaluated |

## License and citation

License: to be decided. Citation: to be added once there is a paper or release.
