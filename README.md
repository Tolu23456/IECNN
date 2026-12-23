# IECNN — Iterative Emergent Convergent Neural Network

IECNN v0 is a ground-up research architecture in which a population of independent tiny networks (**dots**) jointly fills and refines a block of future token spots. It is not a stack of layers and deliberately uses no attention, softmax token-mixing, GRU/LSTM, MLP blocks or transformer blocks in its core.

**Status:** v0 specification, pure-Python reference implementation (UBM, settlement, dots/workspace, losses, metrics, generation) and tests are in place. The PyTorch model, losses, training/eval CLIs (with `--max-seconds` wall-clock caps and prompted completion output), matched Transformer baseline, synthetic gates and enwik8 scripts are implemented and exercised on Kaggle (torch preinstalled; no local PyTorch install). Stable G4 is frozen as pure documented IECNN on protected `main`; see [AGENTS.md](AGENTS.md) for the protection/experiment contract and [results/README.md](results/README.md) for current validation. On Kaggle: synthetic G3 is a partial pass (full learns, multi-round helps pattern/repair, settling and dot specialization observed, full beats the tiny baseline on repair); the short enwik8 G4 pilot did **not** beat the matched Transformer (4.480 vs 4.364 bpb, 3 seeds), and a longer seed-0 run (40,000 equal steps, 10 MB train slice, total wall clock 43.9 min < 1 h) also did **not** pass G4 (4.263 vs 2.708 bpb) while producing prompted completions. Strict-IECNN GPU diagnostics later reached 3.2123 bpb at 5k (62,834 params) vs matched baseline 2.9718, and 3.0753 at 20k vs 2.5935; **G4 remains not passed**. Unconstrained experiments run on separate branches cloned from stable G4 and are never mixed with strict-G4 evidence. See [docs/results.md](docs/results.md) for records, prompt outputs and limitations, [docs/milestones.md](docs/milestones.md) for gates M0–M6, and [AGENTS.md](AGENTS.md) before changing anything.

## The idea in one minute

- A sequence is split into a known **prefix** and a **block of `K` blank future spots**.
- Each **dot** is an independent tiny network with private weights and a private focus state. Dots all share the same structure/contract but never share weights.
- In each **round**, every dot reads the prefix window, the whole block draft and local neighbours, then computes a **bid**, a **token belief** and a **confidence** for every unresolved spot.
- Each dot writes to at most `m` spots (its strongest bids). A coverage rule guarantees every unresolved spot receives at least one claim.
- Claims merge through the **settlement calculus**: agreeing claims build support; conflicting claims raise conflict and caution; an existing draft has inertia; a spot freezes once it is stable for enough consecutive rounds.
- After the block settles (or after `Rmax` rounds), tokens are committed and the block becomes part of the prefix for the next block. The block is predicted jointly; the first spot is the immediate next token, so no separate next-token objective is needed.
- Dots learn from the final block, their own submitted claims, calibration, comparative-advantage bidding and a write cost. Specialisation is expected to emerge, not be assigned.

Full specification with equations:

| Document | Contents |
|---|---|
| [docs/ubm.md](docs/ubm.md) | Universal BaseMapping tokenizer: atoms, byte fallback, hierarchical bases, canonical parsing, base learning, saved artifact |
| [docs/architecture.md](docs/architecture.md) | Workspace, dot contract and cell equations, coverage rule, settlement calculus, proof-style properties |
| [docs/learning.md](docs/learning.md) | Losses, confidence calibration, comparative-advantage bids, gradient/leakage rules, generation protocol |
| [docs/protocol.md](docs/protocol.md) | Data splits, metrics, matched baselines/ablations, gates G0–G5, config surface |
| [docs/milestones.md](docs/milestones.md) | M0–M6 deliverables, acceptance checks, hardware split |
| [docs/results.md](docs/results.md) | Recorded Kaggle verification, synthetic gate and enwik8 pilot results with honest verdicts |

## Core equations at a glance

**UBM base gain**: `gain(c) = (|c| - 1) * occ(c) - mu * |c|`. Parsing minimises the number of bases, breaking ties by longest base at the earliest position then lowest base ID.

**Settlement** for claims `(q_i, w_i)` on one spot with current belief `p`, support `u`, conflict `c`:

```
O(p,q) = sum_v min(p_v, q_v)                 shared mass
W      = sum_i w_i
m      = sum_i w_i q_i / W
k      = sum_i (w_i/W) * (1 - O(q_i,m))      claim conflict
sat(x) = x / (x + 1)
r      = 0 if blank else u*(1-c)             resistance
p'     = (r*p + sum_i w_i q_i) / (r + W)
u'     = sat(r + W) * (1 - k)
c'     = k
delta  = 1 if blank else 1 - O(p,p')
```

A spot settles after `stable_rounds` consecutive rounds with `u' >= theta_u`, `c' <= theta_c` and `delta <= theta_delta`.

**Learning**:

```
L = L_block + lambda_claim * L_claim + lambda_conf * L_conf
            + lambda_bid * L_bid + lambda_cost * L_cost
Q = exp(-CE(q, y))                    detached target
advantage_d = Q_d - mean_{e != d} Q_e
target_bid  = sigmoid(advantage / tau)
```

Target tokens enter only the loss, never the forward pass.

## Repository layout

```
AGENTS.md                   protected-main / stable-G4 contract and experiment workflow
summary.md                  context map — read this first in future sessions
.context/                   decisions and session notes (overflow context)
docs/                       complete v0 specification with equations
src/iecnn/
  ubm.py                    UBM tokenizer (pure Python)
  settlement.py             settlement calculus + plain-average ablation (pure Python)
  reference_model.py        pure-Python dots/workspace/coverage + generation reference
  reference_losses.py       pure-Python loss equations
  metrics.py                pure-Python bpb and secondary metrics
  synthetic.py              synthetic gate byte streams
  torch_model.py            batched PyTorch IECNN model (ablation flags) + block generation
  losses.py                 IECNN losses and credit assignment
  train.py                  training/evaluation loop + JSON run records + time cap + samples
  baseline.py               matched causal Transformer anchor + causal generation
  generation.py             prompted completion sampling + JSON/text sample records
scripts/
  train_ubm.py              train/inspect/encode/decode UBM
  train_iecnn.py            wrapper for src/iecnn/train.py
  train_baseline.py         matched Transformer training/eval runner
  make_synthetic.py         pattern / copy / repair synthetic byte corpora
  run_synthetic_gate.py     synthetic gate runner (all variants + baseline)
  prepare_enwik8.py         enwik8 90/5/5 split + UBM manifest
  smoke_reference.py        UBM -> reference model end-to-end smoke
configs/v0_tiny.json        tiny model + loss + training config
configs/baseline_tiny.json  matched tiny Transformer config
configs/ablations/          r1 / plain_average / no_cost / no_bid_loss / shared_dots
kaggle/                     self-contained Kaggle kernel bodies (foundation, gates, enwik8 long)
results/                    recorded Kaggle JSON run records + README
tests/                      unit, property and mechanics tests
```

## Quickstart

Local reference checks (no PyTorch needed):

```bash
python3 -m pytest -q
PYTHONPATH=src python3 scripts/smoke_reference.py
```

Train a UBM tokenizer on bytes (training split only):

```bash
PYTHONPATH=src python3 scripts/train_ubm.py train \
  --input data/train.bin --output data/ubm.json \
  --max-compounds 512 --max-len 6 --min-occ 2 --mu 2.0
PYTHONPATH=src python3 scripts/train_ubm.py info --model data/ubm.json
PYTHONPATH=src python3 scripts/train_ubm.py encode --model data/ubm.json \
  --input data/val.bin --output data/val.ids.json
PYTHONPATH=src python3 scripts/train_ubm.py decode --model data/ubm.json \
  --input data/val.ids.json --output data/val.roundtrip.bin
```

Synthetic gate data + tiny PyTorch run (requires PyTorch; run on Kaggle T4 or another GPU host, not installed locally):

```bash
PYTHONPATH=src python3 scripts/make_synthetic.py --task copy --out-dir data/synth_copy
PYTHONPATH=src python3 scripts/train_ubm.py train \
  --input data/synth_copy/train.bin --output data/synth_copy/ubm.json --max-compounds 0
PYTHONPATH=src python3 scripts/train_iecnn.py --config configs/v0_tiny.json \
  --ubm data/synth_copy/ubm.json --train data/synth_copy/train.bin \
  --val data/synth_copy/val.bin --steps 200 --out runs/synth_copy.pt \
  --max-seconds 3600 --prompt "abc" --max-new-tokens 64 --temperatures 0,0.7
# Or run all variants + matched baseline and write gate_summary.json:
PYTHONPATH=src python3 scripts/run_synthetic_gate.py --task copy --steps 200
```

`--max-seconds` (or `train.max_seconds` in the config) is a hard wall-clock
training cap: the loop stops cleanly, records `steps_completed`/`stop_reason`,
and generates from the best validation checkpoint. A config `generation`
section (or `--prompt`) makes the run print and save prompt completions to
`<out>.samples.json`; baseline runs do the same with standard causal sampling.

enwik8 pilot:

```bash
# On the PyTorch/Kaggle host, with enwik8 downloaded or local:
PYTHONPATH=src python3 scripts/prepare_enwik8.py --input enwik8 --out-dir data/enwik8
PYTHONPATH=src python3 scripts/train_iecnn.py --config configs/v0_tiny.json \
  --ubm data/enwik8/ubm.json --train data/enwik8/train.bin \
  --val data/enwik8/val.bin --steps 200 --out runs/enwik8_iecnn.pt
PYTHONPATH=src python3 scripts/train_baseline.py --config configs/baseline_tiny.json \
  --ubm data/enwik8/ubm.json --train data/enwik8/train.bin \
  --val data/enwik8/val.bin --steps 200 --out runs/enwik8_baseline.pt
```

Protocol: train on bytes `[0, 90 MB)`, validate `[90, 95 MB)`, test `[95, 100 MB)`. Train UBM on the training split only. Primary metric is bits per byte (target CE bits divided by target UTF-8 bytes), compared against a matched reference at equal tokenizer, parameters, tokens and compute. No test-set tuning. For pilot runs where pure-Python base induction is too slow on the full 90 MB, record the training-byte cap and fingerprint explicitly in the manifest/run record; do not present it as the full-corpus UBM.

## What v0 deliberately leaves out

Cross-block dot memory, context beyond the `W`-token prefix window, multi-block planning, a custom optimiser/loss, and joint block factorizations beyond the documented optional causal chain readout (the default block law remains the product of final spot beliefs). These are later research steps; see `.context/decisions.md` and `docs/milestones.md`.

## Context protocol

This repository follows the `summary.md`-first context protocol. Read [AGENTS.md](AGENTS.md) first, then [summary.md](summary.md); deep design rationale lives in `.context/decisions.md` and the docs above. Stable `main` is protected: experimental work belongs on separate branches/worktrees cloned from frozen G4. Keep `summary.md` small, current and true.
