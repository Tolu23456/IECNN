# Runbook

Copy-paste commands. The *why* behind each step is in
[`docs/protocol.md`](docs/protocol.md); the fixed rules are in
[`docs/README.md`](docs/README.md#conventions-used-in-the-ledgers).

All commands run from `/home/t85491005/IECNN`.

## Which host does what

| Task | Host |
|---|---|
| Syntax check, torch-free tests, arm registry edits | this box (`python3`) |
| Torch-dependent tests (`pytest tests/ -v`) | any box with torch (CI / GPU image) |
| Real training | Kaggle T4, one kernel at a time |

This box has **no torch** and `.venv` is not usable for training. Do not try to
run the model here; `python3 -m py_compile` and the pure subset are the local
gate.

## 1. Local checks before any commit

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

Expect `109 passed, 13 skipped`. The torch tests **error at collection** here
(`ModuleNotFoundError: torch`) — that is expected, not a regression. `pytest
tests/ -v` is the full suite and only works on a torch host (2026-12-10: 20
passed, 1 skipped on the last full CPU run).

## 2. Add and register an arm

1. Implement the mechanism flag-gated, zero-init, params appended last (see
   checklist in [`docs/protocol.md`](docs/protocol.md#6-adding-a-mechanism--checklist)).
2. Thread the flag through `scripts/arm_specs.py:iecnn` (`signature` and the
   `model` dict).
3. Register one control + one mechanism arm in `scripts/ab_small.py:ARMS`.
   Keep the control in the same session; copy the matched `-c` arm and add the
   suffix (e.g. `-kres8`).
4. Run the local checks above, then commit and push.

## 3. Emit, push and watch a kernel

```bash
# requires: git push first -- the kernel clones GitHub main at run time
python3 scripts/mk_kernel.py <tag> 900 "<arm,arm,...>" 0 \
  90000000 90000000 5000000 450 0 /tmp/<tag>

kaggle kernels push -p /tmp/<tag>

# background watcher: polls, fetches outputs, writes /tmp/<tag>_watch.log
nohup scripts/watch_kernel.sh <tag> >/dev/null 2>&1 &
```

`mk_kernel.py` args: `tag budget_s arms seed n_train val_off n_val mark_s gen dir`.
Use `mark_s=450` for anything that will become a claim; `0` only for a screen.
Optional env: `ARM_TOKENS=<n>` for an equal-token run, `ARM_HARD_S=<s>` as its
wall-clock safety valve.

Early abort signals, in order of cheapness:

```bash
grep -E "DRY [0-9]+/[0-9]+ arms ok|PREFLIGHT FAILED" /tmp/<tag>_out/*.log
grep -E "RESULT |SUMMARY|SLOW|TIMED RUN OVERRAN" /tmp/<tag>_out/*.log
tail -3 /tmp/<tag>_watch.log          # queue vs RUNNING vs done
```

## 4. Read the result

```bash
# one line per arm: bpc_final, bpc_train, gap, tokens, s/step, bpc@eqtok
grep "^RESULT " /tmp/<tag>_out/*.log
# per-arm population/geometry audit
python3 -c "import json,glob;print(json.dumps(json.load(open(glob.glob('/tmp/<tag>_out/pop_*.json')[0])),indent=1))"
```

Check, in order: `DRY n/n`, no `"exit": "preflight"`, `data_fp` matches
`a23bcd55c7/afc1109404`, then `bpc_final` (equal wall clock) and `bpc@eqtok`
(equal tokens) against the in-session control. Geometry fields that matter:
`effective_dots`, `dot_dist_back`, `dot_read_entropy`, `alone_bpc`,
`drop_one_delta_bpc`.

## 5. Record the result

1. Long form → `reports/<campaign>.md` (table + verdict).
2. One row → `DECISIONS.md` (`measured`, `verdict`, `falsified`, next).
3. Update the top of `STATUS.md`.
4. If the falsifier fired, add the mechanism to the do-not-reopen list.

## 6. Git

```bash
git add -A && git commit -m "<area>: <one-line claim>" && git push origin HEAD
```

Small, single-purpose commits. Do not commit `checkpoints/` or `data/` (both
git-ignored). Do not overwrite `scripts/probe_channels.py`.
