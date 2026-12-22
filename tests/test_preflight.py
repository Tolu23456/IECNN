"""Tests for the GPU-kernel preflight (see scripts/preflight.py)."""
from __future__ import annotations

import os
import sys

import pytest

from scripts.preflight import (count_files, preflight, require_lean_workdir,
                               require_source, run_bounded)


def test_require_source_finds_the_fix(tmp_path) -> None:
    p = tmp_path / "arm.py"
    p.write_text("deadline = t0 + (args.minutes * 60)\n")
    require_source(str(p), "deadline = t0 + (args.minutes")
    with pytest.raises(SystemExit) as exc:
        require_source(str(p), "while step < args.steps:")
    assert "predates the fix" in str(exc.value)


def test_require_source_reports_a_missing_file(tmp_path) -> None:
    with pytest.raises(SystemExit) as exc:
        require_source(str(tmp_path / "nope.py"), "x")
    assert "cannot read" in str(exc.value)


def test_lean_workdir_rejects_a_clone_sized_tree(tmp_path) -> None:
    assert require_lean_workdir(str(tmp_path), max_files=10) == 0
    for i in range(11):
        (tmp_path / f"f{i}.bin").write_bytes(b"x")
    assert count_files(str(tmp_path)) == 11
    with pytest.raises(SystemExit) as exc:
        require_lean_workdir(str(tmp_path), max_files=10)
    assert "publish only results" in str(exc.value)


def test_run_bounded_kills_an_overrunning_arm() -> None:
    assert run_bounded([sys.executable, "-c", "pass"], 10) == 0
    with pytest.raises(SystemExit) as exc:
        run_bounded([sys.executable, "-c",
                     "import time; time.sleep(5)"], 0.2)
    assert "exceeded" in str(exc.value)


def test_mk_kernel_emits_a_bounded_outside_clone(tmp_path) -> None:
    """The emitter must bake in the 2026-12-09 fixes, not rely on the operator."""
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "kernel"
    subprocess.run(
        [sys.executable, os.path.join(repo, "scripts/mk_kernel.py"),
         "t", "60", "iecnn-x-kres8,armB", "0", "100", "50", "10", "0", "0",
         str(out)],
        check=True, cwd=repo)
    src = (out / "iecnn_gpu.py").read_text()
    assert 'REPO_DIR = "/tmp/iecnn"' in src          # clone outside /kaggle
    assert "hard = int(float(BUDGET)) * len(names) + 1200" in src
    assert "run_bounded(" in src                      # driver-side bound
    assert 'any("kres" in a for a in ARMS.split(","))' in src  # conditional
    assert "ARM_BREAK_SCAN" not in src                # removed mechanism


def test_mk_kernel_requires_post_glu_for_glu_arms(tmp_path) -> None:
    """A stale checkout would silently build a narrow GELU block instead of
    SwiGLU when head_post=341; the emitter must refuse it."""
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "kernel-glu"
    subprocess.run(
        [sys.executable, os.path.join(repo, "scripts/mk_kernel.py"),
         "t", "60", "iecnn-n3-x5-p1-ln-decay-d128-w341-rr2-c-glu", "0",
         "100", "50", "10", "0", "0", str(out)],
        check=True, cwd=repo)
    src = (out / "iecnn_gpu.py").read_text()
    assert 'any("glu" in a for a in ARMS.split(","))' in src
    assert '("models/region.py", "post_glu")' in src


def test_legacy_runner_carries_the_same_guards() -> None:
    """kaggle_runner90.py is the old duplicate driver; it must not regress."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo, "scripts/kaggle_runner90.py")) as f:
        src = f.read()
    assert 'REPO_DIR = "/tmp/iecnn"' in src
    assert "run_bounded(" in src
    assert "preflight(REPO_DIR" in src
    assert 'cwd=os.path.join(W, "IECNN")' not in src


def test_preflight_checks_every_file_and_returns_a_commit(tmp_path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "arm.py").write_text("FIXED = True\n")
    work = tmp_path / "work"
    work.mkdir()
    commit = preflight(str(repo), required=[("scripts/arm.py", "FIXED = True")],
                       working=str(work))
    assert commit == "unknown"  # not a git repo: provenance is honest about it
    # all characters of this needle exist in "FIXED = True\n", but the
    # ordered substring does not: the guard must not degrade to a char check.
    with pytest.raises(SystemExit):
        preflight(str(repo),
                  required=[("scripts/arm.py", "True = FIXED")],
                  working=str(work))
    with pytest.raises(SystemExit):
        preflight(str(repo), required=[("scripts/arm.py", "NOT_THERE")],
                  working=str(work))
