"""Mechanical preflight for Kaggle GPU kernels.

Written after the 2026-12-09 failure: a queued kernel had *already cloned*
`main` before a fix was pushed, its third arm looped for 11.8 h into the 12 h
session limit, and the two good arms' summaries were then unrecoverable --
because `/kaggle/working` held the full git clone (5,500 files), the finished
session's log was truncated to its last ~3.9 MB, and one page of the output
listing did not return in 260 s.

The three things that would have prevented it are small and mechanical:

  * assert the checkout actually contains the fix you think it does;
  * keep `/kaggle/working` lean, so results and their listing are fetchable;
  * bound every arm in the *driver* with a wall-clock timeout.

Torch-free on purpose: it must run on the cheapest box and in a plain test.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys


def require_source(path: str, *needles: str) -> None:
    """Exit unless `path` contains every needle (the fix you are relying on)."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        raise SystemExit(f"preflight: cannot read {path}: {exc}")
    missing = [n for n in needles if n not in text]
    if missing:
        raise SystemExit(
            f"preflight: {path} does not contain {missing!r}; "
            "this checkout predates the fix -- refusing to run")


def count_files(root: str) -> int:
    n = 0
    for _dirpath, _dirs, files in os.walk(root):
        n += len(files)
    return n


def require_lean_workdir(root: str, max_files: int = 200) -> int:
    """Exit if the output directory is already a clone-sized tree.

    A big `root` makes the kernel's output listing slow enough that the results
    are effectively unfetchable (measured: >260 s for page 0 of 5,500 files).
    Clone into /tmp instead.
    """
    n = count_files(root) if os.path.isdir(root) else 0
    if n > max_files:
        raise SystemExit(
            f"preflight: {root} holds {n} files (> {max_files}); "
            "publish only results -- clone the repo outside it")
    return n


def run_bounded(cmd, seconds: float, env=None) -> int:
    """Run a command with a hard wall-clock bound; exit(3) on timeout.

    The 2026-12-09 arm bound lived only inside the trainer, and the arm that
    lacked it ran for 11.8 h. The driver must not trust the arm.

    On POSIX the child gets its own process group and a timeout kills the
    whole group, so a wrapper (clean_runner eval/diagnose spawn helpers) cannot
    leave an orphaned GPU worker running after the phase bound fires.
    """
    timeout = max(1.0, float(seconds))
    kwargs = {"env": env}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        return int(proc.wait(timeout=timeout))
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        else:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise SystemExit(
            f"preflight: command exceeded {seconds:.0f}s; aborting")


def commit_id(repo: str) -> str:
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def preflight(repo: str, required=(), working: str = "/kaggle/working",
              max_files: int = 200) -> str:
    """Print provenance and enforce the checks; return the commit id."""
    commit = commit_id(repo)
    n = require_lean_workdir(working, max_files=max_files)
    for rel, needles in required:
        if isinstance(needles, str):
            needles = (needles,)
        require_source(os.path.join(repo, rel), *needles)
    print(f"PREFLIGHT_REPO {repo} commit {commit} working_files {n}",
          flush=True)
    return commit


if __name__ == "__main__":  # allow `python scripts/preflight.py <repo>`
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    preflight(repo)
