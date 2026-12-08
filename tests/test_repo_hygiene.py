"""Guard against a source file being silently swallowed by .gitignore.

`*_token*` in `.gitignore` (intended for credential/tokenizer artefacts) once
ignored `models/stream_tokenizer.py` and its test.  They existed locally, the
tests passed, and the module was missing on the remote kernel -- a failure that
only shows up at run time.  This test makes it show up at commit time instead.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIRS = ("models", "scripts", "tests")


def test_no_source_file_is_gitignored():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    files = [str(p.relative_to(ROOT))
             for d in DIRS for p in (ROOT / d).rglob("*.py")]
    assert files
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "--stdin"],
                       input="\n".join(files), capture_output=True, text=True)
    ignored = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert not ignored, f"source files are gitignored: {ignored}"
