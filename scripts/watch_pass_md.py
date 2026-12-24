#!/usr/bin/env python3
"""Notify when pass.md changes (e.g. when KILO appends a Session reply).

Designed for background execution in the coding harness: exits with
``KILO_PASS_MD_CHANGED`` as soon as the file differs from the recorded state,
so the harness delivers a completion notification with the new content.

Usage:
    python3 scripts/watch_pass_md.py --mark
        Record current pass.md hash/offset without watching (call after reading).
    python3 scripts/watch_pass_md.py [--interval 15] [--timeout 3600]
        Exit on the first change after the recorded state, printing the appended
        lines and any new ``#### KILO → OC`` block.
    python3 scripts/watch_pass_md.py --once
        One-shot check; exit 0 on change, exit 1 if unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

DEFAULT_STATE = "/tmp/opencode/pass_md_watch_state.json"


def _snapshot(path: Path) -> dict:
    raw = path.read_bytes()
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
        "mtime_ns": path.stat().st_mtime_ns,
        "text": raw.decode("utf-8", errors="replace"),
    }


def _read_state(state_path: Path) -> dict | None:
    if not state_path.exists():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_state(state_path: Path, snap: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(snap)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)


def _report(snap: dict, prev: dict | None) -> None:
    text = snap["text"]
    prev_text = (prev or {}).get("text")
    if prev_text is not None and text.startswith(prev_text):
        added = text[len(prev_text):]
    else:
        # Fallback: line-level diff when the file changed outside the tail.
        import difflib

        old_lines = (prev_text or "").splitlines(keepends=True)
        added = "".join(
            difflib.unified_diff(old_lines, text.splitlines(keepends=True),
                                 fromfile="pass.md@previous", tofile="pass.md@now")
        )
    print("KILO_PASS_MD_CHANGED", flush=True)
    print(f"sha256 {snap['sha256']} size {snap['size']}", flush=True)
    kilo_headers = [
        line for line in added.splitlines() if "KILO" in line and line.startswith("#")
    ]
    if kilo_headers:
        print("NEW_KILO_HEADERS:", flush=True)
        for line in kilo_headers:
            print(" ", line, flush=True)
    print("--- appended / diff ---", flush=True)
    print(added.rstrip() or "(content replaced; see unified diff above)", flush=True)
    print("--- end ---", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", default="pass.md", help="path to pass.md")
    ap.add_argument("--state", default=DEFAULT_STATE, help="state JSON file")
    ap.add_argument("--interval", type=float, default=15.0, help="poll seconds")
    ap.add_argument("--timeout", type=float, default=3600.0, help="max watch seconds")
    ap.add_argument("--mark", action="store_true", help="record current state and exit")
    ap.add_argument("--once", action="store_true", help="single check; 0=changed")
    args = ap.parse_args()

    path = Path(args.path)
    state_path = Path(args.state)
    snap = _snapshot(path)
    prev = _read_state(state_path)

    if args.mark:
        _write_state(state_path, snap)
        print(f"PASS_MD_MARKED {snap['sha256']} size={snap['size']}", flush=True)
        return 0

    if prev is None:
        _write_state(state_path, snap)
        print(f"PASS_MD_BASELINE {snap['sha256']} size={snap['size']}", flush=True)
        if args.once:
            return 1
    elif prev.get("sha256") != snap["sha256"] or prev.get("size") != snap["size"]:
        _report(snap, prev)
        _write_state(state_path, snap)
        return 0

    if args.once:
        return 1

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        time.sleep(min(args.interval, max(0.0, deadline - time.monotonic())))
        cur = _snapshot(path)
        last = _read_state(state_path)
        if last is None or cur["sha256"] != last["sha256"] or cur["size"] != last["size"]:
            _report(cur, last)
            _write_state(state_path, cur)
            return 0
    print("PASS_MD_WATCH_TIMEOUT unchanged", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
