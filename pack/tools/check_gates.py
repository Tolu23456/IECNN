#!/usr/bin/env python3
"""Usage: check_gates.py runs.json
runs.json: [{"role":"full","seed":0,"best_bpb":2.9,"params":62000,"num_dots":4}, ...]
roles: full, baseline, one_dot, one_round, plain_average, same_views, readout_only
Checks one (steps, budget) group at a time."""
import json, sys

def check(runs):
    by = {}
    for r in runs:
        by.setdefault(r["role"], {})[r["seed"]] = r
    out = []
    full, base = by.get("full", {}), by.get("baseline", {})
    seeds = {0, 1, 2}
    def gap(role, margin):
        other = by.get(role, {})
        ok = seeds <= set(full) and seeds <= set(other) and all(
            other[s]["best_bpb"] - full[s]["best_bpb"] >= margin for s in seeds)
        out.append((f"beats {role} by >= {margin} on every seed", ok))
    ok = seeds <= set(full) and seeds <= set(base) and all(
        full[s]["best_bpb"] < base[s]["best_bpb"] for s in seeds)
    out.append(("below baseline on every seed", ok))
    out.append(("params <= 64316", bool(full) and all(r["params"] <= 64316 for r in full.values())))
    out.append(("at least 4 dots", bool(full) and all(r.get("num_dots", 0) >= 4 for r in full.values())))
    for role in ("one_dot", "one_round", "plain_average", "same_views"):
        gap(role, 0.03)
    gap("readout_only", 0.30)
    return out

if __name__ == "__main__":
    res = check(json.load(open(sys.argv[1])))
    for name, ok in res:
        print("PASS" if ok else "FAIL", name)
    sys.exit(0 if all(ok for _, ok in res) else 1)
