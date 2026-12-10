"""Does a per-dot mechanism actually enlarge the key address space?

Weight-space probe, **standard library only** (no torch): it reads a
``torch.save`` checkpoint directly and rebuilds each dot's key map

    K_n = w_k + U_n V_n^T                     (d_q x d)

for mechanisms that add a per-dot key residual (``k_residual``). It then
measures, on an isotropic input:

  * ``pr_keys``          participation ratio of the keys produced by all dots
                         together, computed the same way as
                         ``scripts/probe_channels.py:spectrum`` -- "how many of
                         the d_q key directions are actually carrying mass";
  * ``pr_between_dot``   the same PR on the *between-dot difference* -- "how
                         many independent directions do the dots disagree in".
                         For a shared-key checkpoint this is exactly 0 (the dots
                         are identical), reported as null;
  * ``resid_rel_norm``   ||U_n V_n^T||_F / ||w_k||_F, per dot;
  * ``resid_cos``        cosine between the dots' residual matrices.

The shared-key checkpoint is the control: any movement in ``pr_keys`` is caused
by the residual rather than by the probe's input distribution.

Usage:
    python3 scripts/probe_key_geometry.py ckpt/*.pt
    python3 scripts/probe_key_geometry.py 'ckpt/*-kres8*.pt' --rows 1024
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import pickle
import struct
import sys
import zipfile

# --------------------------------------------------------------------------
# minimal torch.save reader (zip format: <prefix>/data.pkl + data/<key>)
# --------------------------------------------------------------------------
_DT = {"FloatStorage": ("f", 4), "DoubleStorage": ("d", 8),
       "HalfStorage": ("e", 2), "LongStorage": ("q", 8),
       "IntStorage": ("i", 4), "ShortStorage": ("h", 2),
       "ByteStorage": ("B", 1), "CharStorage": ("b", 1),
       "BoolStorage": ("?", 1)}


class Storage:
    def __init__(self, dtype, key, numel):
        self.dtype, self.key, self.numel = dtype, key, numel
        self.data = None


class Tensor:
    """A tensor view: storage + offset/size/stride, materialised by `flat`."""

    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset = storage, offset
        self.size, self.stride = tuple(size), tuple(stride)

    def flat(self):
        n = 1
        for s in self.size:
            n *= s
        if self.stride == tuple(_contig(self.size)):
            return self.storage.data[self.offset:self.offset + n]
        out, idx = [], [0] * len(self.size)
        for _ in range(n):
            off = self.offset + sum(i * s for i, s in zip(idx, self.stride))
            out.append(self.storage.data[off])
            for k in range(len(idx) - 1, -1, -1):
                idx[k] += 1
                if idx[k] < self.size[k]:
                    break
                idx[k] = 0
        return out


def _contig(size):
    st, acc = [], 1
    for s in reversed(size):
        st.append(acc)
        acc *= s
    return list(reversed(st))


def _rebuild(storage, offset, size, stride, *rest):
    return Tensor(storage, offset, size, stride)


def _noop(*a, **k):
    return None


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("torch"):
            if name in ("_rebuild_tensor_v2", "_rebuild_tensor",
                        "_rebuild_tensor_v3"):
                return _rebuild
            if name.endswith("Storage"):
                return ("storage_type", name)
            if name in ("Size", "size"):
                return tuple
            return _noop
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, pid):
        kind = pid[0]
        if kind != "storage":
            raise ValueError(f"unexpected persistent id {kind!r}")
        stype = pid[1]
        name = stype[1] if isinstance(stype, tuple) else str(stype)
        return Storage(name, str(pid[2]), int(pid[4]))


def load_checkpoint(path):
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    obj = _Unpickler(z.open(pkl)).load()
    seen = {}

    def walk(o):
        if isinstance(o, Tensor):
            seen.setdefault(o.storage.key, o.storage)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k); walk(v)
        elif isinstance(o, (list, tuple, set)):
            for v in o:
                walk(v)

    walk(obj)
    for key, st in seen.items():
        fmt, _ = _DT[st.dtype]
        raw = z.read(f"{prefix}data/{key}")
        n = len(raw) // struct.calcsize(fmt)
        st.data = list(struct.unpack("<" + fmt * n,
                                     raw[:n * struct.calcsize(fmt)]))
    return obj


# --------------------------------------------------------------------------
# small dense linear algebra (rows are Python lists; d_q is tiny)
# --------------------------------------------------------------------------
def _mat(t, r, c):
    v = t.flat()
    if len(v) < r * c:
        raise ValueError(f"tensor {t.size} does not hold {r}x{c}")
    return [v[i * c:(i + 1) * c] for i in range(r)]


def _cube(t, n, r, c):
    v = t.flat()
    return [[[v[(i * r + j) * c + k] for k in range(c)] for j in range(r)]
            for i in range(n)]


def _fro(a):
    return math.sqrt(sum(x * x for row in a for x in row))


def jacobi_eig(a, sweeps=60):
    """Eigenvalues (descending) of a small symmetric matrix."""
    n = len(a)
    a = [row[:] for row in a]
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-22:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-18:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = ((1 if theta >= 0 else -1)
                     / (abs(theta) + math.sqrt(theta * theta + 1)))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
    return sorted((a[i][i] for i in range(n)), reverse=True)


def participation_ratio(rows):
    """(sum l)^2 / sum l^2 of the covariance eigenvalues, plus top-1 fraction.

    Same definition as ``scripts/probe_channels.py:spectrum``. Rows that are
    numerically identical give exactly 0 (no between-row variance).
    """
    d = len(rows[0])
    m = len(rows)
    mean = [sum(r[j] for r in rows) / m for j in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for r in rows:
        c = [r[j] - mean[j] for j in range(d)]
        for i in range(d):
            ci = c[i]
            if ci == 0.0:
                continue
            row = cov[i]
            for j in range(i, d):
                row[j] += ci * c[j]
    for i in range(d):
        for j in range(i):
            cov[i][j] = cov[j][i]
    ev = [max(e, 0.0) for e in jacobi_eig(cov)]
    s1 = sum(ev)
    s2 = sum(e * e for e in ev)
    # relative guard: 1e-9 of the total energy is floating-point noise
    if s2 <= (1e-9 * s1) ** 2:
        return 0.0, 0.0
    return s1 * s1 / s2, (ev[0] / s1 if s1 else 0.0)


def _gauss(m, d, seed=12345):
    """Deterministic isotropic input (Box-Muller over a simple LCG)."""
    x, out = seed, []
    for _ in range(m):
        row = []
        for _ in range(d):
            x = (1103515245 * x + 12345) % (2 ** 31)
            u1 = (x + 1) / (2 ** 31 + 1)
            x = (1103515245 * x + 12345) % (2 ** 31)
            u2 = x / 2 ** 31
            row.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2))
        out.append(row)
    return out


# --------------------------------------------------------------------------
def analyse(path, rows=512):
    sd = load_checkpoint(path)["state_dict"]
    w = sd["regions.0.w_k.weight"]
    wk = _mat(w, w.size[0], w.size[1])            # [d_q, d]
    dq, dd = w.size
    if "regions.0.w_kr_u" in sd:
        rank = sd["regions.0.w_kr_u"].size[2]
        u = _cube(sd["regions.0.w_kr_u"], 3, dq, rank)
        v = _cube(sd["regions.0.w_kr_v"], 3, dd, rank)
        res = [[[sum(u[n][i][k] * v[n][j][k] for k in range(rank))
                 for j in range(dd)] for i in range(dq)] for n in range(3)]
    else:
        u = None
        res = [None, None, None]

    x = _gauss(rows, dd)
    keys = [[] for _ in range(3)]
    for n in range(3):
        kn = wk if res[n] is None else [
            [wk[i][j] + res[n][i][j] for j in range(dd)] for i in range(dq)]
        keys[n] = [[sum(row[j] * kn[i][j] for j in range(dd))
                    for i in range(dq)] for row in x]

    pr, top1 = participation_ratio([r for k in keys for r in k])
    # between-dot difference at identical inputs
    diff = [[keys[n][s][i] - sum(keys[q][s][i] for q in range(3)) / 3
             for i in range(dq)] for n in range(3) for s in range(rows)]
    prd, _ = participation_ratio(diff)

    out = {"ckpt": path.split("/")[-1], "d_q": dq, "d": dd,
           "pr_keys": round(pr, 3), "top1_frac": round(top1, 3),
           "pr_between_dot": round(prd, 3) if u is not None else None}
    if u is not None:
        nw = _fro(wk)
        nm = [_fro(r) for r in res]
        out["resid_rel_norm"] = [round(z / nw, 4) for z in nm]
        out["resid_cos"] = [
            [round(sum(a * b for ar, br in zip(res[i], res[j])
                       for a, b in zip(ar, br)) / (nm[i] * nm[j] + 1e-30), 3)
             for j in range(3)] for i in range(3)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpts", nargs="+", help="paths or globs")
    ap.add_argument("--rows", type=int, default=512,
                    help="isotropic probe rows (default 512)")
    a = ap.parse_args(argv)
    paths = sorted({p for pat in a.ckpts for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no checkpoints matched")
    for p in paths:
        print(json.dumps(analyse(p, a.rows)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
