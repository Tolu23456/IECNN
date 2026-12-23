#!/usr/bin/env python3
"""Create a self-contained Kaggle script kernel from the current working tree.

Usage:
    python3 scripts/make_kaggle_kernel.py voidmaster000/iecnn-v0-gates-cpu \
        --body kaggle/gates_body.py --title "iecnn v0 synthetic gates cpu"

Then push the printed directory with the Kaggle CLI:
    kaggle kernels push -p /tmp/iecnn_kaggle_kernels/<slug>

The generated script embeds a gzipped tar of src/, scripts/, configs/, tests/,
docs/, README.md, summary.md and .context/, so runs are pinned to the local
working tree without needing a GitHub push or local PyTorch install.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "scripts", "configs", "tests", "docs", "README.md", "summary.md", ".context"]

PRELUDE = '''\
import base64, io, os, subprocess, sys, tarfile, time
ROOT = "/tmp/iecnn_work/iecnn"
os.makedirs(ROOT, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode="r:gz") as tf:
    tf.extractall(ROOT)
ENV = dict(os.environ)
ENV["PYTHONPATH"] = ROOT + "/src"
ENV["PYTHONUNBUFFERED"] = "1"
if ROOT + "/src" not in sys.path:
    sys.path.insert(0, ROOT + "/src")

def run(args, *, check=False, env=None, cwd=ROOT):
    print("\\n+ " + " ".join(str(a) for a in args), flush=True)
    p = subprocess.run([str(a) for a in args], cwd=cwd, env=env or ENV)
    print(f"[exit {p.returncode}]", flush=True)
    if check and p.returncode != 0:
        raise SystemExit(p.returncode)
    return p.returncode

import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
'''


def bundle_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in INCLUDE:
            p = ROOT / rel
            if not p.exists():
                continue

            def filt(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                if "__pycache__" in info.name or info.name.endswith(".pyc"):
                    return None
                return info

            tf.add(p, arcname=rel, filter=filt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kernel", help="Kaggle kernel id: owner/slug")
    ap.add_argument("--body", required=True, help="kernel body script")
    ap.add_argument("--title", default=None)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--tpu", action="store_true")
    ap.add_argument("--dataset", action="append", default=[],
                    help="Kaggle dataset slug to mount (repeatable)")
    ap.add_argument("--env", action="append", default=[],
                    help="KEY=VALUE environment assignment embedded before body")
    ap.add_argument("--out-root", default="/tmp/iecnn_kaggle_kernels")
    args = ap.parse_args()

    if args.gpu and args.tpu:
        ap.error("--gpu and --tpu are mutually exclusive")
    owner, slug = args.kernel.split("/", 1)
    out = Path(args.out_root) / slug
    out.mkdir(parents=True, exist_ok=True)
    body = Path(args.body).read_text(encoding="utf-8")
    env_lines = []
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            ap.error(f"--env expects KEY=VALUE, got {item!r}")
        env_lines.append(f"os.environ[{key!r}] = {value!r}")
    env_prefix = ("\n".join(env_lines) + "\n") if env_lines else ""
    full = "BUNDLE_B64 = " + repr(bundle_b64()) + "\n" + PRELUDE + "\n" + env_prefix + body
    (out / f"{slug}.py").write_text(full, encoding="utf-8")
    if args.gpu:
        image = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
        shape = "NvidiaTeslaT4"
        keywords = ["gpu"]
    elif args.tpu:
        image = "gcr.io/kaggle-private-byod/python-tpuvm@sha256:271436187e16d0c8fa051669469fdb1bd3aac010303dc452a605d73eba27b42f"
        shape = "TpuV5E8"
        keywords = ["tpu"]
    else:
        image = "gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66"
        shape = "None"
        keywords = []
    meta = {
        "id": args.kernel,
        "title": args.title or slug.replace("-", " "),
        "code_file": f"{slug}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(args.gpu),
        "enable_tpu": bool(args.tpu),
        "enable_internet": True,
        "keywords": keywords,
        "dataset_sources": args.dataset,
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "docker_image": image,
        "machine_shape": shape,
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
