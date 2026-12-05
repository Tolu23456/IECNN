"""7 h TinyStories run: download the corpus, pre-flight, then train sc3ev.

One arm, one seed, full official train split (1.92 GB, uint8 in RAM). The
windowed copy arm (`sc3ev`) is the strongest self-contained generator: it needs
no external index, so the whole corpus fits and the checkpoint decodes with the
same 256-byte context the model was trained on.

Data is downloaded, never streamed, and the sizes are checked before training.
The timed budget excludes the download and the DRY pass, which builds the model,
runs one fwd/bwd, one val pass and the pointer audit.

Env:
  K_BUDGET   timed seconds (default 25200 = 7 h)
  K_ARM      arm name (default sc3ev)
  K_SAVE_EVERY  checkpoint seconds (default 1800)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

TAG = os.environ.get("K_TAG", "ts7h")
BUDGET = os.environ.get("K_BUDGET", "25200")
ARM = os.environ.get(
    "K_ARM", "iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3ev")
ARM_B = os.environ.get("K_B", "32")
ARM_T = os.environ.get("K_T", "256")
VALW = os.environ.get("K_VALW", "160")
MARK_S = os.environ.get("K_MARK_S", "300")
SAVE_EVERY = os.environ.get("K_SAVE_EVERY", "1800")
SEED = os.environ.get("K_SEED", "0")
GEN = os.environ.get("K_GEN", "1")

W = "/kaggle/working"
REPO = "https://github.com/Tolu23456/IECNN.git"
HF = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {
    "TinyStories-train.txt": 1_924_281_556,
    "TinyStories-valid.txt": 19_447_282,
}


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def download(name: str, want: int) -> str:
    """Download once, verify the exact byte count, return the local path."""
    dst = os.path.join(W, "ts_" + ("train" if "train" in name else "val") + ".txt")
    if os.path.exists(dst) and os.path.getsize(dst) == want:
        print(f"have {dst} {want} bytes", flush=True)
        return dst
    part = dst + ".part"
    for attempt in range(4):
        try:
            print(f"downloading {name} -> {dst} (attempt {attempt + 1})", flush=True)
            t0 = time.time()
            with urllib.request.urlopen(HF + name, timeout=120) as r, \
                    open(part, "wb") as f:
                got = 0
                next_print = 200 << 20
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    got += len(b)
                    if got >= next_print:
                        mb = got / 2**20
                        print(f"  {mb:.0f} MiB {mb / (time.time() - t0):.1f} MiB/s",
                              flush=True)
                        next_print += 200 << 20
            n = os.path.getsize(part)
            if n != want:
                raise RuntimeError(f"{name}: got {n} bytes, expected {want}")
            os.replace(part, dst)
            h = hashlib.sha256()
            with open(dst, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            print(f"downloaded {dst} {n} bytes sha256 {h.hexdigest()}", flush=True)
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"download failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(10)
    raise SystemExit(f"could not download {name}")


def main() -> int:
    os.makedirs(W, exist_ok=True)
    os.chdir(W)
    if not os.path.isdir("IECNN"):
        sh(["git", "clone", "--depth", "1", REPO, "IECNN"], check=True)
    os.chdir("IECNN")
    sh(["git", "pull", "--ff-only", "origin", "main"], check=False)
    sh(["git", "log", "--oneline", "-1"])

    sh([sys.executable, "-c",
        "import torch; p=torch.cuda.get_device_properties(0); "
        "print('GPU', torch.cuda.get_device_name(0), p.total_memory//2**30, 'GiB', "
        "'torch', torch.__version__)"])

    tr = download("TinyStories-train.txt", FILES["TinyStories-train.txt"])
    va = download("TinyStories-valid.txt", FILES["TinyStories-valid.txt"])
    n_train = os.path.getsize(tr)
    n_val = os.path.getsize(va)
    stride = max(1, (n_val - 300) // (int(VALW) * int(ARM_T)))
    print(f"train={n_train} val={n_val} stride={stride} mark={MARK_S}s "
          f"gen={GEN}", flush=True)

    os.makedirs(os.path.join(W, "ckpt"), exist_ok=True)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": ".",
        "ARM_B": ARM_B,
        "ARM_T": ARM_T,
        "ARM_THREADS": "4",
        "ARM_TRAIN": tr,
        "ARM_VAL": va,
        "ARM_NTRAIN": str(n_train),
        "ARM_NVAL": str(n_val),
        "ARM_VALW": VALW,
        "ARM_VALSTRIDE": str(stride),
        "ARM_MARK_S": MARK_S,
        "ARM_GEN": GEN,
        "ARM_GEN_N": "240",
        "ARM_COMPILE": "0",
        "ARM_BREAK_SCAN": "1",
        "ARM_SEED": SEED,
        "ARM_SAVE": os.path.join(W, "ckpt"),
        "ARM_SAVE_EVERY": SAVE_EVERY,
        # abort a pathologically throttled host at the first heartbeat
        "ARM_SLOW_GATE": "0.10",
        "ARM_TOKENS": "0",
        "ARM_HARD_S": "0",
        "ARM_GCOPY_HIST": "0",
    })

    print("=== TAG", TAG, "arm", ARM, "budget", BUDGET, flush=True)
    dry_env = dict(env)
    dry_env["ARM_DRY"] = "1"
    dry_env["ARM_SLOW_GATE"] = "0"
    dry_env["ARM_SAVE"] = ""
    d = subprocess.run([sys.executable, "-u", "scripts/ab_small.py", "1", ARM],
                       env=dry_env, cwd=os.path.join(W, "IECNN"),
                       capture_output=True, text=True)
    print(d.stdout[-20000:], flush=True)
    print(d.stderr[-8000:], flush=True)
    if d.returncode != 0 or "DRY 1/1 arms ok" not in d.stdout:
        print("=== PREFLIGHT FAILED -- not starting the timed run", flush=True)
        with open(os.path.join(W, f"results_{TAG}.jsonl"), "w") as f:
            f.write(json.dumps({"tag": TAG, "arm": ARM, "budget": BUDGET,
                                "exit": "preflight",
                                "stdout": d.stdout[-4000:]}) + "\n")
        return 1

    proc = subprocess.run(
        [sys.executable, "-u", "scripts/ab_small.py", BUDGET, ARM],
        env=env, cwd=os.path.join(W, "IECNN"))

    with open(os.path.join(W, f"results_{TAG}.jsonl"), "a") as f:
        f.write(json.dumps({"tag": TAG, "arm": ARM, "budget": BUDGET,
                            "exit": proc.returncode}) + "\n")
    print("=== TIMED EXIT", proc.returncode, flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
