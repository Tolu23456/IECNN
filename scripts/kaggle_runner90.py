"""Canonical 90 MB / 5 MB Kaggle T4 runner for `scripts/ab_small.py`.

Versioned here because the kernel entry point is a throwaway directory and
`/tmp` has already been wiped twice, taking the runner with it. The kernel
script should clone the repo and then `exec` this file; everything below is
idempotent, so running it from inside an existing clone is harmless.

Corpus: enwik8 with the canonical split -- train = bytes [0, 90_000_000), val =
bytes [90_000_000, 95_000_000), last 5 MB never touched. Absolute bpc is not
comparable with the 60 MB / 5 MB rows; every session re-runs its own in-session
control and claims are in-session only.

Before the timed run this executes `ARM_DRY=1`, which builds every arm, does one
fwd/bwd, one val pass and the pointer audit, so a config or shape error costs
seconds instead of hours. For a GLOBAL copy arm the DRY pass also BUILDS the
suffix index and persists it, so the timed run only `np.load`s it: the build is
inside the dry pass, i.e. outside the timed budget.

Env (all optional):
  K_TAG          results file tag                       (default "g4b900")
  K_BUDGET       seconds per arm                        (default "900")
  K_ARMS         comma-separated arm names              (default: the g4 confirm)
  K_B, K_T, K_VALW, K_SEED, K_MARK_S
  K_GCOPY_HIST   bytes of train history in the val index (default 4000000)
  K_GCOPY_CAP    extension cap                          (default 8)
"""
import json
import os
import subprocess
import sys
import urllib.request
import zipfile

TAG = os.environ.get("K_TAG", "g4b900")
BUDGET = os.environ.get("K_BUDGET", "900")
ARM_B = os.environ.get("K_B", "32")
ARM_T = os.environ.get("K_T", "256")
VALW = os.environ.get("K_VALW", "160")
ARMS = os.environ.get(
    "K_ARMS",
    "tf-swa-c,"
    "iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3ev,"
    "iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3ev-s1,"
    "iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3g4,"
    "iecnn-n3-x5-p1-ln-decay-d128-w512-rr2-c-sc3g4-s1")
SEED = os.environ.get("K_SEED", "0")
MARK_S = os.environ.get("K_MARK_S", "30")
GEN = os.environ.get("K_GEN", "0")
GCOPY_HIST = os.environ.get("K_GCOPY_HIST", "4000000")
GCOPY_CAP = os.environ.get("K_GCOPY_CAP", "8")

N_TRAIN = 90_000_000
VAL_OFF = 90_000_000
N_VAL = 5_000_000

W = "/kaggle/working"          # publish ONLY results + ckpt here
REPO_DIR = "/tmp/iecnn"        # clone OUTSIDE the output dir: listing stays small
DATA = "/tmp/iecnn_data"
REPO = "https://github.com/Tolu23456/IECNN.git"


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def main() -> int:
    os.makedirs(W, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    if not os.path.isdir(REPO_DIR):
        sh(["git", "clone", "--depth", "1", REPO, REPO_DIR], check=True)
    os.chdir(REPO_DIR)
    sh(["git", "pull", "--ff-only", "origin", "main"], check=False)
    sh(["git", "log", "--oneline", "-1"])

    # Same three guards as scripts/mk_kernel.py (2026-12-09 post-mortem):
    # the checkout must contain the fix, the PUBLISHED dir must stay lean,
    # and the timed run is bounded in the driver, not only inside the arm.
    sys.path.insert(0, REPO_DIR)
    from scripts.preflight import preflight, run_bounded
    preflight(REPO_DIR, working=W, max_files=100)

    sh([sys.executable, "-c",
        "import torch; p=torch.cuda.get_device_properties(0); "
        "print('GPU', torch.cuda.get_device_name(0), p.total_memory//2**30, 'GiB', "
        "'torch', torch.__version__)"])

    tr_path = os.path.join(DATA, "enwik_train.txt")
    va_path = os.path.join(DATA, "enwik_val.txt")
    if not (os.path.exists(tr_path) and os.path.exists(va_path)):
        zpath = os.path.join(DATA, "enwik8.zip")
        if not os.path.exists(zpath):
            for url in ("http://mattmahoney.net/dc/enwik8.zip",
                        "https://mattmahoney.net/dc/enwik8.zip"):
                try:
                    urllib.request.urlretrieve(url, zpath)
                    break
                except Exception as e:                      # noqa: BLE001
                    print("download failed:", url, e, flush=True)
        with zipfile.ZipFile(zpath) as z:
            raw = z.read("enwik8")
        print("enwik8 bytes", len(raw), flush=True)
        if VAL_OFF + N_VAL > len(raw):
            raise SystemExit(f"split {VAL_OFF}+{N_VAL} exceeds {len(raw)}")
        with open(tr_path, "wb") as f:
            f.write(raw[:N_TRAIN])
        with open(va_path, "wb") as f:
            f.write(raw[VAL_OFF:VAL_OFF + N_VAL])

    n_val = os.path.getsize(va_path)
    stride = max(1, (n_val - 300) // (int(VALW) * int(ARM_T)))
    print(f"train={os.path.getsize(tr_path)} val={n_val} stride={stride} "
          f"mark={MARK_S}s gen={GEN}", flush=True)

    os.makedirs(os.path.join(W, "ckpt"), exist_ok=True)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": ".",
        "ARM_B": ARM_B,
        "ARM_T": ARM_T,
        "ARM_THREADS": "4",
        "ARM_TRAIN": tr_path,
        "ARM_VAL": va_path,
        "ARM_NTRAIN": str(N_TRAIN),
        "ARM_NVAL": str(N_VAL),
        "ARM_VALW": VALW,
        "ARM_VALSTRIDE": str(stride),
        "ARM_MARK_S": MARK_S,
        "ARM_GEN": GEN,
        "ARM_GEN_N": "240",
        "ARM_COMPILE": "0",
        "ARM_BREAK_SCAN": "1",
        "ARM_SEED": SEED,
        "ARM_SAVE": os.path.join(W, "ckpt"),
        # abort at the first heartbeat if the host is throttled
        "ARM_SLOW_GATE": "0.10",
        "ARM_TOKENS": "0",
        "ARM_HARD_S": "0",
        # GLOBAL copy index: built once by the DRY pass over the full 90 MB train
        # split, plus train history prepended to the val index so val positions
        # legitimately see train context.
        "ARM_GCOPY_HIST": GCOPY_HIST,
        "ARM_GCOPY_CAP": GCOPY_CAP,
    })

    names = ARMS.split(",")
    print("=== TAG", TAG, "arms", ARMS, "budget", BUDGET, "tokens 0", flush=True)

    dry_env = dict(env)
    dry_env["ARM_DRY"] = "1"
    dry_env["ARM_SLOW_GATE"] = "0"
    d = subprocess.run([sys.executable, "-u", "scripts/ab_small.py", "1", ARMS],
                       env=dry_env, cwd=REPO_DIR,
                       capture_output=True, text=True)
    print(d.stdout[-20000:], flush=True)
    print(d.stderr[-8000:], flush=True)
    ok_line = f"DRY {len(names)}/{len(names)} arms ok"
    if d.returncode != 0 or ok_line not in d.stdout:
        print("=== PREFLIGHT FAILED -- not starting the timed run", flush=True)
        with open(os.path.join(W, f"results_{TAG}.jsonl"), "w") as f:
            f.write(json.dumps({"tag": TAG, "arms": ARMS, "budget": BUDGET,
                                "exit": "preflight", "stdout": d.stdout[-4000:]})
                    + "\n")
        return 1

    # Bounded in the DRIVER: the 2026-12-09 anchor overran because only the
    # arm held a bound, and the arm that lacked one ran 11.8 h.
    hard = int(float(BUDGET)) * len(names) + 1200
    try:
        rc = run_bounded(
            [sys.executable, "-u", "scripts/ab_small.py", BUDGET, ARMS],
            hard, env=env)
    except SystemExit as e:
        print("=== TIMED RUN OVERRAN", e, flush=True)
        rc = 3

    out = os.path.join(W, f"results_{TAG}.jsonl")
    with open(out, "a") as f:
        f.write(json.dumps({"tag": TAG, "arms": ARMS, "budget": BUDGET,
                            "exit": rc}) + "\n")
    print("=== TIMED EXIT", rc, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
