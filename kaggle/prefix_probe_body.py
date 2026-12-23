# Diagnostic upper-bound probe: compare the matched Transformer's standard
# teacher-forced next-token scoring (AR) against a prefix-only, no-target-input
# version that scores K independent horizon predictions. This isolates how
# much of IECNN's gap is due to the non-autoregressive/factorised setup versus
# the IECNN architecture itself. Not a submitted model; no test data is read.
import glob, hashlib, json, os, random, shutil

KERNEL_START = time.time()
WORK = "/tmp/iecnn_work/enwik8_prefix_probe"
os.makedirs(WORK, exist_ok=True)
os.makedirs("/kaggle/working/results", exist_ok=True)

from iecnn.devices import resolve_device, synchronize  # noqa: E402
from iecnn.baseline import BaselineTransformer, TransformerConfig, count_parameters  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402
from iecnn.train import make_batch_tensor  # noqa: E402

DEVICE = resolve_device("cpu")
cands = []
for root in ("/kaggle/input",):
    for path in glob.glob(root + "/**/*", recursive=True):
        try:
            if os.path.isfile(path) and os.path.getsize(path) >= 99_000_000:
                cands.append((os.path.getsize(path), path))
        except OSError:
            pass
cands.sort(reverse=True)
if not cands:
    raise SystemExit("enwik8 raw file not found under /kaggle/input")
raw_path = cands[0][1]
run([
    sys.executable, "scripts/prepare_enwik8.py",
    "--input", raw_path, "--out-dir", WORK,
    "--ubm-train-bytes", "200000",
    "--max-compounds", "32", "--max-len", "6", "--min-occ", "3", "--mu", "2.0",
], check=True)


def _head(src, dst, n):
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read(n))


head_train = os.path.join(WORK, "probe_train.bin")
head_val = os.path.join(WORK, "probe_val.bin")
_head(os.path.join(WORK, "train.bin"), head_train, 10_000_000)
_head(os.path.join(WORK, "val.bin"), head_val, 500_000)
ubm = UBM.load(os.path.join(WORK, "ubm.json"))
V = ubm.vocab_size
train_tokens = torch.tensor(ubm.encode(open(head_train, "rb").read()), dtype=torch.long).to(DEVICE)
val_tokens = torch.tensor(ubm.encode(open(head_val, "rb").read()), dtype=torch.long).to(DEVICE)
W, K = 12, 4
context = W + K - 1
STEPS = 1000
BATCH = 32
EVAL_BLOCKS = 256
SEED = 0

# Same matched Transformer config as current diagnostics (matched to ~64k IECNN).
MODEL = dict(embed_dim=38, num_heads=2, num_layers=2, dim_feedforward=200,
             context_length=context, dropout=0.0, tie_embeddings=True, seed=SEED)
print("model", MODEL, "params", count_parameters(BaselineTransformer(
    TransformerConfig(vocab_size=V, **MODEL))), flush=True)

byte_lengths = torch.tensor([ubm.token_byte_length(i) for i in range(V)],
                            dtype=torch.long).to(DEVICE)


def eval_model(model, mode):
    import torch.nn.functional as F
    model.eval()
    starts = torch.arange(0, val_tokens.numel() - K + 1, K, device=DEVICE)[:EVAL_BLOCKS]
    total_nll = torch.zeros((), device=DEVICE)
    total_correct = torch.zeros((), dtype=torch.long, device=DEVICE)
    total_tokens = 0
    total_bytes = torch.zeros((), dtype=torch.long, device=DEVICE)
    total_per_spot = torch.zeros(K, device=DEVICE)
    with torch.no_grad():
        for i in range(0, starts.numel(), BATCH):
            bs = starts[i:i + BATCH]
            prefix, mask, tgt = make_batch_tensor(val_tokens, bs, W, K)
            if mode == "ar":
                ids = torch.cat([prefix, tgt[:, :-1]], dim=1)
                valid = torch.cat([mask, torch.ones((bs.numel(), K - 1), device=DEVICE)], dim=1)
            else:
                # Prefix-only: query positions after the prefix are PAD with zero mask.
                ids = torch.cat([prefix, torch.zeros((bs.numel(), K - 1), dtype=torch.long, device=DEVICE)], dim=1)
                valid = torch.cat([mask, torch.zeros((bs.numel(), K - 1), device=DEVICE)], dim=1)
            logits = model(ids, valid)[:, W - 1:W - 1 + K, :]
            nll = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction="none").reshape(tgt.shape)
            total_per_spot += nll.sum(dim=0)
            total_nll += nll.sum()
            total_correct += (logits.argmax(dim=-1) == tgt).sum()
            total_tokens += tgt.numel()
            total_bytes += byte_lengths[tgt].sum()
    model.train()
    return {
        "bpb": float(total_nll) / 0.6931471805599453 / max(1, int(total_bytes)),
        "bits_per_token": float(total_nll) / 0.6931471805599453 / max(1, total_tokens),
        "accuracy": float(total_correct) / max(1, total_tokens),
        "per_spot_nats": (total_per_spot / max(1, starts.numel())).tolist(),
        "per_spot_nll_sum": total_per_spot.tolist(),
        "blocks": int(starts.numel()),
    }


results = {}
for mode in ("prefix_indep",):
    random.seed(SEED)
    torch.manual_seed(SEED)
    model = BaselineTransformer(TransformerConfig(vocab_size=V, **MODEL)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: min(1.0, (s + 1) / warm))
    gen = torch.Generator().manual_seed(SEED)
    max_start = train_tokens.numel() - K + 1
    t0 = time.time()
    for step in range(1, STEPS + 1):
        starts = torch.randint(0, max_start, (BATCH,), generator=gen, device=DEVICE)
        prefix, mask, tgt = make_batch_tensor(train_tokens, starts, W, K)
        if mode == "ar":
            ids = torch.cat([prefix, tgt[:, :-1]], dim=1)
            valid = torch.cat([mask, torch.ones((BATCH, K - 1), device=DEVICE)], dim=1)
        else:
            ids = torch.cat([prefix, torch.zeros((BATCH, K - 1), dtype=torch.long, device=DEVICE)], dim=1)
            valid = torch.cat([mask, torch.zeros((BATCH, K - 1), device=DEVICE)], dim=1)
        logits = model(ids, valid)[:, W - 1:W - 1 + K, :]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 200 == 0 or step == STEPS:
            synchronize(DEVICE)
            print(f"{mode} step {step}/{STEPS} loss {float(loss.detach()) :.4f} "
                  f"{time.time()-t0:.1f}s", flush=True)
        if step in (500, 1000):
            m = eval_model(model, mode)
            print(f"{mode} eval step {step}: bpb {m['bpb']:.4f} "
                  f"bits/token {m['bits_per_token']:.4f} acc {m['accuracy']:.4f} "
                  f"per_spot_nats {[round(x,3) for x in m['per_spot_nats']]}", flush=True)
            results[f"{mode}_step{step}"] = m

# Also evaluate matched causal Transformer with true teacher-forced prefixes at
# the same schedule, trained identically, to eliminate any config drift.
for mode in ("ar",):
    random.seed(SEED)
    torch.manual_seed(SEED)
    model = BaselineTransformer(TransformerConfig(vocab_size=V, **MODEL)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: min(1.0, (s + 1) / 100))
    gen = torch.Generator().manual_seed(SEED)
    max_start = train_tokens.numel() - K + 1
    t0 = time.time()
    for step in range(1, STEPS + 1):
        starts = torch.randint(0, max_start, (BATCH,), generator=gen, device=DEVICE)
        prefix, mask, tgt = make_batch_tensor(train_tokens, starts, W, K)
        ids = torch.cat([prefix, tgt[:, :-1]], dim=1)
        valid = torch.cat([mask, torch.ones((BATCH, K - 1), device=DEVICE)], dim=1)
        logits = model(ids, valid)[:, W - 1:W - 1 + K, :]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 200 == 0 or step == STEPS:
            synchronize(DEVICE)
            print(f"{mode} step {step}/{STEPS} loss {float(loss.detach()):.4f} "
                  f"{time.time()-t0:.1f}s", flush=True)
        if step in (500, 1000):
            m = eval_model(model, mode)
            print(f"{mode} eval step {step}: bpb {m['bpb']:.4f} "
                  f"bits/token {m['bits_per_token']:.4f} acc {m['accuracy']:.4f} "
                  f"per_spot_nats {[round(x,3) for x in m['per_spot_nats']]}", flush=True)
            results[f"{mode}_step{step}"] = m

summary = {"dataset": "enwik8", "steps": STEPS, "batch": BATCH, "model": MODEL,
           "results": results, "total_sec": time.time() - KERNEL_START}
json.dump(summary, open("/kaggle/working/results/prefix_probe_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2), flush=True)
print("PREFIX_PROBE_DONE", flush=True)
