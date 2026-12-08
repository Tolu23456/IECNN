"""Token-in / byte-out hybrid on a UBM vocabulary (flag-gated prototype).

The backbone is the SAME IECNN byte-level arm (`x5 rr2 3-dot lug`), but it is
fed *base* embeddings instead of byte embeddings and its regions are run with
the copy channel off (base ids would break the 3-byte cue).  A small byte-out
decoder turns each base position's hidden state into a distribution over the
bytes of the NEXT base, teacher-forced over that base's expansion; the copy
channel is re-attached at the BYTE level, so `suffix_copy` still sees raw
bytes and the 2-byte initiation gap is unchanged.

Nothing here changes the slope/lag/dynamic-query decisions: the new code is
`base_embed`, `base_out`, and the byte objective.  With no `--vocab` the
script refuses to run rather than silently training bytes.

Usage (CPU smoke on Kaggle or a torch box):
  python3 scripts/finetune_ts_bases.py --vocab UBM/vocab_v3.json \
      --train ts_train.txt --val ts_val.txt --smoke --steps 120
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.base_embed import CompositionalBaseEmbedding          # noqa: E402
from models.base_out import ByteOutDecoder, byte_loss             # noqa: E402
from models.iecnn import build_iecnn                             # noqa: E402
from scripts.arm_specs import iecnn as iecnn_cfg                  # noqa: E402
from scripts.measure_ubm_hybrid import encode_with_offsets       # noqa: E402
from UBM.tokenizer import UBM, normalize_text                     # noqa: E402

T_BASES = 256


def anchor_cfg(seq_len: int = T_BASES) -> dict:
    """The confirmed `sc3ev` backbone, with the copy channel moved to bytes."""
    cfg = iecnn_cfg("lug", True, n_passes=1, n_dots=3, d_s=96, d=128,
                    per_dot_logits=False, global_read=True, spans=(8,),
                    head_post=512, head_post_layers=5, read_ln=True,
                    head_ln=True, global_decay=True, reread=2,
                    suffix_copy=0)
    cfg["data"]["seq_len"] = seq_len
    return cfg


def encode_corpus(ubm: UBM, text: str):
    tokens, _skipped, _ids = encode_with_offsets(ubm, text)
    ids = [t[0] for t in tokens]
    offs = [t[1] for t in tokens] + [len(text.encode("utf-8"))]
    return ids, offs


def make_batch(ids, offs, raw: bytes, starts, t_bases: int, device):
    """Build padded base/target/raw tensors for a batch of base windows."""
    b = len(starts)
    x = torch.zeros(b, t_bases - 1, dtype=torch.long, device=device)
    y = torch.zeros(b, t_bases - 1, dtype=torch.long, device=device)
    for i, s in enumerate(starts):
        x[i] = torch.tensor(ids[s:s + t_bases - 1], dtype=torch.long)
        y[i] = torch.tensor(ids[s + 1:s + t_bases], dtype=torch.long)
    # the raw byte stream of the full window: input bases + targets
    spans = []
    for s in starts:
        spans.append(raw[offs[s]:offs[s + t_bases]])
    slen = max(len(v) for v in spans)
    copy_stream = torch.zeros(b, slen, dtype=torch.long, device=device)
    for i, v in enumerate(spans):
        copy_stream[i, :len(v)] = torch.tensor(list(v), dtype=torch.long)
    return x, y, copy_stream


class HybridLM(torch.nn.Module):
    def __init__(self, cfg, ubm, ckpt=None, decoder_copy: int = 3):
        super().__init__()
        self.cfg = cfg
        self.model = build_iecnn(cfg, 256)
        d = int(cfg["model"]["d"])
        self.base_embed = CompositionalBaseEmbedding(ubm, d)
        # the copy channel lives at BYTE level here; the backbone's own
        # suffix_copy is 0 because it would match on base ids.
        self.decoder = ByteOutDecoder(ubm, int(cfg["model"]["d_s"]),
                                      d_emb=d, suffix_copy=decoder_copy)
        if ckpt:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            missing, unexpected = self.model.load_state_dict(
                ck["state_dict"], strict=False)
            print("ckpt load: missing", len(missing),
                  "unexpected", len(unexpected), flush=True)

    def forward(self, x, y, copy_stream):
        rows = self.base_embed(x, self.model.embed.weight)
        out = self.model(x, rows=rows)
        h = out["region_outputs"][-1]["region_summary"]      # [B,T,d_s]
        return self.decoder(h, x, y, self.model.embed.weight, copy_stream)


def byte_anchor_cfg(seq_len: int) -> dict:
    """The deployed byte arm, with its copy channel on (same backbone)."""
    return iecnn_cfg("lug", True, n_passes=1, n_dots=3, d_s=96, d=128,
                     per_dot_logits=False, global_read=True, spans=(8,),
                     head_post=512, head_post_layers=5, read_ln=True,
                     head_ln=True, global_decay=True, reread=2,
                     suffix_copy=3, suffix_copy_slope=True,
                     suffix_copy_vote=3, seq_len=seq_len)


def run_byte_anchor(args, device) -> int:
    """Matched byte-level arm: same corpus, batch, steps and timing loop."""
    train = open(args.train, "rb").read()[:args.max_train_bytes]
    val = open(args.val, "rb").read()[:args.max_val_bytes]
    tr_text = train.decode("utf-8", "ignore")
    va_text = val.decode("utf-8", "ignore")
    tr = torch.frombuffer(bytearray(normalize_text(tr_text).encode()),
                          dtype=torch.uint8)
    va = torch.frombuffer(bytearray(normalize_text(va_text).encode()),
                          dtype=torch.uint8)
    T = args.tbytes
    model = build_iecnn(byte_anchor_cfg(T), 256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("ANCHOR device", device, "T", T, "params", n_params, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(123)
    n = tr.numel() - T - 1
    if n <= 0:
        print("corpus too small for this tbytes", flush=True)
        return 1
    t0 = time.time()
    # The hybrid arm stops on the wall-clock deadline, so the anchor must too:
    # `--steps` is a huge sentinel in the timed screen, and without this the
    # anchor arm ran until the session limit and wrote no summary.
    deadline = t0 + (args.minutes * 60 if args.minutes > 0 else 1e18)
    step = 0
    bytes_seen = 0
    while step < args.steps and time.time() < deadline:
        i = (torch.rand(args.batch, generator=g) * n).long()
        x = torch.stack([tr[j:j + T] for j in i]).to(device).long()
        y = torch.stack([tr[j + 1:j + 1 + T] for j in i]).to(device).long()
        logp = model(x)["final_log_probs"]
        loss = F.cross_entropy(logp.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        bytes_seen += y.numel()
        if step % 10 == 0 or step == 1:
            print(json.dumps({"anchor_step": step,
                              "s_step": round((time.time() - t0) / step, 4),
                              "loss_nats_byte": round(float(loss.detach()), 4),
                              "bytes_step": int(y.numel())}), flush=True)

    model.eval()
    with torch.no_grad():
        vi = (torch.rand(32, generator=g) * (va.numel() - T - 1)).long()
        x = torch.stack([va[j:j + T] for j in vi]).to(device).long()
        y = torch.stack([va[j + 1:j + 1 + T] for j in vi]).to(device).long()
        logp = model(x)["final_log_probs"]
        nll = F.cross_entropy(logp.reshape(-1, 256), y.reshape(-1),
                              reduction="sum")
        nb = int(y.numel())
        bits_byte = float(nll) / max(nb, 1) / math.log(2)
        chars = sum(len(bytes(row.tolist()).decode("utf-8", "ignore"))
                    for row in y)
        bits_char = float(nll) / max(chars, 1) / math.log(2)
    out = {"kind": "byte_anchor", "params": n_params, "steps": step,
           "tbytes": T,
           "s_per_step": round((time.time() - t0) / max(step, 1), 4),
           "bytes_per_step": round(bytes_seen / max(step, 1), 1),
           "chars_per_step": round(bytes_seen * chars
                                   / max(nb, 1) / max(step, 1), 1),
           "bits_per_byte": round(bits_byte, 4),
           "bits_per_char": round(bits_char, 4)}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "anchor_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("ANCHOR_DONE", json.dumps(out), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tbases", type=int, default=T_BASES)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-train-bytes", type=int, default=400_000)
    ap.add_argument("--max-val-bytes", type=int, default=80_000)
    ap.add_argument("--out", default="/tmp/opencode/bases")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--anchor", action="store_true")
    ap.add_argument("--tbytes", type=int, default=256)
    ap.add_argument("--decoder-copy", type=int, default=3)
    ap.add_argument("--save", default=None,
                    help="write the trained hybrid checkpoint here")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.anchor:
        return run_byte_anchor(args, device)
    if not args.vocab:
        ap.error("--vocab is required unless --anchor is set")
    ubm = UBM.load(args.vocab)
    train = open(args.train, "rb").read()[:args.max_train_bytes]
    val = open(args.val, "rb").read()[:args.max_val_bytes]
    tr_text = train.decode("utf-8", "ignore")
    va_text = val.decode("utf-8", "ignore")
    ids, offs = encode_corpus(ubm, tr_text)
    vids, voffs = encode_corpus(ubm, va_text)
    # offsets are byte positions in the NFC-normalised text, so the raw byte
    # stream the copy channel reads must be normalised too; otherwise a
    # combining sequence shifts every later offset.
    train_raw = normalize_text(tr_text).encode("utf-8")
    val_raw = normalize_text(va_text).encode("utf-8")
    print("device", device, "vocab", args.vocab, "V", len(ubm.bases),
          "train bases", len(ids), "val bases", len(vids), flush=True)

    cfg = anchor_cfg(args.tbases)
    model = HybridLM(cfg, ubm, args.ckpt or None,
                     decoder_copy=args.decoder_copy).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("params", n_params, "backbone",
          sum(p.numel() for p in model.model.parameters()),
          "decoder", sum(p.numel() for p in model.decoder.parameters()),
          "base_embed", sum(p.numel() for p in model.base_embed.parameters()),
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.01)
    g = torch.Generator().manual_seed(123)
    n = len(ids) - args.tbases - 2
    if n <= 0:
        print("corpus too small for this tbases", flush=True)
        return 1
    t0 = time.time()
    deadline = t0 + (args.minutes * 60 if args.minutes > 0 else 1e18)
    step = 0
    bytes_seen = 0
    while step < args.steps and time.time() < deadline:
        starts = (torch.rand(args.batch, generator=g) * n).long().tolist()
        x, y, cs = make_batch(ids, offs, train_raw, starts, args.tbases, device)
        log_p, mask, byte_ids = model(x, y, cs)
        nll, nb = byte_loss(log_p, byte_ids, mask)
        loss = nll / nb.clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        bytes_seen += int(nb)
        el = time.time()
        if step % 10 == 0 or step == 1:
            print(json.dumps({
                "step": step, "s_step": round((el - t0) / step, 4),
                "loss_nats_byte": round(float(loss.detach()), 4),
                "bytes_step": int(nb), "chars_step": int(nb)}), flush=True)

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        tmp = args.save + ".tmp"
        torch.save({"cfg": cfg, "kind": "iecnn-hybrid", "vocab": args.vocab,
                    "decoder_copy": args.decoder_copy,
                    "vocab_size": len(ubm.bases),
                    "row": {"steps": step, "data": args.train},
                    "state_dict": model.state_dict()}, tmp)
        os.replace(tmp, args.save)
        print("SAVED", args.save, flush=True)

    # held-out evaluation on base windows
    model.eval()
    with torch.no_grad():
        vis = (torch.rand(32, generator=g) * (len(vids) - args.tbases - 2)).long()
        vs = [int(i) for i in vis.tolist()]
        x, y, cs = make_batch(vids, voffs, val_raw, vs, args.tbases, device)
        log_p, mask, byte_ids = model(x, y, cs)
        nll, nb = byte_loss(log_p, byte_ids, mask)
        bits_byte = float(nll) / max(int(nb), 1) / math.log(2)
        nbytes = int(nb)
        chars = 0
        for i in range(len(vs)):
            tb = byte_ids[i][mask[i]].tolist()
            chars += len(bytes(tb).decode("utf-8", "ignore"))
        bits_char = float(nll) / max(chars, 1) / math.log(2)
    # ASCII corpus: bytes ~= chars.  Report both so a non-ASCII corpus cannot
    # silently inflate the "chars/step" headline.
    n_val_bytes = len(val_raw)
    n_val_chars = len(va_text)
    out = {"vocab": args.vocab, "vocab_size": len(ubm.bases),
           "params": n_params, "steps": step,
           "s_per_step": round((time.time() - t0) / max(step, 1), 4),
           "bytes_per_step": round(bytes_seen / max(step, 1), 1),
           "chars_per_step": round(bytes_seen * n_val_chars
                                   / max(n_val_bytes, 1)
                                   / max(step, 1), 1),
           "bytes_per_sample": round(nbytes / max(len(vs), 1), 1),
           "bits_per_byte": round(bits_byte, 4),
           "bits_per_char": round(bits_char, 4),
           "smoke": bool(args.smoke)}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bases_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
