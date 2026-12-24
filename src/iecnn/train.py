#!/usr/bin/env python3
"""Train/evaluate IECNN v0 on a UBM-encoded byte corpus (PyTorch required).

Example (tiny smoke):
    python3 -m iecnn.train --config configs/v0_tiny.json \
        --ubm ubm.json --train train.bin --val val.bin \
        --steps 20 --out runs/tiny.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .devices import (
    clip_grad_norm,
    cpu_state_dict,
    ensure_device,
    is_xla,
    load_state_dict_from_cpu,
    make_generator,
    optimizer_step,
    random_starts,
    resolve_device,
    synchronize,
)
from .generation import sample_and_save
from .losses import (
    LossWeights,
    block_argmax,
    block_logprob,
    block_spot_logprob,
    iecnn_loss,
    skill_quality,
)
from .specialisation import summarise_dot_specialisation
from .torch_model import IECNN, IECNNConfig
from .ubm import PAD_ID, UBM

LOG2 = math.log(2.0)


def make_batch(
    tokens: Sequence[int],
    starts: Sequence[int],
    window: int,
    block: int,
    pad: int = PAD_ID,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build prefix_ids [B,W], prefix_mask [B,W], targets [B,K] (CPU lists)."""
    B = len(starts)
    prefix = torch.full((B, window), pad, dtype=torch.long)
    mask = torch.zeros((B, window), dtype=torch.float32)
    targets = torch.zeros((B, block), dtype=torch.long)
    n = len(tokens)
    for b, start in enumerate(starts):
        if start + block > n:
            raise ValueError("block extends past token stream")
        targets[b] = torch.tensor(tokens[start : start + block], dtype=torch.long)
        pre = tokens[max(0, start - window) : start]
        if pre:
            p = torch.tensor(pre, dtype=torch.long)
            prefix[b, window - len(pre) :] = p
            mask[b, window - len(pre) :] = 1.0
    return prefix, mask, targets


def make_batch_tensor(
    tokens: torch.Tensor,
    starts: torch.Tensor,
    window: int,
    block: int,
    pad: int = PAD_ID,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized on-device batch builder (tokens [T], starts [B] LongTensor)."""
    if tokens.dim() != 1 or starts.dim() != 1:
        raise ValueError("tokens and starts must be 1-D tensors")
    device = tokens.device
    B = starts.numel()
    if B == 0:
        empty_l = torch.empty((0, window), dtype=torch.long, device=device)
        return empty_l, torch.empty((0, window), dtype=torch.float32, device=device), \
            torch.empty((0, block), dtype=torch.long, device=device)
    pre_offsets = torch.arange(-window, 0, device=device)
    pre_pos = starts[:, None] + pre_offsets[None, :]
    valid = (pre_pos >= 0) & (pre_pos < tokens.numel())
    pre_idx = pre_pos.clamp(min=0, max=max(0, tokens.numel() - 1))
    prefix = torch.where(valid, tokens[pre_idx], torch.full_like(pre_idx, pad))
    mask = valid.to(torch.float32)
    tgt_offsets = torch.arange(0, block, device=device)
    tgt_idx = starts[:, None] + tgt_offsets[None, :]
    targets = tokens[tgt_idx]
    return prefix, mask, targets


@torch.no_grad()
def evaluate(
    model: IECNN,
    tokens: Sequence[int] | torch.Tensor,
    ubm: UBM,
    cfg: IECNNConfig,
    *,
    batch_size: int = 8,
    max_blocks: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    model.eval()
    device = ensure_device(device)
    if not isinstance(tokens, torch.Tensor):
        tokens = torch.tensor(list(tokens), dtype=torch.long)
    tokens = tokens.to(device=device, dtype=torch.long)
    n = int(tokens.numel())
    if n <= cfg.block_size:
        raise ValueError("validation stream shorter than one block")
    starts = torch.arange(0, n - cfg.block_size + 1, cfg.block_size).to(device)
    if max_blocks is not None:
        starts = starts[:max_blocks]
    byte_lengths = torch.tensor(
        [ubm.token_byte_length(i) for i in range(ubm.vocab_size)],
        dtype=torch.long,
    ).to(device)
    total_nll = torch.zeros((), device=device)
    total_unary_nll = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total_tokens = 0
    total_bytes = torch.zeros((), device=device, dtype=torch.long)
    spot_nll = torch.zeros(cfg.block_size, device=device)
    spot_unary_nll = torch.zeros(cfg.block_size, device=device)
    spot_bytes = torch.zeros(cfg.block_size, device=device, dtype=torch.long)
    settled_count = torch.zeros((), device=device, dtype=torch.long)
    rounds_sum = torch.zeros((), device=device)
    belief_entropy_sum = torch.zeros((), device=device)
    belief_maxprob_sum = torch.zeros((), device=device)
    belief_entropy_spot = torch.zeros(cfg.block_size, device=device)
    N = cfg.num_dots
    claim_counts = torch.zeros(N, device=device)
    claim_correct = torch.zeros(N, device=device)
    claim_calib = torch.zeros(N, device=device)
    claim_counts_spot = torch.zeros((N, cfg.block_size), device=device)
    claim_correct_spot = torch.zeros((N, cfg.block_size), device=device)
    claim_calib_spot = torch.zeros((N, cfg.block_size), device=device)
    n_starts = int(starts.numel())
    for i in range(0, n_starts, batch_size):
        batch_starts = starts[i : i + batch_size]
        prefix, mask, targets_dev = make_batch_tensor(
            tokens, batch_starts, cfg.prefix_window, cfg.block_size
        )
        out = model(prefix, mask)
        final_beliefs = out["final_beliefs"]
        spot_logp = block_spot_logprob(out, targets_dev)  # [B,K]
        unary_logp_true = torch.log(
            final_beliefs.gather(-1, targets_dev.unsqueeze(-1))
            .squeeze(-1).clamp_min(1e-12)
        )  # [B,K]
        total_nll += (-spot_logp).sum()
        total_unary_nll += (-unary_logp_true).sum()
        spot_nll += (-spot_logp).sum(dim=0)
        spot_unary_nll += (-unary_logp_true).sum(dim=0)
        p_eval = final_beliefs.clamp_min(1e-12)
        p_ent = -(p_eval * p_eval.log()).sum(dim=-1)  # [B,K] nats
        belief_entropy_sum += p_ent.sum()
        belief_maxprob_sum += p_eval.max(dim=-1).values.sum()
        belief_entropy_spot += p_ent.sum(dim=0)
        byte_lens = byte_lengths[targets_dev]  # [B,K]
        spot_bytes += byte_lens.sum(dim=0)
        pred = block_argmax(out)
        total_correct += (pred == targets_dev).sum()
        total_tokens += int(targets_dev.numel())
        settled_count += out["settled"].sum()
        if out["histories"]:
            active = torch.stack([h["unresolved"].any(dim=1) for h in out["histories"]], dim=1)
            rounds_sum += active.sum()
        B = int(batch_starts.numel())
        for h in out["histories"]:
            q = h["q"]                 # [B,N,K,V]
            write = h["write_mask"]    # [B,N,K]
            conf = h["conf"]           # [B,N,K]
            tgt_expand = targets_dev.view(B, 1, cfg.block_size, 1).expand(B, N, cfg.block_size, 1)
            q_true = q.gather(-1, tgt_expand).squeeze(-1)  # [B,N,K]
            q_pred = q.argmax(dim=-1)
            correct = (q_pred == targets_dev.view(B, 1, cfg.block_size)).to(q.dtype)
            quality = skill_quality(
                -torch.log(q_true.clamp_min(1e-12)), cfg.vocab_size
            ).detach()
            claim_counts += write.sum(dim=(0, 2))
            claim_correct += (write * correct).sum(dim=(0, 2))
            claim_calib += (write * (conf - quality) ** 2).sum(dim=(0, 2))
            claim_counts_spot += write.sum(dim=0)
            claim_correct_spot += (write * correct).sum(dim=0)
            claim_calib_spot += (write * (conf - quality) ** 2).sum(dim=0)
        total_bytes += byte_lengths[targets_dev].sum()
        if is_xla(device):
            # Execute each eval batch before extending the XLA graph further.
            synchronize(device)
    synchronize(device)
    model.train()
    nll_f = float(total_nll)
    unary_nll_f = float(total_unary_nll)
    bytes_f = int(total_bytes)
    bpb = nll_f / LOG2 / max(1, bytes_f)
    blocks = max(1, n_starts)
    blocks_t = float(blocks)
    counts_safe = claim_counts.clamp_min(1.0)
    spot_count = max(1, total_tokens // max(1, cfg.block_size))
    spot_nll_f = spot_nll.to(torch.float64).cpu() / spot_count
    spot_unary_f = spot_unary_nll.to(torch.float64).cpu() / spot_count
    spot_bytes_f = spot_bytes.clamp_min(1).to(torch.float64).cpu()
    spot_bpb = (spot_nll.to(torch.float64).cpu() / LOG2 / spot_bytes_f).tolist()
    spot_unary_bpb = (
        spot_unary_nll.to(torch.float64).cpu() / LOG2 / spot_bytes_f
    ).tolist()
    belief_entropy_f = float(belief_entropy_sum) / max(1, total_tokens)
    belief_maxprob_f = float(belief_maxprob_sum) / max(1, total_tokens)
    belief_entropy_spot_f = (
        belief_entropy_spot.to(torch.float64).cpu() / max(1, spot_count)
    ).tolist()
    spot_counts_list = claim_counts_spot.to(torch.float64).cpu().tolist()
    spot_correct_list = claim_correct_spot.to(torch.float64).cpu().tolist()
    spot_calib_list = claim_calib_spot.to(torch.float64).cpu().tolist()
    dot_specialisation = summarise_dot_specialisation(
        spot_counts_list, spot_correct_list, spot_calib_list
    )
    return {
        "bpb": bpb,
        "unary_bpb": unary_nll_f / LOG2 / max(1, bytes_f),
        "bits_per_token": nll_f / LOG2 / max(1, total_tokens),
        "unary_bits_per_token": unary_nll_f / LOG2 / max(1, total_tokens),
        "accuracy": float(total_correct) / max(1, total_tokens),
        "settle_rate": float(settled_count) / max(1, total_tokens),
        "mean_rounds": float(rounds_sum) / blocks,
        "claims_per_block_per_dot": (claim_counts / blocks_t).tolist(),
        "claim_accuracy_by_dot": (claim_correct / counts_safe).tolist(),
        "claim_calibration_mse_by_dot": (claim_calib / counts_safe).tolist(),
        "claims_per_block_by_dot_spot": [
            [c / blocks_t for c in row] for row in spot_counts_list
        ],
        "dot_spot_claim_accuracy": dot_specialisation[
            "dot_spot_claim_accuracy"
        ],
        "dot_spot_claim_calibration_mse": dot_specialisation[
            "dot_spot_claim_calibration_mse"
        ],
        "dot_specialisation": dot_specialisation,
        "per_spot_nll": spot_nll_f.tolist(),
        "per_spot_unary_nll": spot_unary_f.tolist(),
        "per_spot_bpb": spot_bpb,
        "per_spot_unary_bpb": spot_unary_bpb,
        "mean_belief_entropy": belief_entropy_f,
        "mean_belief_maxprob": belief_maxprob_f,
        "per_spot_belief_entropy": belief_entropy_spot_f,
        "uniform_entropy": math.log(max(2, cfg.vocab_size)),
        "blocks": n_starts,
        "bytes": bytes_f,
    }


def _model_config_from_dict(raw: dict[str, Any], vocab_size: int) -> IECNNConfig:
    d = dict(raw)
    d["vocab_size"] = vocab_size
    return IECNNConfig(**d)


def train(args: argparse.Namespace) -> None:
    cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ubm = UBM.load(args.ubm)
    train_bytes = Path(args.train).read_bytes()
    val_bytes = Path(args.val).read_bytes()
    if args.max_train_bytes:
        train_bytes = train_bytes[: args.max_train_bytes]
    train_tokens = ubm.encode(train_bytes)
    val_tokens = ubm.encode(val_bytes)
    cfg = _model_config_from_dict(cfg_raw.get("model", {}), ubm.vocab_size)
    loss_cfg = LossWeights(**cfg_raw.get("loss", {}))
    tr = cfg_raw.get("train", {})
    compile_requested = bool(tr.get("compile", False)) or bool(
        getattr(args, "compile", False)
    )
    compile_mode = str(
        tr.get("compile_mode", "") or getattr(args, "compile_mode", "") or ""
    )
    compile_fullgraph = bool(tr.get("compile_fullgraph", False)) or bool(
        getattr(args, "compile_fullgraph", False)
    )
    steps = args.steps if args.steps is not None else int(tr.get("steps", 100))
    batch_size = args.batch_size if args.batch_size is not None else int(tr.get("batch_size", 8))
    lr = args.lr if args.lr is not None else float(tr.get("lr", 1e-3))
    warmup = int(tr.get("warmup", min(20, max(1, steps // 10))))
    log_every = int(tr.get("log_every", max(1, steps // 10)))
    eval_every = int(tr.get("eval_every", max(1, steps // 2)))
    eval_blocks = int(tr.get("eval_blocks", 64))
    seed = args.seed if args.seed is not None else int(tr.get("seed", 0))
    max_seconds = (
        args.max_seconds if args.max_seconds is not None
        else tr.get("max_seconds", None)
    )
    if max_seconds is not None:
        max_seconds = float(max_seconds)
        if max_seconds <= 0:
            raise SystemExit("max_seconds must be > 0")
    if len(train_tokens) <= cfg.block_size:
        raise SystemExit("training stream shorter than one block")

    random.seed(seed)
    torch.manual_seed(seed)
    device = resolve_device(args.device)
    train_tokens_t = torch.tensor(train_tokens, dtype=torch.long).to(device)
    val_tokens_t = torch.tensor(val_tokens, dtype=torch.long).to(device)
    n_train_tokens = int(train_tokens_t.numel())
    max_start = n_train_tokens - cfg.block_size + 1
    model = IECNN(cfg).to(device)
    opt = AdamW(model.parameters(), lr=lr)
    warm = max(1, warmup)

    def _train_objective(
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        targets_dev: torch.Tensor,
    ):
        out = model(prefix_ids, prefix_mask)
        return iecnn_loss(out, targets_dev, loss_cfg)

    train_objective = _train_objective
    compile_model = compile_requested and device.type in ("cuda", "cpu")
    compile_warmup_sec = 0.0
    if compile_requested and not compile_model:
        print(f"torch.compile unsupported on device {device}; using eager", flush=True)
    if compile_model:
        try:
            compile_kwargs: dict[str, Any] = {"dynamic": False}
            if compile_mode:
                compile_kwargs["mode"] = compile_mode
            if compile_fullgraph:
                compile_kwargs["fullgraph"] = True
            train_objective = torch.compile(_train_objective, **compile_kwargs)
            t_comp = time.time()
            # Compile forward+backward once without changing weights/RNG so
            # compilation time is reported separately from training time.
            dummy_prefix = torch.zeros(
                (batch_size, cfg.prefix_window), dtype=torch.long, device=device
            )
            dummy_mask = torch.ones(
                (batch_size, cfg.prefix_window), dtype=torch.float32, device=device
            )
            dummy_targets = torch.zeros(
                (batch_size, cfg.block_size), dtype=torch.long, device=device
            )
            warm_loss, _ = train_objective(dummy_prefix, dummy_mask, dummy_targets)
            warm_loss.backward()
            opt.zero_grad(set_to_none=True)
            synchronize(device)
            compile_warmup_sec = time.time() - t_comp
            print(
                f"torch.compile enabled (dynamic=False mode={compile_mode or 'default'} "
                f"fullgraph={compile_fullgraph}) warmup "
                f"{compile_warmup_sec:.2f}s",
                flush=True,
            )
        except Exception as exc:  # pragma: no cover - backend dependent
            print(f"torch.compile failed ({exc}); using eager", flush=True)
            train_objective = _train_objective
            compile_model = False
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def lr_lambda(step: int) -> float:
        return min(1.0, (step + 1) / warm)

    sched = LambdaLR(opt, lr_lambda)
    start_gen = make_generator(device, int(seed))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = out_path.with_suffix(".best.pt")
    record_path = out_path.with_suffix(".metrics.json")
    best_bpb = float("inf")
    best_metrics: dict[str, Any] | None = None
    best_step: int | None = None
    best_state: dict[str, torch.Tensor] | None = None
    last_metrics: dict[str, Any] | None = None
    eval_history: list[dict[str, Any]] = []
    t0 = time.time()
    params = sum(p.numel() for p in model.parameters())
    steps_completed = 0
    stop_reason = "steps"

    for step in range(1, steps + 1):
        starts = random_starts(max_start, batch_size, device, start_gen)
        prefix, mask, targets = make_batch_tensor(
            train_tokens_t, starts, cfg.prefix_window, cfg.block_size
        )
        loss, parts = train_objective(prefix, mask, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm(model, 1.0, device)
        optimizer_step(opt, device)
        sched.step()
        steps_completed = step
        if step == 1 or step % log_every == 0 or step == steps:
            synchronize(device)
            dt = time.time() - t0
            parts_f = {k: float(v.detach().cpu()) for k, v in parts.items()}
            print(
                f"step {step}/{steps} loss {parts_f['total']:.4f} "
                f"(block {parts_f['block']:.4f} claim {parts_f['claim']:.4f} "
                f"conf {parts_f['conf']:.4f} bid {parts_f['bid']:.4f} "
                f"cost {parts_f['cost']:.2f} aux {parts_f.get('aux', 0.0):.4f}) "
                f"{dt / step:.4f}s/step {step / max(dt, 1e-9):.1f}steps/s "
                f"device {device} params {params}",
                flush=True,
            )
        if max_seconds is not None and step % 10 == 0:
            synchronize(device)
        over_budget = max_seconds is not None and (time.time() - t0) >= max_seconds
        is_final = step == steps or over_budget
        if step % eval_every == 0 or is_final:
            metrics = evaluate(model, val_tokens_t, ubm, cfg, batch_size=batch_size,
                               max_blocks=eval_blocks, device=device)
            eval_elapsed = time.time() - t0
            last_metrics = metrics
            print(f"eval step {step}: bpb {metrics['bpb']:.4f} "
                  f"unary_bpb {metrics['unary_bpb']:.4f} "
                  f"bits/token {metrics['bits_per_token']:.4f} acc {metrics['accuracy']:.3f} "
                  f"settle {metrics['settle_rate']:.3f} blocks {metrics['blocks']} "
                  f"spot_nll {[round(x, 3) for x in metrics['per_spot_nll']]} "
                  f"unary_nll {[round(x, 3) for x in metrics['per_spot_unary_nll']]}",
                  flush=True)
            state_cpu = cpu_state_dict(model)
            ckpt = {
                "step": step, "model_config": cfg_raw.get("model", {}),
                "vocab_size": ubm.vocab_size, "state_dict": state_cpu,
                "metrics": metrics, "seed": seed,
                "ubm_fingerprint": ubm.training_fingerprint,
            }
            torch.save(ckpt, out_path)
            if metrics["bpb"] < best_bpb:
                best_bpb = metrics["bpb"]
                best_metrics = metrics
                best_step = step
                best_state = {k: v.clone() for k, v in state_cpu.items()}
                torch.save(ckpt, best_path)
            eval_history.append({
                "step": step,
                "elapsed_sec": eval_elapsed,
                "bpb": metrics["bpb"],
                "best_bpb": best_bpb,
                "best_step": best_step,
            })
        if is_final:
            stop_reason = "steps" if step == steps else "time_limit"
            if stop_reason == "time_limit":
                print(f"stopped at step {step} due to max_seconds={max_seconds}", flush=True)
            break

    train_elapsed = time.time() - t0
    if best_state is not None:
        load_state_dict_from_cpu(model, best_state, device)
    synchronize(device)
    samples_path = sample_and_save(
        model, ubm, cfg_raw, out_path.with_suffix(".samples.json"),
        kind="iecnn",
        prompts_override=args.prompt,
        max_new_tokens_override=args.max_new_tokens,
        temperatures_override=args.temperatures,
        extra_meta={
            "best_step": best_step, "seed": seed,
            "model_config": cfg_raw.get("model", {}),
            "ubm_fingerprint": ubm.training_fingerprint,
        },
    )
    record = {
        "config_path": str(args.config),
        "model_config": cfg_raw.get("model", {}),
        "loss_config": cfg_raw.get("loss", {}),
        "train_config": {
            "steps": steps, "steps_completed": steps_completed,
            "stop_reason": stop_reason, "max_seconds": max_seconds,
            "batch_size": batch_size, "lr": lr,
            "warmup": warmup, "seed": seed, "device": str(device),
            "device_type": device.type,
            "eval_every": eval_every, "eval_blocks": eval_blocks,
            "compile": compile_model,
            "compile_requested": compile_requested,
            "compile_mode": compile_mode,
            "compile_fullgraph": compile_fullgraph,
            "compile_warmup_sec": compile_warmup_sec,
        },
        "vocab_size": ubm.vocab_size,
        "ubm_fingerprint": ubm.training_fingerprint,
        "params": params,
        "best_bpb": best_bpb,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "last_metrics": last_metrics,
        "eval_history": eval_history,
        "train_elapsed_sec": train_elapsed,
        "steps_per_sec": steps_completed / max(train_elapsed, 1e-9),
        "compile_warmup_sec": compile_warmup_sec,
        "elapsed_sec": time.time() - t0,
        "checkpoint": str(out_path),
        "best_checkpoint": str(best_path),
        "samples_path": str(samples_path) if samples_path is not None else None,
    }
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"saved {out_path}, {best_path}, {record_path} (best bpb {best_bpb:.4f})",
          flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--ubm", required=True, help="UBM JSON artifact")
    p.add_argument("--train", required=True, help="training bytes")
    p.add_argument("--val", required=True, help="validation bytes")
    p.add_argument("--out", default="runs/v0_tiny.pt")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max-train-bytes", type=int, default=None,
                   help="optional byte cap for smoke runs")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="wall-clock training cap; stops early and saves best weights")
    p.add_argument("--compile", action="store_true", default=False,
                   help="wrap the model+loss training objective in torch.compile")
    p.add_argument("--compile-mode", default="",
                   help="optional torch.compile mode (default/reduce-overhead/max-autotune)")
    p.add_argument("--compile-fullgraph", action="store_true", default=False,
                   help="require torch.compile fullgraph capture (no graph breaks)")
    p.add_argument("--prompt", action="append", default=None,
                   help="prompt text for post-training samples (repeatable; overrides config)")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperatures", default=None,
                   help="comma-separated sampling temperatures, e.g. 0,0.7")
    return p


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
