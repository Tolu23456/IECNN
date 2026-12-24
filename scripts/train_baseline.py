#!/usr/bin/env python3
"""Train/evaluate the matched causal Transformer anchor on the same UBM blocks.

Target block targets are scored with standard teacher forcing: the model input
is ``[prefix_W, targets[:K-1]]`` and the last K logits predict all K targets.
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
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.baseline import BaselineTransformer, TransformerConfig, count_parameters  # noqa: E402
from iecnn.devices import (  # noqa: E402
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
from iecnn.generation import sample_and_save  # noqa: E402
from iecnn.train import make_batch, make_batch_tensor  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402

LOG2 = math.log(2.0)


def baseline_inputs(
    prefix: torch.Tensor,
    prefix_mask: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, W = prefix.shape
    K = targets.shape[1]
    if K == 1:
        return prefix, prefix_mask
    ids = torch.cat([prefix, targets[:, :-1]], dim=1)
    valid = torch.cat(
        [prefix_mask, torch.ones((B, K - 1), dtype=prefix_mask.dtype, device=prefix_mask.device)],
        dim=1,
    )
    return ids, valid


@torch.no_grad()
def evaluate_baseline(
    model: BaselineTransformer,
    tokens: Sequence[int] | torch.Tensor,
    ubm: UBM,
    window: int,
    block: int,
    *,
    batch_size: int = 8,
    max_blocks: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    model.eval()
    device = ensure_device(device)
    if not isinstance(tokens, torch.Tensor):
        tokens = torch.tensor(list(tokens), dtype=torch.long)
    tokens = tokens.to(device=device, dtype=torch.long)
    n = int(tokens.numel())
    starts = torch.arange(0, n - block + 1, block).to(device)
    if max_blocks is not None:
        starts = starts[:max_blocks]
    byte_lengths = torch.tensor(
        [ubm.token_byte_length(i) for i in range(ubm.vocab_size)],
        dtype=torch.long,
    ).to(device)
    total_nll = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device, dtype=torch.long)
    total_tokens = 0
    total_bytes = torch.zeros((), device=device, dtype=torch.long)
    spot_nll = torch.zeros(block, device=device)
    spot_correct = torch.zeros(block, device=device, dtype=torch.long)
    spot_bytes = torch.zeros(block, device=device, dtype=torch.long)
    n_starts = int(starts.numel())
    for i in range(0, n_starts, batch_size):
        bs = starts[i : i + batch_size]
        prefix, mask, tgt = make_batch_tensor(tokens, bs, window, block)
        ids, valid = baseline_inputs(prefix, mask, tgt)
        logits = model(ids, valid)[:, window - 1 :, :]
        flat_nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
        ).reshape(tgt.shape)
        total_nll += flat_nll.sum()
        spot_nll += flat_nll.sum(dim=0)
        correct = logits.argmax(dim=-1) == tgt
        total_correct += correct.sum()
        spot_correct += correct.sum(dim=0)
        tgt_bytes = byte_lengths[tgt]
        total_bytes += tgt_bytes.sum()
        spot_bytes += tgt_bytes.sum(dim=0)
        total_tokens += int(tgt.numel())
        if is_xla(device):
            synchronize(device)
    synchronize(device)
    model.train()
    nll_f = float(total_nll)
    bytes_f = int(total_bytes)
    spot_count = max(1, total_tokens // max(1, block))
    spot_nll_cpu = spot_nll.to(torch.float64).cpu()
    spot_bytes_cpu = spot_bytes.clamp_min(1).to(torch.float64).cpu()
    return {
        "bpb": nll_f / LOG2 / max(1, bytes_f),
        "bits_per_token": nll_f / LOG2 / max(1, total_tokens),
        "accuracy": float(total_correct) / max(1, total_tokens),
        "per_spot_nll": (spot_nll_cpu / spot_count).tolist(),
        "per_spot_bpb": (spot_nll_cpu / LOG2 / spot_bytes_cpu).tolist(),
        "per_spot_accuracy": (
            spot_correct.to(torch.float64).cpu() / spot_count
        ).tolist(),
        "blocks": n_starts,
        "bytes": bytes_f,
    }


def train(args: argparse.Namespace) -> None:
    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    ubm = UBM.load(args.ubm)
    train_bytes = Path(args.train).read_bytes()
    val_bytes = Path(args.val).read_bytes()
    if args.max_train_bytes:
        train_bytes = train_bytes[: args.max_train_bytes]
    train_tokens = ubm.encode(train_bytes)
    val_tokens = ubm.encode(val_bytes)
    tr = raw.get("train", {})
    window = int(tr.get("prefix_window", 12))
    block = int(tr.get("block_size", 4))
    if len(train_tokens) <= block:
        raise SystemExit("training stream shorter than one block")
    mcfg = dict(raw.get("model", {}))
    arch = str(mcfg.pop("arch", "transformer")).strip().lower()
    mcfg["vocab_size"] = ubm.vocab_size
    if "context_length" not in mcfg:
        mcfg["context_length"] = window + block - 1
    if int(mcfg["context_length"]) < window + block - 1:
        raise SystemExit("model.context_length must be >= prefix_window + block_size - 1")
    if arch != "transformer":
        raise SystemExit(f"unknown model.arch {arch!r}")
    cfg = TransformerConfig(**mcfg)
    steps = args.steps if args.steps is not None else int(tr.get("steps", 100))
    batch_size = args.batch_size if args.batch_size is not None else int(tr.get("batch_size", 8))
    lr = args.lr if args.lr is not None else float(tr.get("lr", 1e-3))
    warmup = int(tr.get("warmup", min(20, max(1, steps // 10))))
    log_every = int(tr.get("log_every", max(1, steps // 10)))
    eval_every = int(tr.get("eval_every", max(1, steps // 2)))
    eval_blocks = int(tr.get("eval_blocks", 64))
    schedule = str(tr.get("schedule", "constant")).strip().lower()
    if schedule not in ("constant", "cosine"):
        raise SystemExit(f"unknown train.schedule {schedule!r}")
    min_lr_ratio = float(tr.get("min_lr_ratio", 0.0))
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise SystemExit("train.min_lr_ratio must be in [0,1]")
    weight_decay = float(tr.get("weight_decay", 0.01))
    seed = args.seed if args.seed is not None else int(tr.get("seed", 0))
    max_seconds = (
        args.max_seconds if args.max_seconds is not None
        else tr.get("max_seconds", None)
    )
    if max_seconds is not None:
        max_seconds = float(max_seconds)
        if max_seconds <= 0:
            raise SystemExit("max_seconds must be > 0")
    random.seed(seed)
    torch.manual_seed(seed)
    device = resolve_device(args.device)
    train_tokens_t = torch.tensor(train_tokens, dtype=torch.long).to(device)
    val_tokens_t = torch.tensor(val_tokens, dtype=torch.long).to(device)
    n_train_tokens = int(train_tokens_t.numel())
    max_start = n_train_tokens - block + 1
    model = BaselineTransformer(cfg).to(device)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warm = max(1, warmup)
    decay_steps = max(1, steps - warm)

    def lr_lambda(step_idx: int) -> float:
        if step_idx + 1 <= warm:
            return float(step_idx + 1) / float(warm)
        if schedule == "cosine":
            prog = min(1.0, float(step_idx + 1 - warm) / float(decay_steps))
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
                1.0 + math.cos(math.pi * prog)
            )
        return 1.0

    sched = LambdaLR(opt, lr_lambda=lr_lambda)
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
    compile_requested = bool(tr.get("compile", False)) or bool(
        getattr(args, "compile", False)
    )
    compile_mode = str(
        tr.get("compile_mode", "") or getattr(args, "compile_mode", "") or ""
    )
    compile_fullgraph = bool(tr.get("compile_fullgraph", False)) or bool(
        getattr(args, "compile_fullgraph", False)
    )

    def _train_objective(
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        targets_dev: torch.Tensor,
    ) -> torch.Tensor:
        ids, valid = baseline_inputs(prefix_ids, prefix_mask, targets_dev)
        logits = model(ids, valid)[:, window - 1 :, :]
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets_dev.reshape(-1)
        )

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
            dummy_prefix = torch.zeros(
                (batch_size, window), dtype=torch.long, device=device
            )
            dummy_mask = torch.ones(
                (batch_size, window), dtype=torch.float32, device=device
            )
            dummy_targets = torch.zeros(
                (batch_size, block), dtype=torch.long, device=device
            )
            warm_loss = train_objective(dummy_prefix, dummy_mask, dummy_targets)
            warm_loss.backward()
            opt.zero_grad(set_to_none=True)
            synchronize(device)
            compile_warmup_sec = time.time() - t_comp
            print(
                f"torch.compile enabled (dynamic=False mode={compile_mode or 'default'} "
                f"fullgraph={compile_fullgraph}) warmup {compile_warmup_sec:.2f}s",
                flush=True,
            )
        except Exception as exc:  # pragma: no cover - backend dependent
            print(f"torch.compile failed ({exc}); using eager", flush=True)
            train_objective = _train_objective
            compile_model = False
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    t0 = time.time()
    params = count_parameters(model)
    steps_completed = 0
    stop_reason = "steps"

    for step in range(1, steps + 1):
        starts = random_starts(max_start, batch_size, device, start_gen)
        prefix, mask, targets = make_batch_tensor(tokens=train_tokens_t, starts=starts,
                                                  window=window, block=block)
        loss = train_objective(prefix, mask, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm(model, 1.0, device)
        optimizer_step(opt, device)
        sched.step()
        steps_completed = step
        if step == 1 or step % log_every == 0 or step == steps:
            synchronize(device)
            dt = time.time() - t0
            print(f"step {step}/{steps} loss {float(loss.detach().cpu()):.4f} "
                  f"{dt / step:.4f}s/step {step / max(dt, 1e-9):.1f}steps/s "
                  f"device {device} params {params}", flush=True)
        if max_seconds is not None and step % 10 == 0:
            synchronize(device)
        over_budget = max_seconds is not None and (time.time() - t0) >= max_seconds
        is_final = step == steps or over_budget
        if step % eval_every == 0 or is_final:
            metrics = evaluate_baseline(
                model, val_tokens_t, ubm, window, block,
                batch_size=batch_size, max_blocks=eval_blocks, device=device,
            )
            eval_elapsed = time.time() - t0
            last_metrics = metrics
            print(f"eval step {step}: bpb {metrics['bpb']:.4f} "
                  f"bits/token {metrics['bits_per_token']:.4f} acc {metrics['accuracy']:.3f} "
                  f"blocks {metrics['blocks']} "
                  f"spot_nll {[round(x, 3) for x in metrics['per_spot_nll']]}",
                  flush=True)
            state_cpu = cpu_state_dict(model)
            ckpt = {
                "step": step, "model_config": raw.get("model", {}),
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
        model, ubm, raw, out_path.with_suffix(".samples.json"),
        kind="baseline",
        prompts_override=args.prompt,
        max_new_tokens_override=args.max_new_tokens,
        temperatures_override=args.temperatures,
        extra_meta={
            "best_step": best_step, "seed": seed,
            "model_config": raw.get("model", {}),
            "ubm_fingerprint": ubm.training_fingerprint,
        },
    )
    record = {
        "config_path": str(args.config),
        "model_config": raw.get("model", {}),
        "train_config": {
            "prefix_window": window, "block_size": block, "steps": steps,
            "steps_completed": steps_completed,
            "stop_reason": stop_reason, "max_seconds": max_seconds,
            "batch_size": batch_size, "lr": lr, "warmup": warmup,
            "schedule": schedule, "min_lr_ratio": min_lr_ratio,
            "weight_decay": weight_decay,
            "seed": seed, "device": str(device), "device_type": device.type,
            "eval_every": eval_every, "eval_blocks": eval_blocks,
            "compile": compile_model, "compile_requested": compile_requested,
            "compile_mode": compile_mode,
            "compile_fullgraph": compile_fullgraph,
            "compile_warmup_sec": compile_warmup_sec,
        },
        "vocab_size": ubm.vocab_size, "ubm_fingerprint": ubm.training_fingerprint,
        "params": params, "best_bpb": best_bpb, "best_step": best_step,
        "best_metrics": best_metrics, "last_metrics": last_metrics,
        "eval_history": eval_history,
        "train_elapsed_sec": train_elapsed,
        "steps_per_sec": steps_completed / max(train_elapsed, 1e-9),
        "elapsed_sec": time.time() - t0,
        "checkpoint": str(out_path), "best_checkpoint": str(best_path),
        "samples_path": str(samples_path) if samples_path is not None else None,
    }
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"saved {out_path}, {best_path}, {record_path} (best bpb {best_bpb:.4f})", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--ubm", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", default="runs/baseline_tiny.pt")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max-train-bytes", type=int, default=None)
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
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
