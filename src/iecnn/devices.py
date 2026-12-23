"""Device and backend helpers for CPU, CUDA and PyTorch/XLA TPU runs.

PyTorch/XLA is only imported when a TPU/XLA environment is detected or
requested, so CPU/CUDA environments never pay the import cost.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional

import torch


def _xla_env_present() -> bool:
    return any(
        os.environ.get(name)
        for name in ("PJRT_DEVICE", "TPU_NAME", "COLAB_TPU_ADDR", "XRT_TPU_CONFIG")
    )


def xla_available() -> bool:
    """Return True when torch_xla can be imported in a TPU-like environment."""
    if not _xla_env_present():
        return False
    try:
        import torch_xla  # noqa: F401
        return True
    except Exception:  # pragma: no cover - environment dependent
        return False


def is_xla(device: Any) -> bool:
    if isinstance(device, torch.device):
        return device.type == "xla"
    return str(device).split(":", 1)[0].lower() == "xla"


def _xla_device() -> torch.device:
    try:
        import torch_xla.core.xla_model as xm
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "TPU/XLA requested but torch_xla is unavailable in this runtime"
        ) from exc
    return torch.device(xm.xla_device())


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve 'auto' (default), 'cpu', 'cuda', 'tpu'/'xla' or explicit device."""
    req = None if requested is None else str(requested).strip().lower()
    if req and req != "auto":
        if req in ("tpu", "xla") or req.startswith("xla:"):
            return _xla_device()
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if xla_available():
        try:
            return _xla_device()
        except Exception:  # pragma: no cover - environment dependent
            pass
    return torch.device("cpu")


def ensure_device(device: Any) -> torch.device:
    """Normalize a torch.device or device string, accepting 'tpu'/'xla'."""
    if isinstance(device, torch.device):
        return device
    return resolve_device(str(device))


def synchronize(device: Any) -> None:
    """Block until pending accelerator kernels finish (no-op on CPU)."""
    if is_xla(device):
        try:
            import torch_xla
            if hasattr(torch_xla, "sync"):
                torch_xla.sync()
                return
        except Exception:  # pragma: no cover - environment dependent
            pass
        try:
            import torch_xla.core.xla_model as xm
            xm.mark_step()
        except Exception:  # pragma: no cover
            pass
        return
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize()


def make_generator(device: Any, seed: int = 0) -> torch.Generator:
    """Create a seeded generator compatible with the selected accelerator."""
    if is_xla(device):
        # XLA does not provide a device RNG generator usable by torch.randint;
        # callers draw on CPU and transfer small index tensors when needed.
        gen = torch.Generator()
    else:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    return gen


def random_starts(
    high: int,
    batch_size: int,
    device: Any,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Draw random block start indices on the target device."""
    if int(high) <= 0:
        raise ValueError("high must be positive")
    if is_xla(device):
        starts = torch.randint(
            0, int(high), (int(batch_size),), generator=generator, dtype=torch.long
        )
        return starts.to(device=device)
    return torch.randint(
        0, int(high), (int(batch_size),), device=device,
        generator=generator, dtype=torch.long,
    )


def clip_grad_norm(
    model: torch.nn.Module, max_norm: float, device: Any
) -> torch.Tensor | None:
    """Global gradient-norm clipping without unsupported foreach ops on XLA."""
    if not is_xla(device):
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return None
    total = torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grads))
    scale = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for p in model.parameters():
        if p.grad is not None:
            p.grad = p.grad * scale
    return total


def optimizer_step(optimizer: torch.optim.Optimizer, device: Any) -> None:
    """Step the optimizer using the backend-appropriate XLA/CPU/CUDA path."""
    if is_xla(device):
        import torch_xla.core.xla_model as xm
        if hasattr(xm, "optimizer_step"):
            xm.optimizer_step(optimizer)
        else:  # pragma: no cover - older/newer torch_xla fallback
            optimizer.step()
            if hasattr(xm, "mark_step"):
                xm.mark_step()
        return
    optimizer.step()


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached clone of the model state on CPU for safe saving."""
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def load_state_dict_from_cpu(
    model: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
    device: Any,
) -> None:
    """Load a CPU state dict into a model placed on any backend."""
    if is_xla(device):
        model.load_state_dict({k: v.to(device=device) for k, v in state.items()})
    else:
        model.load_state_dict(dict(state))
