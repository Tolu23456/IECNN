"""Prompted generation helpers for trained IECNN and baseline checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch

from .devices import make_generator
from .ubm import END_ID, UBM


def parse_temperatures(raw: str | Sequence[float]) -> list[float]:
    if isinstance(raw, str):
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        vals = [float(x) for x in raw]
    if not vals:
        raise ValueError("at least one temperature is required")
    for t in vals:
        if t < 0.0:
            raise ValueError("temperatures must be >= 0")
    return vals


def sample_completions(
    model: Any,
    ubm: UBM,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 96,
    temperatures: Sequence[float] = (0.0, 0.8),
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Generate and decode completions for every prompt and temperature.

    Returns JSON-serializable records with prompt, completion text, byte/token
    counts and token IDs. Deterministic decoding uses temperature 0 (argmax).
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []
    for p_idx, prompt in enumerate(prompts):
        prompt_text = str(prompt)
        prompt_ids = ubm.encode_text(prompt_text)
        for t_idx, temperature in enumerate(temperatures):
            gen = make_generator(device, int(seed) + 1000 * p_idx + 17 * t_idx)
            ids = model.generate(
                prompt_ids,
                int(max_new_tokens),
                eos_ids=(END_ID,),
                temperature=float(temperature),
                generator=gen,
            )
            generated = ubm.decode(ids)
            generated_text = generated.decode("utf-8", errors="replace")
            records.append({
                "prompt": prompt_text,
                "temperature": float(temperature),
                "max_new_tokens": int(max_new_tokens),
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(ids),
                "generated_bytes": len(generated),
                "generated_text": generated_text,
                "full_text": prompt_text + generated_text,
                "generated_token_ids": list(ids),
            })
    return records


def print_completions(records: Sequence[dict[str, Any]], *, heading: str = "") -> None:
    if heading:
        print(f"=== {heading} ===", flush=True)
    for rec in records:
        print(
            f"PROMPT {rec['prompt']!r} temp={rec['temperature']} "
            f"tokens={rec['generated_tokens']} bytes={rec['generated_bytes']}",
            flush=True,
        )
        print(rec["full_text"], flush=True)
        print("---", flush=True)


def save_completions(
    records: Sequence[dict[str, Any]],
    path: str | Path,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"meta": meta or {}, "samples": list(records)}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def generation_settings(
    cfg_raw: dict[str, Any],
    *,
    prompts_override: Sequence[str] | None = None,
    max_new_tokens_override: int | None = None,
    temperatures_override: Sequence[float] | str | None = None,
) -> dict[str, Any]:
    gen_cfg = dict(cfg_raw.get("generation", {}))
    prompts = list(prompts_override) if prompts_override is not None else list(gen_cfg.get("prompts", []))
    max_new_tokens = (
        int(max_new_tokens_override)
        if max_new_tokens_override is not None
        else int(gen_cfg.get("max_new_tokens", 96))
    )
    raw_temps = (
        temperatures_override
        if temperatures_override is not None
        else gen_cfg.get("temperatures", [0.0, 0.8])
    )
    temperatures = parse_temperatures(raw_temps)
    seed = int(gen_cfg.get("seed", 0))
    return {
        "prompts": prompts,
        "max_new_tokens": max_new_tokens,
        "temperatures": temperatures,
        "seed": seed,
    }


def sample_and_save(
    model: Any,
    ubm: UBM,
    cfg_raw: dict[str, Any],
    out_path: str | Path,
    *,
    kind: str,
    prompts_override: Sequence[str] | None = None,
    max_new_tokens_override: int | None = None,
    temperatures_override: Sequence[float] | str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path | None:
    settings = generation_settings(
        cfg_raw,
        prompts_override=prompts_override,
        max_new_tokens_override=max_new_tokens_override,
        temperatures_override=temperatures_override,
    )
    if not settings["prompts"]:
        return None
    records = sample_completions(
        model,
        ubm,
        settings["prompts"],
        max_new_tokens=settings["max_new_tokens"],
        temperatures=settings["temperatures"],
        seed=settings["seed"],
    )
    meta = {
        "kind": kind,
        "prompts": settings["prompts"],
        "max_new_tokens": settings["max_new_tokens"],
        "temperatures": settings["temperatures"],
        "seed": settings["seed"],
        **(extra_meta or {}),
    }
    path = save_completions(records, out_path, meta=meta)
    print_completions(records, heading=f"{kind} samples ({len(records)} completions) -> {path}")
    return path
