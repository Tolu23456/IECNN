"""Matched standard causal Transformer baseline (outside the IECNN core).

The baseline is only an evaluation anchor. On a target block with prefix
``x_1..x_W`` and targets ``y_1..y_K``, it receives the teacher-forced sequence
``[x_1..x_W, y_1..y_{K-1}]`` and is scored on logits at the last ``K``
positions against ``y_1..y_K``. That is standard causal next-token prediction
with the same block endpoints and target token budget as IECNN.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .devices import is_xla
from .ubm import END_ID, PAD_ID


@dataclass
class TransformerConfig:
    vocab_size: int
    embed_dim: int = 36
    num_heads: int = 4
    num_layers: int = 2
    dim_feedforward: int = 144
    context_length: int = 15
    dropout: float = 0.0
    tie_embeddings: bool = True
    seed: int = 0

    def validate(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        for name in ("embed_dim", "num_heads", "num_layers", "dim_feedforward", "context_length"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")


class BaselineTransformer(nn.Module):
    """Standard decoder-only causal Transformer encoder stack."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.pos_embedding = nn.Embedding(cfg.context_length, cfg.embed_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=cfg.embed_dim,
                    nhead=cfg.num_heads,
                    dim_feedforward=cfg.dim_feedforward,
                    dropout=cfg.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.token_embedding.weight
        # Cached constants (non-persistent) avoid per-step allocations on GPU.
        # Both causal and key-padding masks are float additive (-inf/0) so
        # PyTorch's TransformerEncoderLayer takes the matching-type path (no
        # deprecated mixed-dtype warning / graph break under torch.compile
        # fullgraph) while preserving the original float causal mask semantics.
        self.register_buffer(
            "_causal",
            torch.triu(
                torch.full((cfg.context_length, cfg.context_length), float("-inf")),
                diagonal=1,
            ),
            persistent=False,
        )
        self.register_buffer("_pos", torch.arange(cfg.context_length), persistent=False)
        self.register_buffer(
            "_first",
            torch.arange(cfg.context_length) == 0,
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [B, L]")
        B, L = input_ids.shape
        if L > self.cfg.context_length:
            raise ValueError(
                f"sequence length {L} exceeds context_length {self.cfg.context_length}"
            )
        pos = self._pos[:L]
        x = self.token_embedding(input_ids.long()) + self.pos_embedding(pos).unsqueeze(0)
        x = self.dropout(x)
        causal = self._causal[:L, :L]
        key_padding = None
        if valid_mask is not None:
            if valid_mask.shape != input_ids.shape:
                raise ValueError("valid_mask must match input_ids shape")
            valid_bool = valid_mask.bool()
            all_masked = ~valid_bool.any(dim=1)
            zero = torch.zeros((), dtype=x.dtype, device=x.device)
            neg_inf = torch.full((), float("-inf"), dtype=x.dtype, device=x.device)
            key_padding = torch.where(valid_bool, zero, neg_inf)
            # Rows with all keys masked would produce all-masked softmax;
            # unmask key 0 for those rows only. Pure tensor ops (no
            # data-dependent Python branch) keep this compile/fullgraph safe.
            key_padding = key_padding.masked_fill(
                all_masked.unsqueeze(1) & self._first[:L].unsqueeze(0), 0.0
            )
        for layer in self.layers:
            x = layer(x, src_mask=causal, src_key_padding_mask=key_padding)
            if key_padding is not None:
                # A fully padded query row has all causal keys masked, which
                # yields NaN in attention softmax; keep the tensor finite so
                # those rows cannot poison real positions in later layers.
                x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.final_norm(x)
        return self.head(x)

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: Sequence[int],
        max_new_tokens: int,
        *,
        eos_ids: Sequence[int] = (END_ID,),
        temperature: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> list[int]:
        """Standard causal next-token generation from a prompt."""
        if int(max_new_tokens) < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if temperature < 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and >= 0")
        L = self.cfg.context_length
        device = next(self.parameters()).device
        stop = {int(x) for x in eos_ids}
        seq = [int(x) for x in prefix_ids]
        output: list[int] = []
        was_training = self.training
        self.eval()
        try:
            while len(output) < int(max_new_tokens):
                ids_cpu = torch.full((1, L), PAD_ID, dtype=torch.long)
                mask_cpu = torch.zeros((1, L), dtype=torch.float32)
                window = seq[-L:]
                if window:
                    ids_cpu[0, L - len(window):] = torch.tensor(window, dtype=torch.long)
                    mask_cpu[0, L - len(window):] = 1.0
                ids = ids_cpu.to(device)
                mask = mask_cpu.to(device)
                logits = self.forward(ids, mask)[0, -1]
                if temperature <= 0.0:
                    nxt = int(logits.argmax())
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    if is_xla(probs.device):
                        probs = probs.cpu()
                    nxt = int(torch.multinomial(probs, 1, generator=generator))
                output.append(nxt)
                seq.append(nxt)
                if nxt in stop:
                    return output
            return output
        finally:
            self.train(was_training)


def count_parameters(model: nn.Module, *, exclude_embeddings: bool = False) -> int:
    total = 0
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if exclude_embeddings and "embedding" in name:
            continue
        total += p.numel()
    return total
