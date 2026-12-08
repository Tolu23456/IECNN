"""Byte-out decoder for the token-in / byte-out hybrid.

At every *base* position the backbone emits a hidden state h_t.  The target is
the byte expansion of the NEXT base.  This module turns h into a distribution
over the 256 bytes for every byte of that expansion:

    first byte   : h_t                      (the within-base prefix is empty)
    later bytes  : h_t + P(embed(prev_byte)) (a prefix of length 1)

P is a tiny zero-initialised low-rank map, so at step 0 the decoder is exactly
the "first-byte head repeated" model and the prefix term has to earn its way
in.  A full GRU prefix is the obvious upgrade; it costs ~+9% of a step, so the
cheap form is the first arm and the report says so.

The copy channel is here, not in `Region`, so it runs on the RAW BYTE stream.
That is the invariant the copy-name result depends on: `suffix_copy` matches a
3-byte suffix, so a free-running name needs k-1 = 2 bytes handed to it.  Base
ids would destroy that cue; raw bytes preserve it exactly (the standalone
scan below is mathematically identical to `Region._suffix_copy`).

Layout: target bases are expanded into a fixed block [B, T, MB] (MB = the
longest base in the vocabulary), right-aligned so every block ends together.
`expand_targets` also returns each valid byte's index into the contiguous
raw-byte window, which is what aligns the copy scan with the output.  The
decoder PACKS the valid bytes into [B, N] before the head: MB is a worst-case
(32 for v4) and computing on every block slot wastes up to MB x the work.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def suffix_copy_bytes(ids: torch.Tensor, k: int = 3, extra_cap: int = 8):
    """(copy_byte [B,T], valid [B,T], extra [B,T]) on a raw byte stream.

    For target position t (predicting ids[t+1]) the context is the k bytes
    ending at t; the most recent earlier occurrence s<t supplies ids[s+1].
    Identical math to `Region._suffix_copy`, extracted so the byte decoder
    does not need a Region and so it can run on the longer byte stream a base
    window expands to.
    """
    b, t = ids.shape
    x = ids.to(torch.int64)
    zero = torch.zeros(b, 1, dtype=x.dtype, device=x.device)
    h = torch.zeros_like(x)
    for j in range(k):
        h = h + torch.cat((zero.expand(b, j), x), dim=1)[:, :t] * (256 ** j)
    idx = torch.arange(t, dtype=torch.long, device=ids.device)
    full = idx >= (k - 1)
    cand = (h.unsqueeze(2) == h.unsqueeze(1))
    cand = cand & full.view(1, 1, t) & full.view(1, t, 1)
    cand = cand & (idx.view(1, 1, t) < idx.view(1, t, 1))
    pos = torch.where(cand, idx.view(1, 1, t).expand(b, t, t),
                      torch.full((), -1, dtype=torch.long, device=ids.device))
    s, _ = pos.max(dim=-1)
    valid = s >= 0
    src = (s + 1).clamp_(min=0, max=t - 1)
    copy_ids = torch.where(valid, x.gather(1, src), torch.zeros_like(x))
    extra = torch.zeros_like(x)
    for m in range(extra_cap):
        ai = idx.view(1, t) - k - m
        si = s - k - m
        av = x.gather(1, ai.clamp_min(0).expand(b, t))
        sv = x.gather(1, si.clamp_min(0))
        ok = (ai >= 0) & (si >= 0) & (av == sv) & (extra == m)
        extra = extra + ok.to(extra.dtype)
    return copy_ids, valid, extra


def build_expand_tables(ubm):
    """(E_pad [V, MB] right-aligned byte ids, len [V]) for a UBM vocabulary."""
    exps = [ubm.expand(i) for i in range(len(ubm.bases))]
    mb = max((len(e) for e in exps), default=1)
    table = torch.zeros(len(exps), mb, dtype=torch.long)
    lens = torch.zeros(len(exps), dtype=torch.long)
    for i, e in enumerate(exps):
        if e:
            table[i, mb - len(e):] = torch.tensor(list(e), dtype=torch.long)
        lens[i] = len(e)
    return table, lens


def expand_targets(input_ids: torch.Tensor, target_ids: torch.Tensor,
                   e_pad: torch.Tensor, base_len: torch.Tensor):
    """Block layout of the target byte expansions.

    Returns (byte_ids [B,L], owner [B,L], is_start [B,L], mask [B,L],
    stream_pos [B,L], in_len [B]) where L = T*MB and `stream_pos` indexes the
    contiguous raw-byte window (input bytes then target bytes).
    """
    b, t = target_ids.shape
    mb = e_pad.shape[1]
    lens = base_len[target_ids]                    # [B,T]
    byt = e_pad[target_ids]                        # [B,T,MB]
    j = torch.arange(mb, device=target_ids.device)
    first = mb - lens                              # first valid slot in block
    valid = j.view(1, 1, mb) >= first.unsqueeze(-1)
    is_start = j.view(1, 1, mb) == first.unsqueeze(-1)
    owner = torch.arange(t, device=target_ids.device).view(1, t, 1) \
        .expand(b, t, mb)
    # window base 0 is observed but is not a target; target base i is window
    # base i+1, so the target stream starts after the FIRST base's bytes.
    starts = (base_len[input_ids[:, 0]].unsqueeze(1)
              + torch.cumsum(lens, 1) - lens)      # [B,T] target block starts
    in_len = starts[:, 0]                          # bytes before first target
    stream_pos = starts.unsqueeze(-1) \
        + (j.view(1, 1, mb) - first.unsqueeze(-1))
    return (byt.reshape(b, -1), owner.reshape(b, -1),
            is_start.reshape(b, -1), valid.reshape(b, -1),
            stream_pos.reshape(b, -1), in_len)


class ByteOutDecoder(nn.Module):
    """h [B,T,d_s] + target base ids -> byte log-probs [B,L,256] + copy mix."""

    def __init__(self, ubm, d_s: int, d_byte: int = 256, prev_rank: int = 8,
                 d_emb: int = 128, suffix_copy: int = 3,
                 copy_slope: bool = True):
        super().__init__()
        self.ubm = ubm
        self.d_s = d_s
        self.prev_rank = prev_rank
        self.suffix_copy = suffix_copy
        self.copy_slope = copy_slope
        e_pad, base_len = build_expand_tables(ubm)
        self.register_buffer("e_pad", e_pad, persistent=False)
        self.register_buffer("base_len", base_len, persistent=False)
        # untied byte head: d_s*256 MACs/byte.  Tying to the byte embedding
        # needs a d_s->d projection and then costs (d_s*d + d*256) MACs, which
        # is dearer at d_s=96,d=128; parameters are not the constraint here.
        self.head = nn.Linear(d_s, d_byte, bias=False)
        if prev_rank > 0:
            # the prefix term is P(embed(prev_byte)): input is the shared
            # byte-embedding row, not a 256-way one-hot.
            self.prev_up = nn.Linear(d_emb, prev_rank, bias=False)
            self.prev_down = nn.Linear(prev_rank, d_s, bias=False)
            nn.init.zeros_(self.prev_down.weight)     # start = no prefix term
        else:
            self.prev_up = self.prev_down = None
        self.sc_gate = (nn.Parameter(torch.tensor(-8.0))
                        if suffix_copy > 0 else None)
        self.sc_slope = (nn.Parameter(torch.zeros(()))
                         if (suffix_copy > 0 and copy_slope) else None)
        self.copy_cap = 0.7

    def first_byte_logp(self, h_last: torch.Tensor, copy_stream: torch.Tensor):
        """Next base's FIRST byte, for free-running generation.

        `h_last` is [1, 1, d_s]: the backbone state at the last known base.
        `copy_stream` is [1, L] of raw bytes generated so far (no padding).
        The next byte sits at stream index L, and `suffix_copy_bytes`'s entry
        at L-1 predicts it, which is exactly the convention `forward` uses for
        a packed target byte.  The prefix term is zero here because a base's
        first byte has no within-base prefix (training does the same with
        `is_start`).
        """
        if h_last.shape[0] != 1 or copy_stream.shape[0] != 1:
            raise ValueError("first_byte_logp is single-row by construction")
        log_p = F.log_softmax(self.head(h_last), dim=-1)
        if self.suffix_copy > 0:
            cid, cvalid, cextra = suffix_copy_bytes(
                copy_stream, k=self.suffix_copy, extra_cap=8)
            i = copy_stream.shape[1] - 1
            cid = cid[:, i]
            cvalid = cvalid[:, i]
            cextra = cextra[:, i]
            gate = torch.sigmoid(self.sc_gate)
            if self.sc_slope is not None:
                gate = torch.sigmoid(self.sc_gate + self.sc_slope
                                     * cextra.to(log_p.dtype))
            gate = gate * cvalid.to(log_p.dtype)
            onehot = F.one_hot(cid.clamp(0, 255), num_classes=256).to(log_p.dtype)
            log_g = torch.log(gate.clamp_min(1e-8)).unsqueeze(-1)
            log_1mg = torch.log((1.0 - gate).clamp_min(1e-8)).unsqueeze(-1)
            log_p = torch.logaddexp(
                log_p + log_1mg,
                onehot * log_g + (1.0 - onehot) * -1e9)
        return log_p

    def forward(self, h: torch.Tensor, input_ids: torch.Tensor,
                target_ids: torch.Tensor, byte_rows: torch.Tensor,
                copy_stream: torch.Tensor | None = None):
        """h [B,T,d_s]; target_ids [B,T] (the NEXT bases); byte_rows [256,d].

        `copy_stream` is the contiguous raw byte window (input bases then
        target bases) padded on the right.  The copy scan runs on it and is
        gathered at the target byte positions, so the channel sees exactly the
        bytes the anchor's channel sees -- never base ids.
        """
        byte_ids, owner, is_start, mask, stream_pos, _in_len = expand_targets(
            input_ids, target_ids, self.e_pad, self.base_len)
        # PACK the valid bytes before touching the head.  The block layout is
        # [T, MB] with MB = the LONGEST expansion in the vocabulary (32 for
        # v4); computing the head/log-softmax/copy mixture on every block slot
        # costs up to MB x the real bytes (measured: 9x on v4).  Packing keeps
        # the loss identical (padding was masked) but removes that waste.
        b = byte_ids.shape[0]
        cnt = mask.sum(dim=1)
        n = max(1, int(cnt.max()))
        packed_idx = mask.long().cumsum(dim=1) - 1
        rows, cols = mask.nonzero(as_tuple=True)
        pi = packed_idx[rows, cols]
        byte_ids = byte_ids.new_zeros(b, n).index_put((rows, pi),
                                                     byte_ids[rows, cols])
        is_start = is_start.new_zeros(b, n).index_put((rows, pi),
                                                     is_start[rows, cols])
        owner = owner.new_zeros(b, n).index_put((rows, pi),
                                                owner[rows, cols])
        stream_pos = stream_pos.new_zeros(b, n).index_put(
            (rows, pi), stream_pos[rows, cols])
        mask = (torch.arange(n, device=mask.device).view(1, n)
                < cnt.view(b, 1))
        h_sel = h.gather(1, owner.unsqueeze(-1).expand(b, n, h.shape[-1]))
        if self.prev_down is not None:
            prev = torch.zeros_like(byte_ids)
            prev[:, 1:] = byte_ids[:, :-1]
            prev = torch.where(is_start, torch.zeros_like(prev), prev)
            prev_emb = byte_rows[prev.clamp(0, 255)]
            # a base's first byte has no within-base prefix; NUL's row is not
            # a neutral value, so zero the term explicitly at starts.
            prev_emb = torch.where(is_start.unsqueeze(-1),
                                   torch.zeros_like(prev_emb), prev_emb)
            h_sel = h_sel + self.prev_down(torch.tanh(self.prev_up(prev_emb)))
        logits = self.head(h_sel)
        log_p = F.log_softmax(logits, dim=-1)

        if self.suffix_copy > 0 and copy_stream is not None:
            cid, cvalid, cextra = suffix_copy_bytes(
                copy_stream, k=self.suffix_copy, extra_cap=8)
            # a target byte at stream index p is predicted by the context
            # ending at p-1, so the copy entry to use is index p-1 (exactly
            # the anchor's convention: copy_ids[t] predicts ids[t+1]).
            ci = (stream_pos - 1).clamp_min(0)
            cid = cid.gather(1, ci)
            cvalid = cvalid.gather(1, ci) & mask
            cextra = cextra.gather(1, ci)
            gate = torch.sigmoid(self.sc_gate)
            if self.sc_slope is not None:
                gate = torch.sigmoid(self.sc_gate
                                     + self.sc_slope * cextra.to(logits.dtype))
            gate = gate * cvalid.to(logits.dtype)
            onehot = F.one_hot(cid.clamp(0, 255), num_classes=256).to(logits.dtype)
            log_g = torch.log(gate.clamp_min(1e-8)).unsqueeze(-1)
            log_1mg = torch.log((1.0 - gate).clamp_min(1e-8)).unsqueeze(-1)
            log_p = torch.logaddexp(log_p + log_1mg,
                                    onehot * log_g + (1.0 - onehot) * -1e9)
        return log_p, mask, byte_ids


def byte_loss(log_p: torch.Tensor, byte_ids: torch.Tensor,
              mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed NLL in nats and the number of credited bytes.

    bits/byte = total_nats / nbytes / ln(2); bits/char divides by the char
    count instead.  Returning the sum (not the mean) is what makes the two
    metrics exact and independent of padding.
    """
    nll = -log_p.gather(-1, byte_ids.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(mask, nll, torch.zeros_like(nll))
    return nll.sum(), mask.sum()
