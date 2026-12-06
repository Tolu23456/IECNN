"""Measure UBM tokenizer statistics for the token-in / byte-out hybrid.

Pure Python (no torch, no numpy) so it runs on the dev box and in CI.  It
answers the cheapest falsifying question first:

  * how many characters does one base token cover (fertility),
  * how deep is the composition tree of a typical token,
  * how many NAMED-ENTITY bytes does the FIRST base at a name start expose,
  * and what a "no-merge capitalised-prefix" rule costs in fertility.

Why the last one matters: the copy-name result is a two-byte initiation gap
(`suffix_copy` needs a 3-byte suffix, so a free-running name needs its first
two bytes handed to it).  A hybrid that predicts bytes from base positions can
preserve that path only if the byte head / copy channel see raw bytes.  How
often the first base already swallows >=2 name bytes is the quantity that says
whether the tokenizer is fighting the initiation path.

Usage (real TinyStories val sample):
  python3 scripts/measure_ubm_hybrid.py --text /tmp/opencode/ts_valid_sample.txt \
      --out checkpoints/ubm_hybrid_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from UBM.tokenizer import UBM, chunk_text  # noqa: E402

# --------------------------------------------------------------------------
# Held-out name generator: the same phonotactics as
# scripts/finetune_ts_copyname.py, copied here so this script has NO torch
# import.  Names are generated from a disjoint seed and are never in the
# TinyStories corpus.
ONSETS = ["b", "br", "c", "ch", "d", "dr", "f", "fl", "g", "gr", "h", "j",
          "k", "kr", "l", "m", "n", "p", "pl", "qu", "r", "s", "sh", "sk",
          "sl", "st", "t", "th", "tr", "v", "w", "y", "z", "zr"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "ee", "oa", "ou", "ie"]
CODAS = ["", "b", "ck", "d", "f", "g", "k", "l", "m", "n", "nd", "ng", "p",
         "r", "s", "sh", "st", "t", "th", "v", "x", "z"]


def make_name(rng: random.Random) -> str:
    for _ in range(200):
        syl = rng.choice([2, 2, 2, 3])
        s = ""
        for i in range(syl):
            s += rng.choice(ONSETS) + rng.choice(VOWELS)
            if i < syl - 1 or rng.random() < 0.35:
                s += rng.choice(CODAS)
        s = s[:8]
        if 4 <= len(s) <= 8:
            return s[0].upper() + s[1:]
    return "Zephyr"


def generated_names(n: int = 200, seed: int = 9001) -> list[str]:
    rng = random.Random(seed)
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        name = make_name(rng)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


# --------------------------------------------------------------------------
# Encode with byte offsets, optionally under the capitalised-prefix guard.
def _capitalised_word_starts(text: str) -> set[int]:
    """Byte offsets of the first character of every capitalised word.

    TinyStories names are capitalised words.  ASCII fast path; a non-ASCII
    uppercase word start is also accepted via `str.isupper`.
    """
    starts: set[int] = set()
    in_word = False
    byte_pos = 0
    for ch in text:
        is_word = ch.isalpha()
        if is_word and not in_word and ch.isupper():
            starts.add(byte_pos)
        in_word = is_word
        byte_pos += len(ch.encode("utf-8"))
    return starts


def encode_with_offsets(ubm: UBM, text: str, guard_starts: set[int] | None = None,
                        guard_min: int = 2):
    """Tokenize `text`; return (tokens, skipped).

    Each token is (base_id, byte_start, byte_len).  When `guard_starts` is
    given, a merge is NOT applied if it would create a base that covers at
    least `guard_min` bytes of a capitalised word at that word's start (the
    base may begin on the word or on the single leading space).  This is the
    "no-merge capitalised-prefix" rule: keep the first base of a name from
    swallowing its first two bytes.
    """
    text = unicodedata.normalize("NFC", text)
    tokens: list[tuple[int, int, int]] = []
    blocked: set[tuple[int, int]] = set()
    blocked_ids: set[int] = set()
    pos = 0
    pair_to_merged = ubm._pair_to_merged

    def guarded(start: int, length: int) -> bool:
        if not guard_starts:
            return False
        end = start + length
        # a merge spanning [start,end) is forbidden when it covers the first
        # `guard_min` bytes of a capitalised word, whether it starts on the
        # word or on the single leading space.
        return ((start in guard_starts and end >= start + guard_min)
                or (start + 1 in guard_starts and end >= start + 1 + guard_min))

    for chunk in chunk_text(text):
        if not chunk:
            continue
        data = chunk.encode("utf-8")
        # seq entries: [id, start, length]
        seq = [[data[i], pos + i, 1] for i in range(len(data))]
        while True:
            best_id = None
            for i in range(len(seq) - 1):
                pair = (seq[i][0], seq[i + 1][0])
                merged = pair_to_merged.get(pair)
                if merged is None or not ubm.bases[merged].active:
                    continue
                if not (ubm.bases[pair[0]].active and ubm.bases[pair[1]].active):
                    continue
                start = seq[i][1]
                length = seq[i][2] + seq[i + 1][2]
                if guarded(start, length):
                    blocked.add((merged, start))
                    blocked_ids.add(merged)
                    continue
                if best_id is None or merged < best_id:
                    best_id = merged
                    if best_id == 264:  # FIRST_LEARNED_ID, cannot be beaten
                        break
            if best_id is None:
                break
            left, right = ubm.bases[best_id].parts  # type: ignore[misc]
            out: list[list[int]] = []
            i = 0
            while i < len(seq):
                if (i + 1 < len(seq) and seq[i][0] == left
                        and seq[i + 1][0] == right):
                    start = seq[i][1]
                    length = seq[i][2] + seq[i + 1][2]
                    if guarded(start, length):
                        blocked.add((best_id, start))
                        blocked_ids.add(best_id)
                        out.append(seq[i])
                        i += 1
                    else:
                        out.append([best_id, start, length])
                        i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        tokens.extend((t[0], t[1], t[2]) for t in seq)
        pos += len(data)
    return tokens, len(blocked), blocked_ids


# --------------------------------------------------------------------------
def _merge_depth(ubm: UBM, base_id: int, memo: dict[int, int]) -> int:
    if base_id in memo:
        return memo[base_id]
    parts = ubm.bases[base_id].parts
    depth = 0 if parts is None else 1 + max(_merge_depth(ubm, parts[0], memo),
                                            _merge_depth(ubm, parts[1], memo))
    memo[base_id] = depth
    return depth


def _exposure(ubm: UBM, tokens, name_starts: set[int], name_lens: dict[int, int]):
    """Bucket name-start first-base exposure: 0 / 1 / 2 / 3+ name bytes.

    A token at byte offset s with length L exposes `max(0, min(s+L, start+len)
    - start)` bytes of the name beginning at `start`, when s <= start < s+L.
    """
    buckets = {0: 0, 1: 0, 2: 0, "3+": 0}
    exposure_sum = 0
    n = 0
    # tokens are in order; two-pointer over starts
    tok_i = 0
    for start in sorted(name_starts):
        while tok_i < len(tokens) and tokens[tok_i][1] + tokens[tok_i][2] <= start:
            tok_i += 1
        if tok_i >= len(tokens):
            break
        _, s, L = tokens[tok_i]
        if not (s <= start < s + L):
            continue
        end = min(s + L, start + name_lens.get(start, 1))
        e = max(0, end - start)
        exposure_sum += e
        n += 1
        if e >= 3:
            buckets["3+"] += 1
        else:
            buckets[e] += 1
    return {"n": n, "mean_exposed_bytes": round(exposure_sum / max(n, 1), 3),
            "buckets": buckets}


def _stats(ubm: UBM, text: str, tokens, name_starts: set[int],
           name_lens: dict[int, int], skipped: int, guard: bool,
           blocked_ids: set[int] | None = None) -> dict:
    n_tokens = len(tokens)
    n_chars = len(text)
    depths = Counter()
    lengths = Counter()
    memo: dict[int, int] = {}
    for base_id, _s, _l in tokens:
        depths[_merge_depth(ubm, base_id, memo)] += 1
        lengths[ubm.bases[base_id].bytes.__len__()] += 1
    return {
        "guard": guard,
        "chars": n_chars,
        "tokens": n_tokens,
        "chars_per_token": round(n_chars / max(n_tokens, 1), 4),
        "tokens_per_char": round(n_tokens / max(n_chars, 1), 4),
        "skipped_merges": skipped,
        "blocked_merge_ids": len(blocked_ids or ()),
        "merge_depth_hist": {str(k): v for k, v in sorted(depths.items())},
        "base_length_hist": {str(k): v for k, v in sorted(lengths.items())},
        "name_start_exposure": _exposure(ubm, tokens, name_starts, name_lens),
    }


NAMED_RE = re.compile(r"\b(?:named|called)\s+([A-Z][a-z]+)")


def _named_entities(text: str) -> tuple[set[int], dict[int, int]]:
    """Byte starts/lengths of the real named entities in `text`."""
    starts: set[int] = set()
    lens: dict[int, int] = {}
    for m in NAMED_RE.finditer(text):
        pos = len(text[:m.start(1)].encode("utf-8"))
        starts.add(pos)
        lens[pos] = len(m.group(1).encode("utf-8"))
    return starts, lens


def _name_chunk_probe(ubm: UBM, names: list[str], guard: bool) -> dict:
    """Exposure of a generated name placed at a mid-sentence word start.

    The pre-tokenizer never merges across chunks, so " Name" as its own chunk
    reproduces exactly what the encoder sees for a name after a space.
    """
    starts, lens, all_tokens = set(), {}, []
    pos = 0
    for name in names:
        # encode as one chunk " Name" (the usual mid-sentence form)
        toks, _n, _ids = encode_with_offsets(
            ubm, " " + name, guard_starts={1} if guard else None)
        # offsets are chunk-local; shift by cumulative position
        for tid, s, L in toks:
            all_tokens.append((tid, s + pos, L))
        starts.add(pos + 1)          # the name starts after the leading space
        lens[pos + 1] = len(name.encode("utf-8"))
        pos += 1 + len(name.encode("utf-8"))
    return _exposure(ubm, all_tokens, starts, lens)


def measure(vocab_path: str, text: str, names: list[str]) -> dict:
    ubm = UBM.load(vocab_path)
    raw = unicodedata.normalize("NFC", text).encode("utf-8")
    cap_starts = _capitalised_word_starts(text)
    name_lens = {}
    for s in cap_starts:
        # length of the capitalised word at s (ASCII letters)
        L = 0
        while s + L < len(raw):
            b = raw[s + L]
            if not (65 <= b <= 90 or 97 <= b <= 122):
                break
            L += 1
        name_lens[s] = max(L, 1)

    free_tokens, _n, _ids = encode_with_offsets(ubm, text)
    guard_tokens, skipped, blocked_ids = encode_with_offsets(
        ubm, text, cap_starts)
    if len(free_tokens) and len(guard_tokens):
        # round-trip sanity: offsets must tile the byte stream exactly
        assert free_tokens[0][1] == 0
        assert free_tokens[-1][1] + free_tokens[-1][2] == len(text.encode("utf-8"))

    named_starts, named_lens = _named_entities(text)

    merge_records = [b for b in ubm.bases if b.origin == "merge"]
    return {
        "vocab": os.path.basename(vocab_path),
        "vocab_size": len(ubm.bases),
        "learned_merges": len(merge_records),
        "text_bytes": len(text.encode("utf-8")),
        "capitalised_word_starts": len(cap_starts),
        "free": _stats(ubm, text, free_tokens, cap_starts, name_lens, 0, False),
        "guarded": _stats(ubm, text, guard_tokens, cap_starts, name_lens,
                          skipped, True, blocked_ids),
        "real_named_entities": {
            "n": len(named_starts),
            "free": _exposure(ubm, free_tokens, named_starts, named_lens),
            "guarded": _exposure(ubm, guard_tokens, named_starts, named_lens),
        },
        "generated_names": {
            "n": len(names),
            "free": _name_chunk_probe(ubm, names, False),
            "guarded": _name_chunk_probe(ubm, names, True),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="real text sample")
    ap.add_argument("--vocabs", nargs="+",
                    default=["UBM/vocab_v1.json", "UBM/vocab_v3.json",
                             "UBM/vocab_v4.json"])
    ap.add_argument("--names", type=int, default=200)
    ap.add_argument("--out", default="checkpoints/ubm_hybrid_stats.json")
    args = ap.parse_args()

    with open(args.text, encoding="utf-8") as f:
        text = f.read()
    names = generated_names(args.names)
    out = {"text": os.path.basename(args.text),
           "text_chars": len(text),
           "vocabularies": [measure(v, text, names) for v in args.vocabs]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    for row in out["vocabularies"]:
        fr, gu = row["free"], row["guarded"]
        print(f"\n{row['vocab']}  V={row['vocab_size']} "
              f"merges={row['learned_merges']}")
        print(f"  free    chars/token {fr['chars_per_token']:.3f}  "
              f"tokens/char {fr['tokens_per_char']:.4f}  "
              f"depth {_spans(fr['merge_depth_hist'])}  "
              f"len {_spans(fr['base_length_hist'])}")
        print(f"  guarded chars/token {gu['chars_per_token']:.3f}  "
              f"tokens/char {gu['tokens_per_char']:.4f}  "
              f"skipped {gu['skipped_merges']} apps / "
              f"{gu['blocked_merge_ids']} merges")
        e = fr["name_start_exposure"]
        g = gu["name_start_exposure"]
        print(f"  cap-word starts free    mean {e['mean_exposed_bytes']} "
              f"buckets {e['buckets']} (n={e['n']})")
        print(f"  cap-word starts guarded mean {g['mean_exposed_bytes']} "
              f"buckets {g['buckets']} (n={g['n']})")
        rn = row["real_named_entities"]
        print(f"  'named X' free    mean {rn['free']['mean_exposed_bytes']} "
              f"buckets {rn['free']['buckets']} (n={rn['free']['n']})")
        print(f"  'named X' guarded mean {rn['guarded']['mean_exposed_bytes']} "
              f"buckets {rn['guarded']['buckets']} (n={rn['guarded']['n']})")
        gf = row["generated_names"]["free"]
        gg = row["generated_names"]["guarded"]
        print(f"  gen names   free    mean {gf['mean_exposed_bytes']} "
              f"buckets {gf['buckets']}")
        print(f"  gen names   guarded mean {gg['mean_exposed_bytes']} "
              f"buckets {gg['buckets']}")
    print(f"\nwrote {args.out}")
    return 0


def _spans(hist: dict) -> str:
    keys = sorted(int(k) for k in hist)
    if not keys:
        return "{}"
    return f"{keys[0]}..{keys[-1]}"


if __name__ == "__main__":
    raise SystemExit(main())
