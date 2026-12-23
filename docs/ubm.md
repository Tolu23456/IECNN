# UBM — Universal BaseMapping

UBM is IECNN's lossless tokenizer. It gives every symbol a numeric base and learns higher-level bases as recorded expansions of smaller bases. Every base therefore has an exact spelling; any input can be encoded and decoded back to the same bytes.

## 1. Symbols, atoms and fallback

- Input is a raw byte string. No Unicode normalisation, case folding or whitespace rewriting is performed.
- A valid UTF-8 code point observed in the training split becomes an **atomic symbol base**. Its spelling is its UTF-8 byte sequence.
- Invalid UTF-8 bytes and code points absent from the training atom table are encoded through **256 byte bases**, one per byte value. This makes UBM total over arbitrary bytes.
- Reserved control tokens: `PAD`, `BOS`, `END`. They are never part of learned bases. `END` marks document boundaries.

Vocabulary layout is fixed:

| Range | Contents |
|---|---|
| `0 .. 2` | `PAD`, `BOS`, `END` |
| `3 .. 258` | byte bases `0x00 .. 0xFF` |
| `259 .. 259+A-1` | observed atomic character bases |
| after atoms | compound bases in creation order |

## 2. Base records

Every base `b` has an **expansion** `exp(b)`, a sequence of smaller base IDs:

- special: no data expansion;
- byte base: one byte;
- character atom: its UTF-8 bytes;
- compound base: sequence of existing base IDs, each referencing a smaller ID.

Flattening recursively gives the base's atomic spelling. No two bases may have the same flattened atomic spelling. Because compound IDs only reference earlier bases, expansion always terminates and decoding is deterministic.

Example: atoms `A->259`, `B->260`, `C->261`, `D->262`, `E->263`; if `ABC` becomes base `264`, then `exp(264) = [259, 260, 261]`. `ABCDE` parses as `[264, 262, 263]` (three bases, not five).

## 3. Encoding

1. **Byte-to-atom scan.** Decode bytes losslessly (UTF-8 with surrogate escape). Each valid character maps to its character atom if present, otherwise to its UTF-8 byte bases. Invalid bytes map to their byte bases. This gives an atomic ID sequence of length `n`.
2. **Canonical base parse.** Dynamic programming over the atomic sequence. For position `i`, let `Matches(i)` be bases whose flattened expansion equals the atomic subsequence starting at `i`. Every atom and byte base matches one position, so a parse always exists.

Let `dp[n] = 0` and:

    dp[i] = min over b in Matches(i) of 1 + dp[i + len(flat(b))]

To reconstruct the canonical parse from `i`, among all bases achieving `dp[i]`, choose:

1. the **longest** base, then
2. the **lowest base ID**.

This is the **fewest-bases parse with longest-left tie-break**. It is deterministic.

A trie keyed by atomic IDs finds matches in one pass over the sequence, so parsing is near-linear for a fixed base set.

## 4. Decoding

For each output base ID:

- byte base -> its byte;
- character atom -> its UTF-8 bytes;
- compound base -> decode its expansion recursively;
- `PAD` is ignored; `BOS` and `END` produce no bytes.

Concatenating all bytes reproduces the input exactly.

## 5. Learning bases from a training split

Only the training split is scanned. Let `max_len` be the maximum candidate length in current bases and `min_occ` a minimum occurrence count.

Starting with only atomic and byte bases:

1. Parse the training corpus with the current base set using the canonical parser. This yields a sequence of current base IDs.
2. Count contiguous candidate sequences `c` of lengths `2 .. max_len`. A prefix-support pass may prune candidates whose length-`k-1` prefix occurs fewer than `min_occ` times; counts include overlapping occurrences.
3. Score each candidate that occurs at least `min_occ` times:

       gain(c) = (|c| - 1) * occ(c) - mu * |c|

   The first term is token count saved if every occurrence becomes one base; `mu * |c|` is a description cost. `mu` is a configurable positive constant.
4. Choose the candidate with the highest positive gain. Ties break deterministically by longer candidate, then lexicographically smaller tuple of base IDs. Skip candidates whose flattened atomic spelling already exists as a base.
5. Add the candidate as a compound base, record its expansion, then reparse and repeat.
6. Stop when the target number of compound bases is reached, no candidate has `gain > min_gain`, or no candidate passes `min_occ`.

Because candidates are sequences of current bases, a new compound can contain earlier compounds. This is how nesting arises.

## 6. Saved artifact

UBM is saved as JSON with:

- format version;
- special-token names;
- ordered character atoms;
- ordered compound records `{children: [...], flat_atom_ids: [...]}`;
- learning parameters (`max_compounds`, `max_len`, `min_occ`, `mu`, `min_gain`);
- SHA-256 fingerprint of the training bytes.

IDs are reconstructed deterministically from the saved order. Loading validates that every child ID is smaller than its parent, every expansion terminates, and no duplicate flattened spelling exists.

## 7. Properties and tests

Required properties:

- **Total:** every byte string encodes, including empty input, invalid UTF-8, NUL and unseen Unicode.
- **Lossless:** `decode(encode(x)) == x` for every `x`.
- **Deterministic:** the same bytes and base table always produce the same IDs.
- **Fewest bases:** no parse uses fewer bases; ties follow longest-left then lowest ID.
- **No test leakage:** base induction reads only the training split.
- **No duplicate bases:** flattened atomic spellings are unique.

Reference implementation: `src/iecnn/ubm.py`; tests: `tests/test_ubm.py`.
