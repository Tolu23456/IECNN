# Data and tokenizer (frozen for G4-open)
- enwik8 dataset `nightfury1103/enwik8`; train [0,90MB), val [90,95MB), test [95,100MB).
- Comparison slices: first 10 MB of train, first 500 KB of val.
- UBM: trained on first 200 KB of train, vocab 543, fingerprint
  20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229
- A better UBM is worth trying only after G4-open, and then both models use it.
