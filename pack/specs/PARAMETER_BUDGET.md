# Parameter budget (cap 64,316)

V=543 tokens. One private symbol table costs V x e: e=12 -> 6,516; e=36 -> 19,548.
Four private tables at e=36 = 78,192, already over the cap. This is a likely reason one dot wins.

Consequences:
- Test one shared symbol table with private, smaller dot cells (E02).
- Every run prints a table: embeddings, per-dot cells, readout, other, total.
- Count shared weights once. No untrained lookup tables or hidden frozen weights that are not counted.
- Starting split to try: table 543x36 = 19.5k; 4 dots x 10k = 40k; readout and settlement 4k.
