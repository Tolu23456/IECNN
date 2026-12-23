#!/usr/bin/env python3
"""End-to-end pure-Python smoke: UBM -> reference IECNN -> committed block."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iecnn.reference_model import ReferenceConfig, ReferenceIECNN  # noqa: E402
from iecnn.settlement import SettlementConfig  # noqa: E402
from iecnn.ubm import UBM  # noqa: E402


def main() -> None:
    text = (b"the quick brown fox jumps over the lazy dog. " * 20)
    ubm = UBM.train(text, max_compounds=32, max_len=4, min_occ=2, mu=1.5)
    prefix = ubm.encode(text[:80])
    cfg = ReferenceConfig(
        vocab_size=ubm.vocab_size,
        num_dots=4,
        block_size=4,
        prefix_window=12,
        max_rounds=4,
        writes_per_dot=2,
        embed_dim=8,
        hidden_dim=12,
        seed=0,
        settle=SettlementConfig(),
    )
    model = ReferenceIECNN(cfg)
    out = model.forward(prefix)
    print("UBM vocab:", ubm.vocab_size, "prefix tokens:", len(prefix))
    print("rounds run:", out.rounds_run)
    print("committed block IDs:", out.committed)
    print("decoded:", ubm.decode(out.committed))
    print("settled:", [st.settled for st in out.final_states])


if __name__ == "__main__":
    main()
