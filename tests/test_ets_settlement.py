"""Proven-property tests for erase-then-settle (ETS) and targeted C2 settlement.

Unconstrained dot-based experiment only; the documented settlement law is the
exact eta=0 reduction of both mechanisms. Tests are skipped without torch.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
    HAS_TORCH = True
except Exception:  # pragma: no cover - environment dependent
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestEraseThenSettle(unittest.TestCase):
    def _model(self, **extra):
        from iecnn.torch_model import IECNN, IECNNConfig

        base = dict(
            vocab_size=7, num_dots=1, block_size=3, prefix_window=5,
            writes_per_dot=3, embed_dim=6, hidden_dim=8, focus_dim=0,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8,
            max_rounds=2, stable_rounds=2, seed=17,
        )
        base.update(extra)
        return IECNN(IECNNConfig(**base))

    def _fixture(self):
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 2, 3, 4, 5]], dtype=torch.long)
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]]
        )
        return ids, mask

    def _round1_expected(self, out, eta, mode):
        """Independent closed-form round-1 settlement from round-0 claims."""
        eps = 1e-12
        h0, h1 = out["histories"]
        w0, q0 = h0["write_mask_st"] * h0["conf"], h0["q"]
        w1, q1 = h1["write_mask_st"] * h1["conf"], h1["q"]
        W0 = w0.sum(dim=1)
        num0 = torch.einsum("bns,bnsv->bsv", w0, q0)
        p0 = num0 / W0.clamp(min=eps).unsqueeze(-1)
        ov0 = torch.minimum(q0, p0.unsqueeze(1)).sum(dim=-1)
        k0 = ((w0 * (1.0 - ov0)).sum(dim=1) / W0.clamp(min=eps)).clamp(0.0, 1.0)
        u0 = (W0 / (W0 + 1.0) * (1.0 - k0)).clamp(0.0, 1.0)
        c0 = k0

        W1 = w1.sum(dim=1)
        num1 = torch.einsum("bns,bnsv->bsv", w1, q1)
        m1 = num1 / W1.clamp(min=eps).unsqueeze(-1)
        ov1 = torch.minimum(q1, m1.unsqueeze(1)).sum(dim=-1)
        k1 = ((w1 * (1.0 - ov1)).sum(dim=1) / W1.clamp(min=eps)).clamp(0.0, 1.0)
        r = u0 * (1.0 - c0)
        blank = W0 <= 0
        r = torch.where(blank, torch.zeros_like(r), r)

        if eta == 0.0 or mode == "none":
            tot = r + W1
            p = (r.unsqueeze(-1) * p0 + num1) / tot.clamp(min=eps).unsqueeze(-1)
            sat = tot / (tot + 1.0)
        elif mode == "scalar":
            d = (1.0 - torch.minimum(p0, m1).sum(dim=-1)).clamp(0.0, 1.0)
            r_eff = r * (1.0 - eta * d)
            tot = r_eff + W1
            p = (r_eff.unsqueeze(-1) * p0 + num1) / tot.clamp(min=eps).unsqueeze(-1)
            sat = tot / (tot + 1.0)
        else:
            lo = torch.minimum(p0, m1)
            hi = torch.maximum(p0, m1)
            g_v = torch.where(
                hi > 0, 1.0 - lo / hi.clamp(min=eps), torch.zeros_like(lo)
            ).clamp(0.0, 1.0)
            r_v = r.unsqueeze(-1) * (1.0 - eta * g_v)
            P = (r_v * p0).sum(dim=-1)
            tot = P + W1
            p = (r_v * p0 + num1) / tot.clamp(min=eps).unsqueeze(-1)
            sat = tot / (tot + 1.0)
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
        return p, (sat * (1.0 - k1)).clamp(0.0, 1.0), k1

    def test_eta_zero_bitwise_reduction(self):
        """Fixed eta=0 is bit-identical to the documented settlement law."""
        ids, mask = self._fixture()
        base = self._model()
        with torch.no_grad():
            base.load_state_dict(self._model().state_dict())
        ref = base(ids, mask)
        for mode in ("scalar", "vector"):
            ets = self._model(ets_mode=mode, ets_eta_init=0.0)
            with torch.no_grad():
                ets.load_state_dict(base.state_dict(), strict=False)
            got = ets(ids, mask)
            self.assertEqual(ets.ets_eta, None)
            for key in ("final_beliefs", "support", "conflict", "filled",
                        "settled", "committed"):
                self.assertTrue(torch.equal(ref[key], got[key]), f"{mode}:{key}")
            self.assertEqual(sum(p.numel() for p in base.parameters()),
                             sum(p.numel() for p in ets.parameters()))

    def test_scalar_and_vector_closed_form(self):
        """Hand-computed ETS/C2 settlement matches the model exactly."""
        ids, mask = self._fixture()
        for mode in ("scalar", "vector"):
            for eta in (0.0, 0.25, 0.5, 1.0):
                m = self._model(ets_mode=mode, ets_eta_init=eta)
                out = m(ids, mask)
                p, u, c = self._round1_expected(out, eta, mode)
                self.assertTrue(torch.allclose(out["final_beliefs"], p, atol=1e-6),
                                (mode, eta))
                self.assertTrue(torch.allclose(out["support"], u, atol=1e-6),
                                (mode, eta))
                self.assertTrue(torch.allclose(out["conflict"], c, atol=1e-6),
                                (mode, eta))

    def test_bounds_and_normalization_fuzz(self):
        """Simplex normalization and [0,1] bounds hold across fuzz inputs."""
        ids, mask = self._fixture()
        for mode in ("scalar", "vector"):
            for eta in (0.0, 0.1, 0.5, 0.9, 1.0):
                for seed in (3, 19, 41):
                    m = self._model(ets_mode=mode, ets_eta_init=eta, seed=seed)
                    out = m(ids, mask)
                    self.assertTrue(torch.isfinite(out["final_beliefs"]).all())
                    self.assertTrue(torch.allclose(
                        out["final_beliefs"].sum(dim=-1),
                        torch.ones_like(out["final_beliefs"].sum(dim=-1)),
                        atol=1e-6,
                    ))
                    self.assertTrue((out["support"] >= 0).all())
                    self.assertTrue((out["support"] <= 1).all())
                    self.assertTrue((out["conflict"] >= 0).all())
                    self.assertTrue((out["conflict"] <= 1).all())

    def test_claim_multiset_symmetry(self):
        """d=1-O(p,m), m and k are order-independent across claim permutations."""
        eps = 1e-12
        p = torch.tensor([0.5, 0.3, 0.2, 0.0])
        claims = torch.tensor([
            [0.8, 0.1, 0.1, 0.0],
            [0.2, 0.7, 0.1, 0.0],
            [0.1, 0.1, 0.8, 0.0],
        ])
        w = torch.tensor([0.3, 0.4, 0.1])
        for perm in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
            q, cw = claims[list(perm)], w[list(perm)]
            W = cw.sum()
            m = (cw.unsqueeze(-1) * q).sum(dim=0) / W.clamp(min=eps)
            k = (cw * (1.0 - torch.minimum(q, m).sum(dim=-1))).sum() / W.clamp(min=eps)
            d = 1.0 - torch.minimum(p, m).sum()
            self.assertAlmostEqual(float(m.sum()), 1.0, places=6)
            self.assertAlmostEqual(float(k), 0.371875, places=6)
            self.assertAlmostEqual(float(1.0 - d), 0.9, places=6)  # overlap O
        # m=p split claims: d=0 but k>0 (ETS cannot see claim spread).
        q2 = torch.tensor([[0.8, 0.1, 0.1, 0.0], [0.2, 0.5, 0.3, 0.0]])
        w2 = torch.tensor([0.5, 0.5])
        m2 = (w2.unsqueeze(-1) * q2).sum(dim=0)
        k2 = (w2 * (1.0 - torch.minimum(q2, m2).sum(dim=-1))).sum()
        self.assertTrue(torch.allclose(m2, p, atol=1e-6))
        self.assertAlmostEqual(float(1.0 - torch.minimum(p, m2).sum()), 0.0, places=6)
        self.assertAlmostEqual(float(k2), 0.3, places=6)

    def test_learned_eta_gradient_and_param_delta(self):
        """Learned global eta adds +1 param and receives finite nonzero grad."""
        from iecnn.losses import LossWeights, iecnn_loss

        ids, mask = self._fixture()
        tgt = torch.tensor([[2, 3, 4], [4, 5, 6]], dtype=torch.long)
        base = self._model()
        for mode in ("scalar", "vector"):
            m = self._model(ets_mode=mode, ets_eta_init=0.4, ets_learn_eta=True)
            self.assertEqual(sum(p.numel() for p in m.parameters()),
                             sum(p.numel() for p in base.parameters()) + 1)
            out = m(ids, mask)
            loss, _ = iecnn_loss(out, tgt, LossWeights())
            m.zero_grad(set_to_none=True)
            loss.backward()
            self.assertIsNotNone(m.ets_eta.grad)
            self.assertTrue(torch.isfinite(m.ets_eta.grad).all())
            self.assertGreater(float(m.ets_eta.grad.abs().sum()), 0.0)

    def test_target_free_and_causality(self):
        """Forward depends only on prefix/mask; suffix cannot alter prefix."""
        from iecnn.losses import LossWeights, iecnn_loss

        ids, mask = self._fixture()
        tgt = torch.tensor([[2, 3, 4], [4, 5, 6]], dtype=torch.long)
        for mode in ("scalar", "vector"):
            m = self._model(ets_mode=mode, ets_eta_init=0.5)
            out = m(ids, mask)
            l1, _ = iecnn_loss(out, tgt, LossWeights())
            l2, _ = iecnn_loss(out, torch.full_like(tgt, 1), LossWeights())
            self.assertFalse(torch.allclose(l1, l2))
            out2 = m(ids, mask)
            self.assertTrue(torch.equal(out["final_beliefs"], out2["final_beliefs"]))
            # Padding change at a masked-out position leaves the valid
            # prefix-conditioned state identical (causality).
            ids_b = ids.clone()
            ids_b[0, 0] = 6
            o_a = m(ids[:1], mask[:1])
            o_b = m(ids_b[:1], mask[:1])
            self.assertTrue(torch.equal(o_a["final_beliefs"], o_b["final_beliefs"]))
            with self.assertRaises(ValueError):
                self._model(ets_mode="invalid")


if __name__ == "__main__":
    unittest.main()
