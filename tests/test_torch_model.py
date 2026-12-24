"""PyTorch model/loss smoke tests (skipped when torch is unavailable)."""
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
class TestTorchModel(unittest.TestCase):
    def _cfg(self, **overrides):
        from iecnn.torch_model import IECNNConfig
        d = dict(
            vocab_size=13, num_dots=3, block_size=4, prefix_window=6,
            max_rounds=4, writes_per_dot=2, embed_dim=4, hidden_dim=5,
            support_threshold=0.5, conflict_threshold=0.5,
            change_threshold=0.2, stable_rounds=2, seed=3,
        )
        d.update(overrides)
        return IECNNConfig(**d)

    def test_forward_and_loss_backward(self) -> None:
        from iecnn.torch_model import IECNN
        from iecnn.losses import LossWeights, iecnn_loss
        cfg = self._cfg()
        torch.manual_seed(0)
        model = IECNN(cfg)
        prefix = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.float)
        out = model(prefix, mask)
        self.assertEqual(tuple(out["final_beliefs"].shape), (2, 4, 13))
        self.assertTrue(bool(out["filled"].all()))
        self.assertTrue(torch.isfinite(out["final_beliefs"]).all())
        self.assertTrue(torch.allclose(out["final_beliefs"].sum(-1), torch.ones(2, 4), atol=1e-5))
        targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        loss, parts = iecnn_loss(out, targets, LossWeights())
        self.assertTrue(torch.isfinite(loss))
        for key in ("block", "claim", "conf", "bid", "cost", "total"):
            self.assertIn(key, parts)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_target_perturbation_does_not_change_forward(self) -> None:
        from iecnn.torch_model import IECNN
        cfg = self._cfg()
        torch.manual_seed(1)
        model = IECNN(cfg)
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(prefix, dtype=torch.float)
        with torch.no_grad():
            a = model(prefix, mask)["final_beliefs"]
            b = model(prefix, mask)["final_beliefs"]
        self.assertTrue(torch.equal(a, b))
        # forward has no target argument; random target arrays cannot alter it
        with torch.no_grad():
            c = model(prefix, mask)["final_beliefs"]
        self.assertTrue(torch.equal(a, c))

    def test_single_dot_single_spot_loss(self) -> None:
        from iecnn.torch_model import IECNN
        from iecnn.losses import iecnn_loss
        cfg = self._cfg(num_dots=1, block_size=1, writes_per_dot=1, max_rounds=1)
        model = IECNN(cfg)
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(prefix, dtype=torch.float)
        out = model(prefix, mask)
        loss, parts = iecnn_loss(out, torch.tensor([[7]]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_coverage_masks_and_ablations(self) -> None:
        from iecnn.torch_model import IECNN
        from iecnn.losses import iecnn_loss
        prefix = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.float)
        targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        for overrides in ({"merge_mode": "plain_average"}, {"share_dot_weights": True}):
            cfg = self._cfg(**overrides)
            model = IECNN(cfg)
            out = model(prefix, mask)
            self.assertTrue(torch.isfinite(out["final_beliefs"]).all())
            self.assertTrue(torch.allclose(out["final_beliefs"].sum(-1), torch.ones(2, 4)))
            first = out["histories"][0]
            writes = first["write_mask"]  # [B,N,K]
            self.assertTrue(bool((writes.sum(dim=1) >= 1).all()), "coverage failed")
            self.assertTrue(bool((writes.sum(dim=2) <= cfg.writes_per_dot + 1e-6).all()))
            loss, _ = iecnn_loss(out, targets)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_ste_writes_give_cost_gradient(self) -> None:
        from iecnn.torch_model import IECNN
        from iecnn.losses import LossWeights, iecnn_loss
        cfg = self._cfg()
        model = IECNN(cfg)
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(prefix, dtype=torch.float)
        out = model(prefix, mask)
        w = LossWeights(claim=0.0, conf=0.0, bid=0.0, cost=1.0)
        loss, parts = iecnn_loss(out, torch.tensor([[7, 8, 9, 10]]), w)
        loss.backward()
        self.assertIsNotNone(model.u_bid.grad)
        self.assertGreater(float(model.u_bid.grad.abs().sum()), 0.0)
        # Hard mask forward value is preserved by straight-through construction.
        h = out["histories"][0]
        self.assertTrue(torch.equal(h["write_mask_st"].detach(), h["write_mask"]))

    def test_shared_dots_diagnostic_has_fewer_parameters(self) -> None:
        from iecnn.torch_model import IECNN
        ind = IECNN(self._cfg(num_dots=3))
        shared = IECNN(self._cfg(num_dots=3, share_dot_weights=True))
        n_ind = sum(p.numel() for p in ind.parameters())
        n_shared = sum(p.numel() for p in shared.parameters())
        self.assertLess(n_shared, n_ind)

    def test_order_aware_prefix_and_legacy_ablation(self) -> None:
        from iecnn.torch_model import IECNN
        tagged = IECNN(self._cfg(prefix_mode="tagged"))
        blind = IECNN(self._cfg(prefix_mode="sum"))
        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6]])
        ids_b = torch.tensor([[1, 3, 2, 4, 5, 6]])
        mask = torch.ones_like(ids_a, dtype=torch.float)
        with torch.no_grad():
            pa = tagged(ids_a, mask)["final_beliefs"]
            pb = tagged(ids_b, mask)["final_beliefs"]
            qa = blind(ids_a, mask)["final_beliefs"]
            qb = blind(ids_b, mask)["final_beliefs"]
        self.assertFalse(torch.allclose(pa, pb))
        self.assertTrue(torch.allclose(qa, qb, atol=1e-6))

    def test_chain_joint_block_readout_and_decode(self) -> None:
        from iecnn.torch_model import IECNN
        from iecnn.losses import LossWeights, block_logprob, iecnn_loss, block_argmax
        from iecnn.torch_model import IECNNConfig
        cfg = IECNNConfig(vocab_size=13, num_dots=2, block_size=2,
                          prefix_window=6, max_rounds=2, writes_per_dot=1,
                          embed_dim=4, hidden_dim=8, joint_mode="chain")
        model = IECNN(cfg)
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(prefix, dtype=torch.float)
        out = model(prefix, mask)
        self.assertEqual(out["joint"]["mode"], "chain")
        self.assertEqual(tuple(out["joint"]["unary_logp"].shape), (1, 2, 13))
        self.assertEqual(tuple(model.pair_maps.shape), (1, 1, 4, 4))
        targets = torch.tensor([[6, 7]])
        with torch.no_grad():
            U = out["joint"]["unary_logp"][0]
            E = out["joint"]["e_pair"]
            row = E @ model.pair_maps[0, 0] @ E.transpose(0, 1)
            manual = torch.log_softmax(U[0], dim=-1)[6] + torch.log_softmax(
                U[1] + row[6], dim=-1
            )[7]
        self.assertTrue(torch.allclose(block_logprob(out, targets)[0], manual, atol=1e-5))
        loss, _ = iecnn_loss(out, targets, LossWeights())
        loss.backward()
        self.assertGreater(float(model.pair_maps.grad.abs().sum()), 0.0)
        with torch.no_grad():
            model.pair_maps.normal_(0.0, 0.2)
            out = model(prefix, mask)
            U = out["joint"]["unary_logp"][0]
            E = out["joint"]["e_pair"]
            first = int(U[0].argmax())
            logits = U[1] + torch.matmul(
                torch.matmul(E[first], model.pair_maps[0, 0]), E.transpose(0, 1)
            )
            second = int(logits.argmax())
            total = 0.0
            for a in range(13):
                p1 = torch.softmax(U[0], dim=-1)[a]
                la = U[1] + torch.matmul(
                    torch.matmul(E[a], model.pair_maps[0, 0]), E.transpose(0, 1)
                )
                total += float(p1 * torch.softmax(la, dim=-1).sum())
        self.assertAlmostEqual(total, 1.0, places=4)
        toks = model.generate([1, 2, 3, 4, 5, 6], 2, eos_ids=(), temperature=0.0)
        self.assertEqual(tuple(toks), (first, second))
        self.assertEqual(tuple(block_argmax(out)[0].tolist()), (first, second))
        sampled = model.generate([1, 2, 3, 4, 5, 6], 2, eos_ids=(), temperature=0.8)
        self.assertEqual(len(sampled), 2)
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(vocab_size=13, num_dots=2, block_size=2,
                              prefix_window=6, writes_per_dot=1,
                              embed_dim=4, hidden_dim=8, joint_mode="bad"))
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(vocab_size=13, num_dots=2, block_size=2,
                              prefix_window=6, writes_per_dot=1,
                              embed_dim=4, hidden_dim=8, joint_mode="chain",
                              chain_lags=2))
        # Higher-order chain looks back at two earlier spots and backprops.
        cfg3 = IECNNConfig(vocab_size=13, num_dots=2, block_size=3,
                           prefix_window=6, max_rounds=2, writes_per_dot=2,
                           embed_dim=4, hidden_dim=8, joint_mode="chain",
                           chain_lags=2)
        model3 = IECNN(cfg3)
        out3 = model3(prefix, mask)
        self.assertEqual(tuple(model3.pair_maps.shape), (2, 2, 4, 4))
        targets3 = torch.tensor([[6, 7, 8]])
        loss3, _ = iecnn_loss(out3, targets3, LossWeights())
        self.assertTrue(torch.isfinite(loss3))
        loss3.backward()
        self.assertGreater(float(model3.pair_maps.grad.abs().sum()), 0.0)
        toks3 = model3.generate([1, 2, 3, 4, 5, 6], 3, eos_ids=(), temperature=0.0)
        self.assertEqual(len(toks3), 3)

    def test_chain_recurrent_joint_readout_and_decode(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import (
            LossWeights,
            block_argmax,
            block_logprob,
            chain_recurrence_init,
            chain_recurrence_step,
            iecnn_loss,
        )
        cfg = IECNNConfig(
            vocab_size=13, num_dots=2, block_size=2, prefix_window=6,
            max_rounds=2, writes_per_dot=1, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_recurrent=True, seed=5,
        )
        model = IECNN(cfg)
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6]])
        mask = torch.ones_like(prefix, dtype=torch.float)
        out = model(prefix, mask)
        joint = out["joint"]
        self.assertTrue(joint["chain_recurrent"])
        targets = torch.tensor([[6, 7]])
        U = joint["unary_logp"]
        E = joint["chain_e"]  # [N,V,e]
        state0 = chain_recurrence_init(joint)
        state1, rec1 = chain_recurrence_step(joint, state0, targets[:, 0])
        logits1 = U[0, 1] + rec1[0]
        manual = (
            torch.log_softmax(U[0, 0], dim=-1)[6]
            + torch.log_softmax(logits1, dim=-1)[7]
        )
        self.assertTrue(
            torch.allclose(block_logprob(out, targets)[0], manual, atol=1e-5)
        )
        # Exact normalized conditional block law over all V^2 target pairs.
        pairs = torch.tensor([[a, b] for a in range(13) for b in range(13)])
        big = model(prefix.expand(len(pairs), -1), mask.expand(len(pairs), -1))
        logp_all = block_logprob(big, pairs)
        self.assertAlmostEqual(float(torch.logsumexp(logp_all, dim=0)), 0.0, places=4)
        # Batched B != N uses each sample's own previous target token.
        batch_targets = torch.tensor([[6, 7], [2, 3], [8, 9]])
        batch_out = model(prefix.expand(3, -1), mask.expand(3, -1))
        batch_lp = block_logprob(batch_out, batch_targets)
        bU = batch_out["joint"]["unary_logp"]
        s0 = chain_recurrence_init(batch_out["joint"])
        s1, br = chain_recurrence_step(batch_out["joint"], s0, batch_targets[:, 0])
        for b in range(3):
            y0, y1 = int(batch_targets[b, 0]), int(batch_targets[b, 1])
            expected = (
                torch.log_softmax(bU[b, 0], dim=-1)[y0]
                + torch.log_softmax(bU[b, 1] + br[b], dim=-1)[y1]
            )
            self.assertTrue(torch.allclose(batch_lp[b], expected, atol=1e-5))
        loss, _ = iecnn_loss(batch_out, batch_targets, LossWeights())
        loss.backward()
        for param in (model.chain_A, model.chain_B, model.chain_C, model.chain_ctx):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()), 0.0)
        # Greedy generate, block_argmax and explicit sequential decode agree.
        first = int(U[0, 0].argmax())
        with torch.no_grad():
            pred1 = torch.tensor([first])
            _, rec_g = chain_recurrence_step(joint, chain_recurrence_init(joint), pred1)
            second = int((U[0, 1] + rec_g[0]).argmax())
        toks = model.generate([1, 2, 3, 4, 5, 6], 2, eos_ids=(), temperature=0.0)
        self.assertEqual(tuple(toks), (first, second))
        self.assertEqual(tuple(block_argmax(out)[0].tolist()), (first, second))
        sampled = model.generate([1, 2, 3, 4, 5, 6], 2, eos_ids=(), temperature=0.8)
        self.assertEqual(len(sampled), 2)
        with self.assertRaises(ValueError):
            IECNNConfig(
                vocab_size=13, num_dots=2, block_size=2, prefix_window=6,
                writes_per_dot=1, embed_dim=4, hidden_dim=8,
                joint_mode="chain", chain_hidden=4, chain_recurrent=False,
            ).validate()

    def test_chain_prefix_step_matches_manual_and_decode(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import (
            LossWeights,
            block_argmax,
            block_logprob,
            chain_recurrence_init,
            chain_recurrence_step,
            iecnn_loss,
        )
        cfg = IECNNConfig(
            vocab_size=9, num_dots=2, block_size=3, prefix_window=5,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_lags=1, chain_recurrent=True,
            chain_hidden=6, chain_prefix_step=True, seed=13,
        )
        model = IECNN(cfg)
        with torch.no_grad():
            model.pair_maps.zero_()
        prefix = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
        mask = torch.tensor(
            [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.float32
        )
        targets = torch.tensor([[5, 6, 7], [2, 3, 4]])
        out = model(prefix, mask)
        joint = out["joint"]
        self.assertTrue(joint["chain_prefix_step"])
        self.assertTrue(torch.equal(joint["chain_last_prefix"],
                                    torch.tensor([4, 5])))
        U = joint["unary_logp"]
        state = chain_recurrence_init(joint)
        state, rec0 = chain_recurrence_step(
            joint, state, joint["chain_last_prefix"]
        )
        manual = torch.log_softmax(U[:, 0, :] + rec0, dim=-1).gather(
            -1, targets[:, :1]
        ).squeeze(-1)
        for s in range(1, 3):
            state, rec = chain_recurrence_step(joint, state, targets[:, s - 1])
            manual = manual + torch.log_softmax(U[:, s, :] + rec, dim=-1).gather(
                -1, targets[:, s:s + 1]
            ).squeeze(-1)
        self.assertTrue(
            torch.allclose(block_logprob(out, targets), manual, atol=1e-5)
        )
        loss, _ = iecnn_loss(out, targets, LossWeights())
        loss.backward()
        for param in (model.chain_A, model.chain_B, model.chain_C,
                      model.chain_ctx):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()), 0.0)
        pred = torch.empty((2, 3), dtype=torch.long)
        state = chain_recurrence_init(joint)
        state, r0 = chain_recurrence_step(
            joint, state, joint["chain_last_prefix"]
        )
        pred[:, 0] = (U[:, 0, :] + r0).argmax(dim=-1)
        for s in range(1, 3):
            state, r = chain_recurrence_step(joint, state, pred[:, s - 1])
            pred[:, s] = (U[:, s, :] + r).argmax(dim=-1)
        self.assertTrue(torch.equal(block_argmax(out), pred))
        self.assertEqual(
            tuple(model.generate([1, 2, 3, 4, 5], 3, eos_ids=(), temperature=0.0)),
            tuple(int(x) for x in pred[1].tolist()),
        )
        with self.assertRaises(ValueError):
            IECNNConfig(
                vocab_size=9, num_dots=2, block_size=3, prefix_window=5,
                writes_per_dot=2, embed_dim=4, hidden_dim=8,
                joint_mode="chain", chain_prefix_step=True,
            ).validate()

    def test_prefix_recurrent_and_chain_hidden_scan(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import (
            LossWeights,
            block_argmax,
            block_logprob,
            chain_recurrence_init,
            chain_recurrence_step,
            iecnn_loss,
        )
        cfg = IECNNConfig(
            vocab_size=8, num_dots=2, block_size=3, prefix_window=6,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_lags=2, chain_recurrent=True,
            chain_hidden=6, prefix_recurrent=True, seed=7,
        )
        model = IECNN(cfg)
        self.assertEqual(cfg.prefix_dim, 4 * cfg.embed_dim)
        self.assertEqual(tuple(model.prefix_scan_A.shape), (2, 4, 4))
        self.assertEqual(tuple(model.chain_A.shape), (2, 6, 6))
        self.assertEqual(tuple(model.chain_B.shape), (2, 4, 6))
        self.assertEqual(tuple(model.chain_C.shape), (2, 6, 4))
        self.assertEqual(tuple(model.chain_b.shape), (2, 6))
        prefix = torch.tensor([[0, 0, 1, 2, 3, 4], [1, 2, 3, 4, 5, 6]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]],
                            dtype=torch.float32)
        out = model(prefix, mask)
        self.assertEqual(tuple(out["final_beliefs"].shape), (2, 3, 8))
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]])
        U = out["joint"]["unary_logp"]
        state = chain_recurrence_init(out["joint"])
        self.assertEqual(tuple(state.shape), (2, 2, 6))
        manual = torch.log_softmax(U[:, 0], dim=-1).gather(
            -1, targets[:, :1]
        ).squeeze(-1)
        for s in range(1, 3):
            state, rec = chain_recurrence_step(out["joint"], state, targets[:, s - 1])
            logits = U[:, s] + rec
            manual = manual + torch.log_softmax(logits, dim=-1).gather(
                -1, targets[:, s:s + 1]
            ).squeeze(-1)
        self.assertTrue(torch.allclose(block_logprob(out, targets), manual, atol=1e-5))
        loss, _ = iecnn_loss(out, targets, LossWeights())
        loss.backward()
        for param in (
            model.prefix_scan_A, model.prefix_scan_B, model.prefix_scan_b,
            model.chain_A, model.chain_B, model.chain_C, model.chain_b,
            model.chain_ctx,
        ):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()), 0.0)
        # Greedy block decode and sequential generation agree for both widths.
        toks = model.generate([1, 2, 3, 4, 5, 6], 3, eos_ids=(), temperature=0.0)
        self.assertEqual(tuple(toks), tuple(block_argmax(out)[1].tolist()))
        sampled = model.generate([1, 2, 3, 4, 5, 6], 3, eos_ids=(),
                                 temperature=0.8)
        self.assertEqual(len(sampled), 3)
        # Wider projected prefix scan state leaves the view shape unchanged.
        wide_cfg = IECNNConfig(
            vocab_size=8, num_dots=2, block_size=3, prefix_window=6,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_recurrent=True, prefix_recurrent=True,
            prefix_scan_hidden=5, seed=7,
        )
        wide = IECNN(wide_cfg)
        self.assertEqual(wide_cfg.prefix_dim, cfg.prefix_dim)
        self.assertEqual(tuple(wide.prefix_scan_A.shape), (2, 5, 5))
        self.assertEqual(tuple(wide.prefix_scan_B.shape), (2, 4, 5))
        self.assertEqual(tuple(wide.prefix_scan_b.shape), (2, 5))
        self.assertEqual(tuple(wide.prefix_scan_out.shape), (2, 4, 5))
        out_wide = wide(prefix, mask)
        loss_wide, _ = iecnn_loss(out_wide, targets, LossWeights())
        loss_wide.backward()
        for param in (
            wide.prefix_scan_A, wide.prefix_scan_B, wide.prefix_scan_b,
            wide.prefix_scan_out,
        ):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(out_wide["final_beliefs"]).all())
        # Pure recurrent chain readout with no bilinear pair maps.
        pure_cfg = IECNNConfig(
            vocab_size=8, num_dots=2, block_size=3, prefix_window=6,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_lags=0, chain_recurrent=True,
            chain_hidden=5, seed=7,
        )
        pure = IECNN(pure_cfg)
        self.assertIsNone(pure.pair_maps)
        out_pure = pure(prefix, mask)
        loss_pure, _ = iecnn_loss(out_pure, targets, LossWeights())
        loss_pure.backward()
        self.assertIsNone(out_pure["joint"]["pair_maps"])
        self.assertIsNotNone(pure.chain_A.grad)
        self.assertGreater(float(pure.chain_A.grad.abs().sum()), 0.0)
        for bad in (
            dict(prefix_mode="sum", prefix_recurrent=True),
            dict(chain_hidden=4, chain_recurrent=False),
            dict(chain_hidden=-1),
            dict(prefix_scan_hidden=4, prefix_recurrent=False),
            dict(prefix_scan_hidden=-1, prefix_recurrent=True),
            dict(chain_lags=0, chain_recurrent=False),
            dict(chain_lags=-1),
        ):
            with self.assertRaises(ValueError):
                IECNNConfig(
                    vocab_size=8, num_dots=2, block_size=3, prefix_window=6,
                    writes_per_dot=2, embed_dim=4, hidden_dim=8,
                    **bad,
                ).validate()

    def test_focus_dim_allocation_and_zero_focus(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import LossWeights, block_argmax, iecnn_loss
        base = dict(
            vocab_size=9, num_dots=2, block_size=3, prefix_window=6,
            max_rounds=3, writes_per_dot=2, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_lags=1, seed=3,
        )
        default = IECNNConfig(**base)
        small = IECNNConfig(**base, focus_dim=3)
        none = IECNNConfig(**base, focus_dim=0)
        self.assertEqual(default.effective_focus_dim, 8)
        self.assertEqual(small.effective_focus_dim, 3)
        self.assertEqual(default.view_dim - small.view_dim, 5)
        self.assertEqual(default.view_dim - none.view_dim, 8)
        p_default = sum(p.numel() for p in IECNN(default).parameters())
        p_small = sum(p.numel() for p in IECNN(small).parameters())
        p_none = sum(p.numel() for p in IECNN(none).parameters())
        self.assertLess(p_none, p_small)
        self.assertLess(p_small, p_default)
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5]])
        mask = torch.ones_like(prefix, dtype=torch.float)
        mask[1, 0] = 0.0
        targets = torch.tensor([[6, 7, 8], [3, 4, 5]])
        for cfg in (small, none):
            model = IECNN(cfg)
            out = model(prefix, mask)
            self.assertEqual(
                tuple(out["joint"]["unary_logp"].shape), (2, 3, 9)
            )
            loss, _ = iecnn_loss(out, targets, LossWeights())
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
            if cfg.focus_dim == 0:
                self.assertIsNone(model.A)
                self.assertIsNone(model.b_focus)
            else:
                self.assertEqual(tuple(model.A.shape), (2, 3, 3))
            greedy = tuple(int(x) for x in block_argmax(out)[0].tolist())
            self.assertEqual(
                tuple(model.generate([1, 2, 3, 4, 5, 6], 3, eos_ids=(),
                                     temperature=0.0)),
                greedy,
            )
        with self.assertRaises(ValueError):
            IECNNConfig(**base, focus_dim=-2).validate()

    def test_batched_write_mask_matches_coverage_and_threshold(self) -> None:
        from iecnn.torch_model import _batched_write_mask
        bids = torch.tensor([[[0.9, 0.1, 0.2], [0.8, 0.2, 0.3]]])
        unresolved = torch.tensor([[True, True, False]])
        w = _batched_write_mask(bids, unresolved, writes_per_dot=1)
        self.assertEqual(w.sum().item(), 2.0)
        self.assertEqual(w[0, :, 2].sum().item(), 0.0)
        spot_counts = w.sum(dim=1)
        self.assertTrue(bool((spot_counts[0, unresolved[0]] >= 1).all()))
        self.assertTrue(bool((w.sum(dim=2) <= 1).all()))
        # extras respect threshold
        bids2 = torch.tensor([[[0.9, 0.2], [0.8, 0.7]]])
        unres2 = torch.tensor([[True, True]])
        w_thr = _batched_write_mask(bids2, unres2, writes_per_dot=2,
                                    extra_write_threshold=0.95)
        self.assertEqual(w_thr.sum().item(), 2.0)
        w_all = _batched_write_mask(bids2, unres2, writes_per_dot=2,
                                    extra_write_threshold=0.0)
        self.assertEqual(w_all.sum().item(), 4.0)

    def test_batched_write_mask_matches_reference_selection(self) -> None:
        from iecnn.torch_model import _batched_write_mask
        from iecnn.reference_model import coverage_assignment
        gen = torch.Generator().manual_seed(17)
        cases = [
            (4, 4, 1, 0.0, [0, 1, 2, 3]),
            (4, 4, 1, 0.5, [0, 2]),
            (4, 4, 2, 0.0, [0, 1]),
            (4, 4, 2, 0.45, [0, 1, 2]),
            (3, 3, 2, 0.3, [1, 2]),
        ]
        for N, K, m, thr, unresolved_idx in cases:
            for _ in range(5):
                bids = torch.rand(N, K, generator=gen)
                unresolved = torch.zeros(K, dtype=torch.bool)
                unresolved[unresolved_idx] = True
                mask = _batched_write_mask(
                    bids.unsqueeze(0), unresolved.unsqueeze(0), m, thr
                )[0]
                torch_set = {
                    (d, s)
                    for d in range(N) for s in range(K)
                    if float(mask[d, s]) > 0.5
                }
                ref_set = coverage_assignment(
                    bids.tolist(), unresolved_idx, m, thr
                )
                self.assertEqual(torch_set, ref_set)
                # Every unresolved spot gets at least one required claim.
                for s in unresolved_idx:
                    self.assertGreaterEqual(mask[:, s].sum().item(), 1.0)
                self.assertTrue(bool((mask.sum(dim=1) <= m).all()))

    def test_single_dot_full_coverage_write_mask_fast_path(self) -> None:
        from iecnn.torch_model import _batched_write_mask
        from iecnn.reference_model import coverage_assignment
        gen = torch.Generator().manual_seed(23)
        for K, m, thr in ((4, 4, 0.0), (4, 4, 0.9), (3, 5, 0.5)):
            for _ in range(5):
                bids = torch.rand(2, 1, K, generator=gen)
                unresolved = torch.rand(2, K, generator=gen) > 0.4
                w = _batched_write_mask(bids, unresolved, m, thr)
                expected = unresolved.to(bids.dtype).unsqueeze(1)
                self.assertTrue(torch.equal(w, expected))
                for b in range(2):
                    ref = coverage_assignment(
                        bids[b].tolist(),
                        [s for s in range(K) if bool(unresolved[b, s])],
                        m, thr,
                    )
                    got = {
                        (d, s)
                        for d in range(1) for s in range(K)
                        if float(w[b, d, s]) > 0.5
                    }
                    self.assertEqual(got, ref)

    def test_device_helpers_cpu(self) -> None:
        from iecnn import devices
        device = devices.resolve_device("cpu")
        self.assertEqual(device.type, "cpu")
        self.assertFalse(devices.is_xla(device))
        g1 = devices.make_generator(device, 5)
        g2 = devices.make_generator(device, 5)
        s1 = devices.random_starts(100, 8, device, g1)
        s2 = devices.random_starts(100, 8, device, g2)
        self.assertTrue(torch.equal(s1, s2))
        self.assertEqual(s1.dtype, torch.long)
        self.assertEqual(devices.ensure_device("cpu"), device)

        lin = torch.nn.Linear(3, 1)
        x = torch.randn(4, 3)
        loss = (lin(x) ** 2).mean()
        loss.backward()
        before = lin.weight.grad.detach().clone()
        devices.clip_grad_norm(lin, 0.01, device)
        after_norm = float(lin.weight.grad.norm())
        self.assertLessEqual(after_norm, 0.011)
        self.assertGreater(float(before.norm()), after_norm)
        state = devices.cpu_state_dict(lin)
        self.assertTrue(all(v.device.type == "cpu" for v in state.values()))
        lin2 = torch.nn.Linear(3, 1)
        devices.load_state_dict_from_cpu(lin2, state, device)
        self.assertTrue(torch.equal(lin2.weight, lin.weight))
        devices.synchronize(device)  # no-op on CPU

    def test_make_batch_tensor_matches_make_batch(self) -> None:
        from iecnn.train import make_batch, make_batch_tensor
        tokens = [int(x) for x in range(40)]
        starts = [0, 3, 20, 36]
        p1, m1, t1 = make_batch(tokens, starts, window=6, block=4)
        p2, m2, t2 = make_batch_tensor(
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(starts, dtype=torch.long),
            window=6, block=4,
        )
        self.assertTrue(torch.equal(p1, p2))
        self.assertTrue(torch.equal(m1, m2))
        self.assertTrue(torch.equal(t1, t2))

    def test_tiny_batch_overfit(self) -> None:
        from iecnn.torch_model import IECNN
        from iecnn.losses import iecnn_loss
        torch.manual_seed(0)
        cfg = self._cfg()
        model = IECNN(cfg)
        prefix = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=torch.float)
        targets = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]])
        opt = torch.optim.AdamW(model.parameters(), lr=0.03)
        with torch.no_grad():
            initial, _ = iecnn_loss(model(prefix, mask), targets)
        for _ in range(60):
            opt.zero_grad(set_to_none=True)
            out = model(prefix, mask)
            loss, _ = iecnn_loss(out, targets)
            loss.backward()
            opt.step()
        with torch.no_grad():
            final, _ = iecnn_loss(model(prefix, mask), targets)
        self.assertLess(float(final), float(initial) * 0.8)

    def test_baseline_causal_and_param_count(self) -> None:
        from iecnn.baseline import BaselineTransformer, TransformerConfig, count_parameters
        cfg = TransformerConfig(
            vocab_size=13, embed_dim=8, num_heads=2, num_layers=1,
            dim_feedforward=16, context_length=8, seed=0,
        )
        model = BaselineTransformer(cfg)
        self.assertGreater(count_parameters(model), 0)
        x = torch.tensor([[1, 2, 3, 4, 5]])
        y = x.clone()
        y[0, 4] = 12  # change a future token
        a = model(x)
        b = model(y)
        self.assertEqual(tuple(a.shape), (1, 5, 13))
        self.assertTrue(torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(a[:, -1], b[:, -1]))
        # Left-padded rows (masked queries) must stay finite and leave real positions finite.
        pad_ids = torch.tensor([[0, 0, 1, 2], [3, 4, 5, 6]])
        pad_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.float)
        out = model(pad_ids, pad_mask)
        self.assertTrue(torch.isfinite(out).all())
        # A fully padded row unmasks key 0 only, without a data-dependent
        # Python branch, and must equal the same row with only key 0 valid.
        all_pad = torch.zeros((1, 4), dtype=torch.float32)
        only_first = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        out_all = model(pad_ids[:1], all_pad)
        out_first = model(pad_ids[:1], only_first)
        self.assertTrue(torch.isfinite(out_all).all())
        self.assertTrue(torch.allclose(out_all, out_first, atol=1e-6))

    def test_iecnn_generate_argmax_matches_forward_and_sampling(self) -> None:
        from iecnn.torch_model import IECNN
        cfg = self._cfg(prefix_window=5, block_size=2, vocab_size=13)
        model = IECNN(cfg)
        prompt = [1, 2, 3]
        ids = model.generate(prompt, 5, eos_ids=(), temperature=0.0)
        self.assertEqual(len(ids), 5)
        W = 5
        inp = torch.zeros((1, W), dtype=torch.long)
        mask = torch.zeros((1, W))
        inp[0, W - len(prompt):] = torch.tensor(prompt)
        mask[0, W - len(prompt):] = 1.0
        with torch.no_grad():
            first = model(inp, mask)["final_beliefs"][0].argmax(dim=-1).tolist()
        self.assertEqual(ids[:2], first)
        seq2 = prompt + ids[:2]
        inp2 = torch.zeros((1, W), dtype=torch.long)
        mask2 = torch.zeros((1, W))
        inp2[0] = torch.tensor(seq2[-W:])
        mask2[0] = 1.0
        with torch.no_grad():
            second = model(inp2, mask2)["final_beliefs"][0].argmax(dim=-1).tolist()
        self.assertEqual(ids[2:4], second)
        gen = torch.Generator().manual_seed(0)
        sampled = model.generate(prompt, 4, eos_ids=(), temperature=0.7, generator=gen)
        self.assertEqual(len(sampled), 4)
        stopped = model.generate(prompt, 5, eos_ids=(ids[0],), temperature=0.0)
        self.assertEqual(stopped, [ids[0]])
        with self.assertRaises(ValueError):
            model.generate(prompt, 2, temperature=-1.0)

    def test_baseline_generate_matches_argmax(self) -> None:
        from iecnn.baseline import BaselineTransformer, TransformerConfig
        cfg = TransformerConfig(
            vocab_size=13, embed_dim=8, num_heads=2, num_layers=1,
            dim_feedforward=16, context_length=8, seed=0,
        )
        model = BaselineTransformer(cfg)
        prompt = [1, 2, 3]
        ids = model.generate(prompt, 4, eos_ids=(), temperature=0.0)
        self.assertEqual(len(ids), 4)
        L = 8
        inp = torch.zeros((1, L), dtype=torch.long)
        mask = torch.zeros((1, L))
        inp[0, L - len(prompt):] = torch.tensor(prompt)
        mask[0, L - len(prompt):] = 1.0
        with torch.no_grad():
            first = int(model(inp, mask)[0, -1].argmax())
        self.assertEqual(ids[0], first)
        gen = torch.Generator().manual_seed(1)
        sampled = model.generate(prompt, 3, eos_ids=(), temperature=0.8, generator=gen)
        self.assertEqual(len(sampled), 3)
        stopped = model.generate(prompt, 4, eos_ids=(ids[0],), temperature=0.0)
        self.assertEqual(stopped, [ids[0]])

    def test_chain_attention_residual_causality_decode_and_gradients(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import (
            LossWeights,
            block_argmax,
            block_logprob,
            block_spot_logprob,
            iecnn_loss,
        )
        V, K = 5, 3
        cfg = IECNNConfig(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=5,
            max_rounds=2, writes_per_dot=K, embed_dim=4, hidden_dim=4,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8, seed=7,
        )
        model = IECNN(cfg)
        prefix = torch.tensor([[0, 1, 2, 3, 4]])
        mask = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.float)
        out = model(prefix, mask)
        self.assertTrue(out["joint"].get("attn_chain"))
        self.assertIsNotNone(model.chain_attn_gate)
        # Exact normalization of the causal chain conditional over all blocks.
        all_tgts = torch.tensor(
            [[a, b, c] for a in range(V) for b in range(V) for c in range(V)]
        )
        big = model(prefix.expand(len(all_tgts), -1), mask.expand(len(all_tgts), -1))
        logp = block_logprob(big, all_tgts)
        self.assertAlmostEqual(
            float(torch.logsumexp(logp.detach(), dim=0)), 0.0, places=4
        )
        spot = block_spot_logprob(out, torch.tensor([[1, 2, 3]]))
        self.assertTrue(
            torch.allclose(spot.sum(dim=1), block_logprob(out, torch.tensor([[1, 2, 3]])))
        )
        # Causal target conditioning: spot s cannot see targets t >= s.
        # Keep the scored target fixed at each position while changing later
        # target tokens; earlier spot log-probs and gradients must be identical.
        t0 = torch.tensor([[1, 2, 3]])
        t_last = torch.tensor([[1, 2, 4]])
        t_mid = torch.tensor([[1, 4, 3]])
        s0 = block_spot_logprob(out, t0)
        s_last = block_spot_logprob(out, t_last)
        s_mid = block_spot_logprob(out, t_mid)
        self.assertTrue(torch.allclose(s0[:, :2], s_last[:, :2]))
        self.assertTrue(torch.allclose(s0[:, 0], s_mid[:, 0]))
        # Later spot conditions on earlier observed target tokens.
        self.assertFalse(torch.allclose(s0[:, 2], s_mid[:, 2]))
        loss, parts = iecnn_loss(out, t0, LossWeights())
        loss.backward()
        attn_grads = [
            p.grad for name, p in model.named_parameters()
            if name.startswith("chain_attn_module") and p.grad is not None
        ]
        self.assertGreater(len(attn_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in attn_grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in attn_grads), 0.0)
        # Greedy generate, block_argmax and sequential decoding agree.
        model.eval()
        with torch.no_grad():
            pred = block_argmax(out)
            gen = model.generate([1, 2, 3, 4], K, eos_ids=(), temperature=0.0)
        self.assertEqual(len(gen), K)
        self.assertEqual(tuple(pred[0].tolist()), tuple(gen))
        # Config validation rejects bad attendance dimensions/modes.
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(
                vocab_size=V, num_dots=1, block_size=2, prefix_window=4,
                writes_per_dot=2, embed_dim=4, hidden_dim=4,
                joint_mode="factorized", chain_attn=True,
            ))
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(
                vocab_size=V, num_dots=1, block_size=2, prefix_window=4,
                writes_per_dot=2, embed_dim=5, hidden_dim=4,
                joint_mode="chain", chain_lags=0, chain_attn=True,
                chain_attn_heads=1,
            ))

    def test_chain_attention_per_dot_multidot_parity_and_gradients(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import LossWeights, block_argmax, block_logprob, iecnn_loss
        V, K = 5, 3
        base = dict(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=5,
            max_rounds=2, writes_per_dot=K, embed_dim=4, hidden_dim=4,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8, seed=13,
        )
        prefix = torch.tensor([[0, 1, 2, 3, 4]])
        mask = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.float)
        off = IECNN(IECNNConfig(**base))
        on = IECNN(IECNNConfig(**base, chain_attn_per_dot=True))
        self.assertEqual(
            sum(p.numel() for p in off.parameters()),
            sum(p.numel() for p in on.parameters()),
        )
        out_off = off(prefix, mask)
        out_on = on(prefix, mask)
        self.assertFalse(out_off["joint"]["attn_per_dot"])
        self.assertTrue(out_on["joint"]["attn_per_dot"])
        tgt = torch.tensor([[1, 2, 3]])
        self.assertTrue(torch.allclose(
            out_off["final_beliefs"], out_on["final_beliefs"], atol=1e-6
        ))
        self.assertTrue(torch.allclose(
            block_logprob(out_off, tgt), block_logprob(out_on, tgt), atol=1e-6
        ))
        # Multi-dot per-dot attention: exact normalization and gradients to
        # every dot's private token table.
        cfg2 = IECNNConfig(
            vocab_size=V, num_dots=2, block_size=K, prefix_window=5,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=4,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_per_dot=True, chain_attn_layers=1,
            chain_attn_heads=1, chain_attn_ff=8, seed=13,
        )
        model = IECNN(cfg2)
        out = model(prefix, mask)
        all_tgts = torch.tensor(
            [[a, b, c] for a in range(V) for b in range(V) for c in range(V)]
        )
        big = model(prefix.expand(len(all_tgts), -1), mask.expand(len(all_tgts), -1))
        logp = block_logprob(big, all_tgts)
        self.assertAlmostEqual(
            float(torch.logsumexp(logp.detach(), dim=0)), 0.0, places=4
        )
        loss, _ = iecnn_loss(out, tgt, LossWeights())
        loss.backward()
        self.assertIsNotNone(model.E.grad)
        for d in range(2):
            self.assertGreater(float(model.E.grad[d].abs().sum()), 0.0)
        attn_grads = [
            p.grad for name, p in model.named_parameters()
            if name.startswith("chain_attn_module") and p.grad is not None
        ]
        self.assertGreater(len(attn_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in attn_grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in attn_grads), 0.0)
        model.eval()
        with torch.no_grad():
            pred = block_argmax(out)
            gen = model.generate([1, 2, 3, 4], K, eos_ids=(), temperature=0.0)
        self.assertEqual(tuple(pred[0].tolist()), tuple(gen))
        bad = dict(base)
        bad.update(chain_attn=False, chain_attn_per_dot=True, chain_lags=1,
                   chain_recurrent=True)
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(**bad))

    def test_chain_attention_out_slice_buffers_and_stable_rounds_one(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        V, K, W = 7, 3, 5
        cfg = IECNNConfig(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
            max_rounds=2, writes_per_dot=K, embed_dim=4, hidden_dim=4,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8, seed=5,
        )
        model = IECNN(cfg)
        # Cached causal/identity masks are non-persistent (no checkpoint keys).
        self.assertTrue(all(
            "_causal" not in key and "_eye" not in key
            for key in model.state_dict()
        ))
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]]
        )
        emb = model.E[0]
        module = model.chain_attn_module
        full = module(ids, mask, emb)
        for start in (0, 2, W - 1):
            sl = slice(start, start + 2)
            part = module(ids, mask, emb, out_slice=sl)
            self.assertTrue(torch.allclose(part, full[:, sl, :], atol=1e-4, rtol=1e-4))
        full_pd = module.forward_per_dot(ids, mask, model.E.expand(1, V, 4))
        for start in (0, W - 1):
            sl = slice(start, start + 2)
            part_pd = module.forward_per_dot(
                ids, mask, model.E.expand(1, V, 4), out_slice=sl
            )
            self.assertTrue(torch.allclose(
                part_pd, full_pd[:, :, sl, :], atol=1e-4, rtol=1e-4
            ))
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        out = model(ids, mask)
        joint = out["joint"]
        teacher = module.teacher_logits(joint, targets, W, K)
        seq = torch.cat([ids, targets[:, :-1]], dim=1)
        valid = torch.cat(
            [mask.bool(), torch.ones_like(targets[:, :-1], dtype=torch.bool)],
            dim=1,
        )
        full_seq = module(seq, valid, emb)
        self.assertTrue(torch.allclose(
            teacher, full_seq[:, W - 1:W - 1 + K, :], atol=1e-4, rtol=1e-4
        ))
        nxt = module.next_logits(joint, targets[:, :-1])
        self.assertTrue(torch.allclose(
            nxt, full_seq[:, -1, :], atol=1e-4, rtol=1e-4
        ))
        # stable_rounds=1 makes settlement reachable in one round with
        # permissive thresholds; stable_rounds=2 still needs two rounds.
        common = dict(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
            max_rounds=1, writes_per_dot=K, embed_dim=4, hidden_dim=4,
            support_threshold=0.0, conflict_threshold=1.0,
            change_threshold=1.0, seed=5,
        )
        s1 = IECNN(IECNNConfig(**common, stable_rounds=1))(ids, mask)
        s2 = IECNN(IECNNConfig(**common, stable_rounds=2))(ids, mask)
        self.assertTrue(bool(s1["settled"].all()))
        self.assertFalse(bool(s2["settled"].any()))

    def test_chain_attention_dot_context_injection_and_causality(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import block_logprob
        V, K, W = 7, 3, 5
        base = dict(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
            max_rounds=2, writes_per_dot=K, embed_dim=4, hidden_dim=4,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8, seed=5,
        )
        off = IECNN(IECNNConfig(**base))
        on = IECNN(IECNNConfig(**base, chain_attn_dot_ctx=True))
        # Target-free dot context adds exactly the scalar gate + 5xD stats basis.
        self.assertEqual(
            sum(p.numel() for p in on.parameters())
            - sum(p.numel() for p in off.parameters()),
            1 + 5 * 4,
        )
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]]
        )
        tgt = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        out_off = off(ids, mask)
        out_on = on(ids, mask)
        self.assertFalse(out_off["joint"]["attn_dot_ctx"])
        self.assertTrue(out_on["joint"]["attn_dot_ctx"])
        self.assertEqual(tuple(out_on["joint"]["attn_dot_spot_read"].shape), (2, K, 4))
        self.assertEqual(
            tuple(out_on["joint"]["attn_dot_spot_stats"].shape), (2, K, 5)
        )
        # Forward remains prefix-only and the zero-init gate/basis make the
        # initial chain log-prob equal to the no-dot-context model.
        self.assertTrue(torch.allclose(
            out_off["final_beliefs"], out_on["final_beliefs"], atol=1e-6
        ))
        self.assertTrue(torch.allclose(
            block_logprob(out_off, tgt), block_logprob(out_on, tgt), atol=1e-6
        ))
        # With nonzero context parameters, teacher-forced logits match
        # stepwise next_logits at every spot (teacher vs decode parity).
        with torch.no_grad():
            on.chain_attn_module.dot_ctx_gate.fill_(0.7)
            on.chain_attn_module.dot_ctx_stat_basis.normal_(std=0.2)
        module = on.chain_attn_module
        teacher = module.teacher_logits(out_on["joint"], tgt, W, K)
        for s in range(K):
            prev = tgt[:, :s] if s > 0 else None
            step = module.next_logits(out_on["joint"], prev)
            self.assertTrue(torch.allclose(
                teacher[:, s, :], step, atol=1e-4, rtol=1e-4
            ))
        # Spot s teacher logits depend only on targets[:, :s] and the prefix.
        alt = tgt.clone()
        alt[:, 1:] = (alt[:, 1:] + 1) % V
        teacher_alt = module.teacher_logits(out_on["joint"], alt, W, K)
        self.assertTrue(torch.allclose(
            teacher_alt[:, :2], teacher[:, :2], atol=1e-5, rtol=1e-5
        ))
        # Chain loss sends gradients through the context gate and workspace read
        # to the dots' embedding (and through stats to support/conflict).
        grad_model = IECNN(IECNNConfig(**base, chain_attn_dot_ctx=True))
        with torch.no_grad():
            grad_model.chain_attn_module.dot_ctx_gate.fill_(0.5)
            grad_model.chain_attn_module.dot_ctx_stat_basis.normal_(std=0.2)
        out_grad = grad_model(ids, mask)
        spot_read = out_grad["joint"]["attn_dot_spot_read"]
        spot_read.retain_grad()
        block_logprob(out_grad, tgt).sum().backward()
        self.assertIsNotNone(grad_model.chain_attn_module.dot_ctx_gate.grad)
        self.assertGreater(
            float(grad_model.chain_attn_module.dot_ctx_gate.grad.abs().sum()), 0.0
        )
        self.assertIsNotNone(spot_read.grad)
        self.assertGreater(float(spot_read.grad.abs().sum()), 0.0)
        self.assertGreater(float(grad_model.E.grad.abs().sum()), 0.0)
        # Per-dot attention tables also accept the shared dot context.
        pd_cfg = IECNNConfig(
            **{**base, "num_dots": 2, "writes_per_dot": 2,
               "chain_attn_per_dot": True, "chain_attn_dot_ctx": True}
        )
        pd_model = IECNN(pd_cfg)
        with torch.no_grad():
            pd_model.chain_attn_module.dot_ctx_gate.fill_(0.3)
            pd_model.chain_attn_module.dot_ctx_stat_basis.normal_(std=0.1)
        pd_out = pd_model(ids, mask)
        pd_module = pd_model.chain_attn_module
        pd_teacher = pd_module.teacher_logits(pd_out["joint"], tgt, W, K)
        pd_next = pd_module.next_logits(pd_out["joint"], tgt[:, : K - 1])
        self.assertTrue(torch.allclose(
            pd_teacher[:, K - 1, :], pd_next, atol=1e-4, rtol=1e-4
        ))
        self.assertTrue(torch.isfinite(block_logprob(pd_out, tgt)).all())
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(
                **{**base, "chain_attn": False, "chain_lags": 1},
                chain_attn_dot_ctx=True,
            ))

    def test_settlement_cannot_freeze_before_third_round_with_default_change(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        V, K, W = 7, 3, 5
        common = dict(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
            writes_per_dot=K, embed_dim=4, hidden_dim=4, seed=5,
            support_threshold=0.0, conflict_threshold=1.0,
            change_threshold=0.15,
        )
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]]
        )
        r2s1 = IECNN(IECNNConfig(**common, max_rounds=2, stable_rounds=1))(
            ids, mask
        )
        r2s2 = IECNN(IECNNConfig(**common, max_rounds=2, stable_rounds=2))(
            ids, mask
        )
        # First writes have delta=1 > change_threshold, so blank spots stay
        # unsettled in round 0; settlement at the end of round 2 cannot freeze
        # a later round, hence final beliefs are identical.
        self.assertTrue(torch.equal(
            r2s1["final_beliefs"], r2s2["final_beliefs"]
        ))
        # With change_threshold=1.0 first writes can settle after one stable
        # round: s1 freezes round 2 while s2 still updates it before settling.
        fast = dict(common, change_threshold=1.0)
        f2s1 = IECNN(IECNNConfig(**fast, max_rounds=2, stable_rounds=1))(
            ids, mask
        )
        f2s2 = IECNN(IECNNConfig(**fast, max_rounds=2, stable_rounds=2))(
            ids, mask
        )
        self.assertTrue(bool(f2s1["settled"].all()))
        self.assertTrue(bool(f2s2["settled"].all()))
        self.assertFalse(torch.equal(
            f2s1["final_beliefs"], f2s2["final_beliefs"]
        ))
        self.assertEqual(len(f2s1["histories"]), 2)
        self.assertTrue(bool(
            f2s1["histories"][1]["write_mask"].eq(0).all()
        ))
        self.assertTrue(bool(
            f2s2["histories"][1]["write_mask"].gt(0).any()
        ))

    def test_prefix_low_rank_attention_parity_padding_causality_and_gradients(self) -> None:
        from iecnn.attn_blocks import PrefixLowRankAttention
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import LossWeights, iecnn_loss
        V, K, W = 7, 2, 4
        base = dict(
            vocab_size=V, num_dots=2, block_size=K, prefix_window=W,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=4,
            focus_dim=0, seed=11,
        )
        off = IECNN(IECNNConfig(**base))
        on = IECNN(IECNNConfig(**base, prefix_attn=True, prefix_attn_rank=4,
                                prefix_attn_heads=2, prefix_attn_bidir=True))
        self.assertIsNone(off.prefix_attn_module)
        self.assertIsNotNone(on.prefix_attn_module)
        off_params = sum(p.numel() for p in off.parameters())
        on_params = sum(p.numel() for p in on.parameters())
        # P=2 private dots, norm + q/k/v/o low-rank parameters.
        self.assertEqual(on_params - off_params, 2 * (4 * 4 * 4 + 4))
        # Zero-init output projection matches strict prefix behavior exactly.
        ids = torch.tensor([[0, 3, 4, 5], [0, 0, 1, 2]])
        mask = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.float)
        with torch.no_grad():
            strict_out = off(ids, mask)
            init_out = on(ids, mask)
        self.assertTrue(torch.allclose(
            strict_out["final_beliefs"], init_out["final_beliefs"], atol=1e-6
        ))
        gen_test = torch.Generator().manual_seed(17)
        with torch.no_grad():
            on.prefix_attn_module.Wo.normal_(0.0, 0.3, generator=gen_test)
            attn_out = on(ids, mask)
        self.assertFalse(torch.allclose(
            attn_out["final_beliefs"], strict_out["final_beliefs"]
        ))
        # Wrongly labelled padding IDs must never affect valid prefix tokens.
        corrupt = ids.clone()
        corrupt[mask == 0] = (corrupt[mask == 0] + 1) % V
        with torch.no_grad():
            corrupt_out = on(corrupt, mask)
        self.assertTrue(torch.allclose(
            corrupt_out["final_beliefs"], attn_out["final_beliefs"], atol=1e-6
        ))
        # Fully masked prefix stays finite and normalizes over vocabulary.
        zeros = torch.zeros((2, W), dtype=torch.float)
        with torch.no_grad():
            masked_out = on(ids, zeros)
        tgt = torch.tensor([[1, 2], [3, 4]])
        from iecnn.losses import block_logprob
        masked_logp = block_logprob(masked_out, tgt)
        self.assertTrue(torch.isfinite(masked_logp).all())
        self.assertTrue(torch.isfinite(masked_out["final_beliefs"]).all())
        # Direct causal vs bidirectional prefix-mixing check with nonzero output.
        gen = torch.Generator().manual_seed(3)
        for bidir in (False, True):
            blk = PrefixLowRankAttention(
                num_param_groups=1, dim=4, rank=4, num_heads=2, max_len=4,
                bidirectional=bidir, generator=gen,
            )
            with torch.no_grad():
                blk.Wo.normal_(0.0, 0.2, generator=gen)
            x = torch.randn((1, 1, 4, 4), generator=gen)
            valid = torch.ones((1, 4))
            y0 = blk(x, valid)
            x2 = x.clone()
            x2[:, :, -1, :] += 1.0
            y1 = blk(x2, valid)
            if bidir:
                self.assertFalse(torch.allclose(y0[:, :, 0], y1[:, :, 0]))
            else:
                self.assertTrue(torch.allclose(y0[:, :, :3], y1[:, :, :3]))
                self.assertFalse(torch.allclose(y0[:, :, -1], y1[:, :, -1]))
        # Gradient flow through attention parameters after output projection is nonzero.
        with torch.no_grad():
            on.prefix_attn_module.Wo.normal_(0.0, 0.1, generator=gen_test)
        out = on(ids, mask)
        loss, _ = iecnn_loss(out, tgt, LossWeights())
        loss.backward()
        grads = {
            name: p.grad for name, p in on.named_parameters()
            if name.startswith("prefix_attn_module") and p.grad is not None
        }
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads.values()))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads.values()), 0.0)
        # Shared-dot ablation shares the prefix-attention parameters across dots.
        shared = IECNN(IECNNConfig(
            **base, prefix_attn=True, prefix_attn_rank=4, prefix_attn_heads=2,
            share_dot_weights=True,
        ))
        shared_off = IECNN(IECNNConfig(**base, share_dot_weights=True))
        self.assertEqual(
            sum(p.numel() for p in shared.parameters())
            - sum(p.numel() for p in shared_off.parameters()),
            4 * 4 * 4 + 4,
        )
        # Validation rejects invalid mode/rank/heads combinations.
        bad_cfgs = [
            dict(prefix_attn=True, prefix_mode="sum"),
            dict(prefix_attn=True, prefix_attn_rank=0),
            dict(prefix_attn=True, prefix_attn_heads=0),
            dict(prefix_attn=True, prefix_attn_rank=5, prefix_attn_heads=2),
            dict(prefix_attn=True, prefix_attn_rank=6, prefix_attn_heads=2),
        ]
        for extra in bad_cfgs:
            with self.subTest(bad=extra), self.assertRaises(ValueError):
                IECNN(IECNNConfig(**base, **extra))

    def test_train_time_cap_and_prompt_samples(self) -> None:
        import argparse
        import json
        import tempfile
        from iecnn.train import train
        from iecnn.ubm import UBM
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = b"hello world this is a tiny language test " * 40
            ubm = UBM.train(raw[:160], max_compounds=0)
            ubm_path = td / "ubm.json"
            ubm.save(ubm_path)
            train_b = td / "train.bin"
            val_b = td / "val.bin"
            train_b.write_bytes(raw)
            val_b.write_bytes(raw[:400])
            cfg = {
                "model": {
                    "num_dots": 2, "block_size": 2, "prefix_window": 4,
                    "max_rounds": 2, "writes_per_dot": 1,
                    "embed_dim": 4, "hidden_dim": 4,
                    "support_threshold": 0.5, "conflict_threshold": 0.5,
                    "change_threshold": 0.2, "stable_rounds": 2,
                },
                "loss": {},
                "train": {
                    "batch_size": 2, "steps": 100, "lr": 0.01, "warmup": 2,
                    "log_every": 100, "eval_every": 100, "eval_blocks": 2,
                },
                "generation": {
                    "prompts": ["hi"], "max_new_tokens": 4,
                    "temperatures": [0.0, 0.8],
                },
            }
            cfg_path = td / "cfg.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out = td / "run.pt"
            args = argparse.Namespace(
                config=str(cfg_path), ubm=str(ubm_path),
                train=str(train_b), val=str(val_b), out=str(out),
                steps=None, batch_size=None, lr=None, seed=0, device="cpu",
                max_train_bytes=None, max_seconds=1e-6, prompt=None,
                max_new_tokens=None, temperatures=None,
            )
            train(args)
            rec = json.loads((td / "run.metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["train_config"]["stop_reason"], "time_limit")
            self.assertEqual(rec["train_config"]["steps_completed"], 1)
            self.assertTrue((td / "run.samples.json").exists())
            samples = json.loads((td / "run.samples.json").read_text(encoding="utf-8"))
            self.assertEqual(len(samples["samples"]), 2)
            for sample in samples["samples"]:
                self.assertEqual(sample["generated_tokens"], 4)
                self.assertIn("prompt", sample)
            best_metrics = rec["best_metrics"]
            self.assertIn("dot_specialisation", best_metrics)
            spec = best_metrics["dot_specialisation"]
            self.assertEqual(spec["num_dots"], 2)
            self.assertEqual(spec["num_spots"], 2)
            self.assertEqual(len(best_metrics["dot_spot_claim_accuracy"]), 2)
            self.assertEqual(len(best_metrics["dot_spot_claim_accuracy"][0]), 2)
            self.assertIn("mean_spot_purity", spec)


    def test_dense_prefix_auxiliary_loss_causality_and_parity(self) -> None:
        from iecnn.attn_blocks import chain_attn_teacher_and_prefix_logits
        from iecnn.losses import LossWeights, iecnn_loss
        from iecnn.torch_model import IECNN, IECNNConfig

        V, K, W = 7, 3, 5
        base = dict(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
            writes_per_dot=K, embed_dim=4, hidden_dim=6, focus_dim=0,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8,
            seed=3,
        )
        model = IECNN(IECNNConfig(**base))
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]]
        )
        tgt = torch.tensor([[2, 3, 4], [4, 5, 6]], dtype=torch.long)
        out = model(ids, mask)
        # Zero aux weight reproduces the documented loss exactly (single pass).
        w0, w1 = LossWeights(), LossWeights(aux_prefix=0.35)
        loss0, parts0 = iecnn_loss(out, tgt, w0)
        loss0_shared, parts0_shared = iecnn_loss(out, tgt, LossWeights(aux_prefix=0.0))
        loss1, parts1 = iecnn_loss(out, tgt, w1)
        self.assertTrue(torch.allclose(loss0, loss0_shared, atol=1e-7, rtol=0.0))
        self.assertGreater(float(parts1["aux"]), 0.0)
        self.assertGreater(float(loss1), float(loss0))

        # Target logits and aux logits share one hidden pass; aux positions see
        # no target tokens and target residuals match the standalone helper.
        tl, al, at, av = chain_attn_teacher_and_prefix_logits(out["joint"], tgt)
        self.assertEqual(tl.shape, (2, K, V))
        self.assertEqual(al.shape, (2, W - 1, V))
        self.assertTrue(torch.equal(at, ids[:, 1:W]))
        self.assertTrue(torch.equal(av, mask[:, 1:W].bool()))
        standalone = out["joint"]["attn_module"].teacher_logits(
            out["joint"], tgt, W, K
        )
        self.assertTrue(torch.allclose(tl, standalone, atol=1e-5, rtol=1e-5))
        # Changing future target tokens never changes aux logits.
        tgt_changed = torch.tensor([[5, 6, 1], [3, 2, 1]], dtype=torch.long)
        _, al2, _, _ = chain_attn_teacher_and_prefix_logits(out["joint"], tgt_changed)
        self.assertTrue(torch.allclose(al, al2, atol=1e-6, rtol=0.0))

        # Aux gradient reaches the tied embedding and attention blocks; forward
        # outputs are unchanged by the loss weight.
        model.zero_grad(set_to_none=True)
        loss1.backward()
        self.assertIsNotNone(model.E.grad)
        self.assertGreater(float(model.E.grad.abs().sum()), 0.0)
        self.assertGreater(
            float(model.chain_attn_module.blocks[0].qkv.weight.grad.abs().sum()), 0.0
        )
        with torch.no_grad():
            out2 = model(ids, mask)
        self.assertTrue(torch.allclose(
            out["final_beliefs"], out2["final_beliefs"], atol=1e-7, rtol=0.0
        ))
        # Per-dot attention stream also supports the shared-pass aux projection.
        pd = IECNN(IECNNConfig(**{**base, "num_dots": 2, "writes_per_dot": 2,
                                  "chain_attn_per_dot": True}))
        pd_out = pd(ids, mask)
        pdl, pal, pat, pav = chain_attn_teacher_and_prefix_logits(pd_out["joint"], tgt)
        self.assertEqual(pdl.shape, (2, K, V))
        self.assertEqual(pal.shape, (2, W - 1, V))
        self.assertTrue(torch.isfinite(pal).all())
        pd_loss, pd_parts = iecnn_loss(pd_out, tgt, LossWeights(aux_prefix=0.2))
        self.assertTrue(torch.isfinite(pd_loss))
        self.assertGreater(float(pd_parts["aux"]), 0.0)


    def test_delta_rule_fast_weight_dot_memory(self) -> None:
        """Parallel delta-rule fast-weight memory (unconstrained DFM candidate)."""
        from iecnn.losses import LossWeights, block_argmax, block_logprob, iecnn_loss
        from iecnn.torch_model import IECNN, IECNNConfig

        V, K, W = 9, 3, 5
        base = dict(
            vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
            writes_per_dot=K, embed_dim=6, hidden_dim=8, focus_dim=0,
            joint_mode="chain", chain_lags=0, chain_attn=True,
            chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8,
            max_rounds=2, stable_rounds=1, seed=11,
        )
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]]
        )
        tgt = torch.tensor([[2, 3, 4], [4, 5, 6]], dtype=torch.long)
        off = IECNN(IECNNConfig(**base))
        on = IECNN(IECNNConfig(**base, dfm_fast=True, dfm_rank=4))
        base_params = sum(p.numel() for p in off.parameters())
        dfm_params = sum(p.numel() for p in on.parameters())
        self.assertEqual(dfm_params - base_params, 4 * (6 + 5) + 6 * (6 + 5) + 1)
        # lambda_init=0 reproduces the documented model bit-identically.
        with torch.no_grad():
            on.load_state_dict(off.state_dict(), strict=False)
        o0 = off(ids, mask)
        o1 = on(ids, mask)
        for key in ("final_beliefs", "support", "conflict", "committed"):
            self.assertTrue(torch.equal(o0[key], o1[key]))
        self.assertTrue(torch.allclose(
            block_logprob(o0, tgt), block_logprob(o1, tgt), atol=1e-7
        ))
        self.assertTrue(torch.equal(block_argmax(o0), block_argmax(o1)))

        # Nonzero lambda activates the fast weight for unresolved spots in the
        # next round's claim logits and in the final chain unary residual;
        # forward remains target-free and frozen spots receive no residual.
        with torch.no_grad():
            on.dfm_lambda.fill_(0.4)
        o2 = on(ids, mask)
        self.assertTrue(torch.isfinite(o2["final_beliefs"]).all())
        res = o2["joint"]["dfm_unary_res"]
        self.assertTrue(torch.isfinite(res).all())
        self.assertTrue(torch.equal(
            res * o2["settled"].to(res.dtype)[:, :, None],
            torch.zeros_like(res),
        ))
        # Targets never enter forward; changing target tensors leaves logits.
        loss_a, _ = iecnn_loss(o2, tgt, LossWeights())
        loss_b, _ = iecnn_loss(
            o2, torch.tensor([[1, 1, 1], [2, 2, 2]]), LossWeights()
        )
        self.assertFalse(torch.allclose(loss_a, loss_b))
        self.assertTrue(torch.equal(o2["joint"]["dfm_unary_res"], res))
        on.zero_grad(set_to_none=True)
        loss_a.backward()
        self.assertIsNotNone(on.dfm_lambda.grad)
        self.assertGreater(float(on.dfm_lambda.grad.abs().sum()), 0.0)
        self.assertGreater(float(on.dfm_W_k.grad.abs().sum()), 0.0)
        self.assertGreater(float(on.dfm_W_v.grad.abs().sum()), 0.0)
        # With a single round there is no next-round claim readout: changing
        # dfm_lambda cannot alter beliefs/settlement, only the chain unary
        # residual (which never feeds targets into forward).
        off1 = IECNN(IECNNConfig(**{**base, "max_rounds": 1}))
        on1 = IECNN(IECNNConfig(
            **{**base, "max_rounds": 1, "dfm_fast": True, "dfm_rank": 4}
        ))
        with torch.no_grad():
            on1.load_state_dict(off1.state_dict(), strict=False)
        r1 = on1(ids, mask)
        with torch.no_grad():
            on1.dfm_lambda.fill_(-0.2)
        r2 = on1(ids, mask)
        self.assertTrue(torch.equal(r1["final_beliefs"], off1(ids, mask)["final_beliefs"]))
        self.assertTrue(torch.equal(r2["final_beliefs"], r1["final_beliefs"]))
        self.assertFalse(torch.allclose(
            r1["joint"]["dfm_unary_res"], r2["joint"]["dfm_unary_res"]
        ))

        # Per-dot independence with N=2: separate fast weights and readouts.
        pd = IECNN(IECNNConfig(
            **{**base, "num_dots": 2, "writes_per_dot": 2,
               "dfm_fast": True, "dfm_rank": 4, "dfm_lambda_init": 0.3}
        ))
        po = pd(ids, mask)
        self.assertEqual(po["joint"]["dfm_unary_res"].shape, (2, K, V))
        self.assertTrue(torch.isfinite(po["joint"]["dfm_unary_res"]).all())
        pdl = block_logprob(po, tgt)
        pd.zero_grad(set_to_none=True)
        pdl.sum().backward()
        self.assertEqual(tuple(pd.dfm_W_k.grad.shape), (2, 4, 11))
        with self.assertRaises(ValueError):
            IECNN(IECNNConfig(**{**base, "dfm_fast": True, "dfm_rank": 0}))


if __name__ == "__main__":
    unittest.main()
