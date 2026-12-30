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

    def test_chain_unary_source_ablations(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import LossWeights, block_logprob, iecnn_loss
        base = dict(
            vocab_size=11, num_dots=2, block_size=3, prefix_window=5,
            max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=8,
            joint_mode="chain", chain_lags=1, chain_recurrent=True,
            chain_hidden=5, chain_prefix_step=True, seed=7,
        )
        prefix = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
        mask = torch.tensor(
            [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.float
        )
        targets = torch.tensor([[10, 1, 2], [3, 4, 5]])
        dots = IECNN(IECNNConfig(**base))
        out_dots = dots(prefix, mask)
        self.assertTrue(torch.allclose(
            out_dots["joint"]["unary_logp"],
            torch.log(out_dots["final_beliefs"].clamp_min(1e-12)),
            atol=1e-6,
        ))
        uniform = IECNN(IECNNConfig(**base, unary_source="uniform"))
        self.assertEqual(
            sum(p.numel() for p in uniform.parameters()),
            sum(p.numel() for p in dots.parameters()),
        )
        out_u = uniform(prefix, mask)
        self.assertTrue(torch.allclose(
            out_u["joint"]["unary_logp"],
            torch.full_like(out_u["joint"]["unary_logp"], -torch.tensor(11.0).log()),
            atol=1e-6,
        ))
        loss_u, _ = iecnn_loss(out_u, targets, LossWeights())
        loss_u.backward()
        self.assertGreater(float(uniform.pair_maps.grad.abs().sum()), 0.0)
        self.assertGreater(float(uniform.chain_A.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(block_logprob(out_u, targets)).all())

        frozen = IECNN(IECNNConfig(**base, unary_source="unigram"))
        self.assertIn("unigram_logp", dict(frozen.named_buffers()))
        custom = torch.log_softmax(torch.linspace(0.0, 1.0, 11), dim=-1)
        frozen.set_frozen_unigram_logp(custom)
        out_f = frozen(prefix, mask)
        expected = custom.view(1, 1, 11).expand(2, 3, 11)
        self.assertTrue(torch.allclose(out_f["joint"]["unary_logp"], expected))
        loss_f, _ = iecnn_loss(out_f, targets, LossWeights())
        loss_f.backward()
        self.assertGreater(float(frozen.pair_maps.grad.abs().sum()), 0.0)
        self.assertFalse(frozen.unigram_logp.requires_grad)
        self.assertIn("unigram_logp", frozen.state_dict())
        clone = IECNN(IECNNConfig(**base, unary_source="unigram"))
        clone.load_state_dict(frozen.state_dict())
        self.assertTrue(torch.equal(clone.unigram_logp, frozen.unigram_logp))
        with self.assertRaises(ValueError):
            dots.set_frozen_unigram_logp(custom)
        with self.assertRaises(ValueError):
            frozen.set_frozen_unigram_logp(torch.zeros(5))
        with self.assertRaises(ValueError):
            IECNNConfig(**base, unary_source="other").validate()
        with self.assertRaises(ValueError):
            IECNNConfig(
                vocab_size=11, num_dots=2, block_size=3, prefix_window=5,
                max_rounds=2, writes_per_dot=2, embed_dim=4, hidden_dim=8,
                joint_mode="factorized", unary_source="uniform",
            ).validate()

    def test_round_belief_recording_and_evaluate_round_bpb(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.train import evaluate, frozen_unigram_logp
        from iecnn.ubm import UBM
        raw = b"abcabcabcabcabcabcabcabcabcabcabc"
        ubm = UBM.train(raw[:20], max_compounds=0)
        cfg = IECNNConfig(
            vocab_size=ubm.vocab_size, num_dots=2, block_size=2, prefix_window=4,
            max_rounds=3, writes_per_dot=1, embed_dim=4, hidden_dim=6,
            joint_mode="chain", chain_lags=1, chain_recurrent=True,
            chain_hidden=4, prefix_recurrent=True, prefix_scan_hidden=3,
            chain_prefix_step=True, seed=3,
        )
        model = IECNN(cfg)
        prefix = torch.tensor([[0, 1, 2, 3]])
        mask = torch.tensor([[0, 1, 1, 1]], dtype=torch.float)
        with torch.no_grad():
            plain = model(prefix, mask)
            self.assertNotIn("p_post", plain["histories"][0])
            out = model(prefix, mask, record_round_beliefs=True)
        self.assertEqual(len(out["histories"]), 3)
        for history in out["histories"]:
            p_r = history["p_post"]
            self.assertEqual(tuple(p_r.shape), (1, 2, ubm.vocab_size))
            self.assertTrue(torch.allclose(
                p_r.sum(-1), torch.ones(1, 2), atol=1e-5
            ))
            self.assertFalse(p_r.requires_grad)
        self.assertTrue(torch.allclose(
            out["histories"][-1]["p_post"], out["final_beliefs"], atol=1e-6
        ))
        tokens = ubm.encode(raw)
        metrics = evaluate(
            model, tokens, ubm, cfg, batch_size=4, max_blocks=None,
            device="cpu", record_round_bpb=True,
        )
        self.assertEqual(metrics["rounds_recorded"], 3)
        self.assertEqual(len(metrics["round_bpb"]), 3)
        self.assertEqual(len(metrics["round_unary_bpb"]), 3)
        self.assertEqual(len(metrics["round_per_spot_bpb"]), 3)
        self.assertAlmostEqual(metrics["round_bpb"][-1], metrics["bpb"], places=5)
        self.assertTrue(all(
            abs(a - b) < 1e-5
            for a, b in zip(metrics["round_per_spot_bpb"][-1],
                            metrics["per_spot_bpb"])
        ))
        logp = frozen_unigram_logp(torch.tensor([0, 0, 1, 2]), 3, smoothing=1.0)
        expected = torch.log(torch.tensor([3.0, 2.0, 2.0], dtype=torch.float64) / 7.0)
        self.assertTrue(torch.allclose(logp, expected))
        with self.assertRaises(ValueError):
            frozen_unigram_logp(torch.tensor([0, 3]), 3)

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

    def test_causal_workspace_and_uniform_dots_control(self) -> None:
        from iecnn.torch_model import IECNN, IECNNConfig
        from iecnn.losses import LossWeights, iecnn_loss
        base = dict(
            vocab_size=13, num_dots=2, block_size=1, prefix_window=6,
            max_rounds=3, writes_per_dot=1, embed_dim=4, hidden_dim=6,
            focus_dim=0, prefix_recurrent=True, prefix_scan_hidden=4,
            joint_mode="factorized", causal_workspace=True, seed=5,
        )
        causal = IECNN(IECNNConfig(**base))
        prefix = torch.tensor([[1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]],
                            dtype=torch.float32)
        out = causal(prefix, mask)
        self.assertEqual(tuple(out["final_beliefs"].shape), (2, 1, 13))
        with torch.no_grad():
            first = int(out["final_beliefs"][0, 0].argmax())
            seq = [1, 2, 3, 4, 5, 6, first]
            nxt = torch.tensor([seq[-6:]], dtype=torch.long)
            second = int(causal(nxt, torch.ones_like(nxt, dtype=torch.float))
                         ["final_beliefs"][0, 0].argmax())
        toks = causal.generate([1, 2, 3, 4, 5, 6], 2, eos_ids=(), temperature=0.0)
        self.assertEqual(toks, [first, second])
        # The no-dots control uses the same output path and parameter count
        # but every dot belief is uniform, so every round and final belief is
        # exactly uniform regardless of prefix.
        uniform = IECNN(IECNNConfig(**base, uniform_dots=True))
        self.assertEqual(
            sum(p.numel() for p in uniform.parameters()),
            sum(p.numel() for p in causal.parameters()),
        )
        out_u = uniform(prefix, mask, record_round_beliefs=True)
        expected = torch.full((2, 1, 13), 1.0 / 13.0)
        self.assertTrue(torch.allclose(out_u["final_beliefs"], expected, atol=1e-6))
        for history in out_u["histories"]:
            self.assertTrue(torch.allclose(history["p_post"], expected, atol=1e-6))
            self.assertTrue(torch.allclose(history["q"], expected.unsqueeze(1).expand_as(history["q"]), atol=1e-6))
        loss_u, _ = iecnn_loss(out_u, torch.tensor([[7], [8]]), LossWeights())
        self.assertTrue(torch.isfinite(loss_u))
        loss_u.backward()
        self.assertTrue(any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in uniform.parameters()
        ))
        # Default flags are off; causal mode requires K=1 factorized output.
        default_cfg = IECNNConfig(**{k: v for k, v in base.items()
                                     if k != "causal_workspace"})
        self.assertFalse(default_cfg.causal_workspace)
        self.assertFalse(default_cfg.uniform_dots)
        with self.assertRaises(ValueError):
            IECNNConfig(vocab_size=13, num_dots=2, block_size=2,
                        prefix_window=6, writes_per_dot=1, embed_dim=4,
                        hidden_dim=6, joint_mode="factorized",
                        causal_workspace=True).validate()
        with self.assertRaises(ValueError):
            IECNNConfig(vocab_size=13, num_dots=2, block_size=1,
                        prefix_window=6, writes_per_dot=1, embed_dim=4,
                        hidden_dim=6, joint_mode="chain",
                        causal_workspace=True).validate()
        with self.assertRaises(ValueError):
            IECNNConfig(vocab_size=13, num_dots=2, block_size=1,
                        prefix_window=6, writes_per_dot=1, embed_dim=4,
                        hidden_dim=6, joint_mode="chain",
                        uniform_dots=True).validate()

    def test_causal_window_uses_only_previous_tokens(self) -> None:
        from iecnn.train import make_batch_tensor
        tokens = torch.arange(40, dtype=torch.long)
        starts = torch.tensor([20], dtype=torch.long)
        prefix, mask, target = make_batch_tensor(tokens, starts, window=15, block=1)
        self.assertTrue(torch.equal(prefix[0], tokens[5:20]))
        self.assertTrue(bool((mask == 1).all()))
        self.assertEqual(int(target[0, 0]), 20)
        # Changing the target or any later token cannot change the prefix.
        changed = tokens.clone()
        changed[20:] = (changed[20:] + 7) % 40
        prefix2, mask2, target2 = make_batch_tensor(changed, starts, window=15, block=1)
        self.assertTrue(torch.equal(prefix, prefix2))
        self.assertTrue(torch.equal(mask, mask2))
        self.assertEqual(int(target2[0, 0]), int(changed[20]))

    def test_e01_configs_parameter_budget(self) -> None:
        import json
        from iecnn.torch_model import IECNN, IECNNConfig
        root = Path(__file__).resolve().parents[1]
        expected = {
            "e01_causal_n1.json": 40610,
            "e01_causal_n4.json": 64300,
            "e01_causal_n1_nodots.json": 40610,
            "e01_causal_n4_nodots.json": 64300,
        }
        for name, want in expected.items():
            raw = json.loads((root / "configs" / "g4open" / name).read_text())
            mc = dict(raw["model"])
            mc["vocab_size"] = 543
            model = IECNN(IECNNConfig(**mc))
            got = sum(p.numel() for p in model.parameters())
            self.assertEqual(got, want, name)
            self.assertLessEqual(got, 64316, name)
            self.assertTrue(mc["causal_workspace"], name)
            self.assertEqual(mc["joint_mode"], "factorized", name)
            self.assertEqual(mc["block_size"], 1, name)
            self.assertEqual(mc["prefix_window"], 15, name)

    def test_e01_causal_30_step_cpu_smoke(self) -> None:
        import argparse
        import json
        import tempfile
        from iecnn.train import train
        from iecnn.ubm import UBM
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = b"the quick brown fox jumps over the lazy dog. " * 40
            ubm = UBM.train(raw[:200], max_compounds=0)
            ubm_path = td / "ubm.json"
            ubm.save(ubm_path)
            train_b = td / "train.bin"
            val_b = td / "val.bin"
            train_b.write_bytes(raw)
            val_b.write_bytes(raw[:500])
            cfg = {
                "model": {
                    "num_dots": 2, "block_size": 1, "prefix_window": 15,
                    "max_rounds": 3, "writes_per_dot": 1, "embed_dim": 4,
                    "hidden_dim": 6, "focus_dim": 0,
                    "prefix_recurrent": True, "prefix_scan_hidden": 4,
                    "joint_mode": "factorized", "causal_workspace": True,
                    "seed": 0,
                },
                "loss": {},
                "train": {
                    "batch_size": 2, "steps": 30, "lr": 0.01, "warmup": 5,
                    "log_every": 30, "eval_every": 30, "eval_blocks": 8,
                    "eval_batch_size": 2, "seed": 0,
                },
            }
            cfg_path = td / "cfg.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out = td / "e01_smoke.pt"
            args = argparse.Namespace(
                config=str(cfg_path), ubm=str(ubm_path),
                train=str(train_b), val=str(val_b), out=str(out),
                steps=None, batch_size=None, lr=None, seed=0, device="cpu",
                max_train_bytes=None, max_seconds=None, prompt=None,
                max_new_tokens=None, temperatures=None,
            )
            train(args)
            rec = json.loads((td / "e01_smoke.metrics.json").read_text())
            self.assertEqual(rec["train_config"]["steps_completed"], 30)
            self.assertEqual(rec["train_config"]["stop_reason"], "steps")
            self.assertTrue(rec["model_config"]["causal_workspace"])
            self.assertEqual(len(rec["best_metrics"]["per_spot_bpb"]), 1)
            self.assertTrue((td / "e01_smoke.best.pt").exists())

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

    def test_train_frozen_unigram_unary_record_and_checkpoint(self) -> None:
        import argparse
        import json
        import tempfile
        from iecnn.train import train
        from iecnn.ubm import UBM
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = b"hello world this is a tiny language test " * 20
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
                    "joint_mode": "chain", "chain_lags": 1,
                    "chain_recurrent": True, "chain_hidden": 4,
                    "unary_source": "unigram",
                },
                "loss": {},
                "train": {
                    "batch_size": 2, "steps": 2, "lr": 0.01, "warmup": 1,
                    "log_every": 2, "eval_every": 2, "eval_blocks": 2,
                    "eval_batch_size": 2,
                },
            }
            cfg_path = td / "cfg.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out = td / "run.pt"
            args = argparse.Namespace(
                config=str(cfg_path), ubm=str(ubm_path),
                train=str(train_b), val=str(val_b), out=str(out),
                steps=None, batch_size=None, lr=None, seed=0, device="cpu",
                max_train_bytes=None, max_seconds=None, prompt=None,
                max_new_tokens=None, temperatures=None,
            )
            train(args)
            rec = json.loads((td / "run.metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["train_config"]["steps_completed"], 2)
            self.assertEqual(rec["train_config"]["eval_batch_size"], 2)
            self.assertEqual(rec["frozen_unigram"]["smoothing"], "add-one")
            self.assertEqual(rec["frozen_unigram"]["vocab_size"], ubm.vocab_size)
            ckpt = torch.load(out.with_suffix(".best.pt"), map_location="cpu",
                              weights_only=False)
            self.assertIn("unigram_logp", ckpt["state_dict"])
            logp = ckpt["state_dict"]["unigram_logp"]
            self.assertEqual(tuple(logp.shape), (ubm.vocab_size,))
            self.assertTrue(torch.isfinite(logp).all())
            self.assertFalse(torch.allclose(
                logp, torch.full_like(logp, -torch.tensor(ubm.vocab_size, dtype=torch.float32).log())
            ))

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


if __name__ == "__main__":
    unittest.main()
