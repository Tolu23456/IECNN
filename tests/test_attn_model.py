"""Tests for the unconstrained attention block LM (skipped without torch)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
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
class TestAttnLM(unittest.TestCase):
    def _cfg(self, **overrides):
        from iecnn.attn_model import AttnLMConfig
        d = dict(
            vocab_size=13, embed_dim=8, num_heads=2, num_layers=2,
            dim_feedforward=16, context_length=6, prefix_len=3, seed=0,
            pos="rope", norm="rmsnorm", activation="swiglu", qk_norm=True,
            embed_scale=True, prefix_bidir=True, conv_kernel=3,
        )
        d.update(overrides)
        return AttnLMConfig(**d)

    def test_param_count_formula_matches_model(self) -> None:
        from iecnn.attn_model import AttnLM, attn_param_count
        from iecnn.baseline import count_parameters
        variants = [
            dict(),
            dict(norm="layernorm", pos="learned", activation="gelu",
                 qk_norm=False, embed_scale=False, prefix_bidir=False,
                 conv_kernel=0),
            dict(bias=False, prefix_bidir=False, conv_kernel=0),
            dict(tie_embeddings=False, pos="none", activation="gelu"),
            dict(bigram_rank=8, output_bias=True, layer_tie=True,
                 num_layers=3, prefix_bidir=False),
        ]
        for ov in variants:
            cfg = self._cfg(**ov)
            model = AttnLM(cfg)
            self.assertEqual(count_parameters(model), attn_param_count(cfg))

    def test_validation_rejects_bad_configs(self) -> None:
        from iecnn.attn_model import AttnLMConfig
        with self.assertRaises(ValueError):
            AttnLMConfig(vocab_size=13, embed_dim=9, num_heads=2, pos="rope").validate()
        with self.assertRaises(ValueError):
            AttnLMConfig(vocab_size=13, embed_dim=8, num_heads=2,
                         prefix_bidir=True, prefix_len=0).validate()
        with self.assertRaises(ValueError):
            AttnLMConfig(vocab_size=13, embed_dim=8, num_heads=2,
                         prefix_len=7, context_length=6).validate()
        with self.assertRaises(ValueError):
            AttnLMConfig(vocab_size=13, embed_dim=8, num_heads=2,
                         norm="groupnorm").validate()
        with self.assertRaises(ValueError):
            AttnLMConfig(vocab_size=13, embed_dim=8, num_heads=2,
                         activation="relu").validate()
        with self.assertRaises(ValueError):
            AttnLMConfig(vocab_size=13, embed_dim=8, num_heads=2,
                         conv_kernel=-1).validate()

    def test_forward_backward_and_shapes(self) -> None:
        from iecnn.attn_model import AttnLM
        cfg = self._cfg()
        torch.manual_seed(0)
        model = AttnLM(cfg)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [0, 0, 7, 8, 9, 10]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1],
                             [0, 0, 1, 1, 1, 1]], dtype=torch.float)
        logits = model(ids, mask)
        self.assertEqual(tuple(logits.shape), (2, 6, 13))
        self.assertTrue(torch.isfinite(logits).all())
        targets = torch.tensor([[2, 3, 4], [8, 9, 10]])
        loss = torch.nn.functional.cross_entropy(
            logits[:, 3:, :].reshape(-1, 13), targets.reshape(-1)
        )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_no_future_target_leakage_with_prefix_bidir(self) -> None:
        from iecnn.attn_model import AttnLM
        cfg = self._cfg(prefix_bidir=True, prefix_len=3)
        torch.manual_seed(1)
        model = AttnLM(cfg)
        model.eval()
        x = torch.tensor([[1, 2, 3, 4, 5, 6]])
        y = x.clone()
        y[0, 5] = 12  # future target input
        with torch.no_grad():
            a = model(x)
            b = model(y)
        # Everything before the last position must be unchanged.
        self.assertTrue(torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(a[:, -1], b[:, -1]))
        # Changing the second target input must not affect earlier logits.
        z = x.clone()
        z[0, 4] = 11
        with torch.no_grad():
            c = model(z)
        self.assertTrue(torch.allclose(a[:, :-2], c[:, :-2], atol=1e-6))

    def test_padding_is_ignored_for_real_positions(self) -> None:
        from iecnn.attn_model import AttnLM
        cfg = self._cfg(prefix_bidir=True, prefix_len=3)
        torch.manual_seed(2)
        model = AttnLM(cfg)
        model.eval()
        a_ids = torch.tensor([[0, 0, 7, 8, 9, 10]])
        b_ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float)
        with torch.no_grad():
            a = model(a_ids, mask)
            b = model(b_ids, mask)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.allclose(a[:, 2:], b[:, 2:], atol=1e-6))

    def test_generate_matches_forward_argmax(self) -> None:
        from iecnn.attn_model import AttnLM
        cfg = self._cfg(prefix_bidir=True, prefix_len=3)
        torch.manual_seed(3)
        model = AttnLM(cfg)
        prompt = [2, 3, 4]
        ids = model.generate(prompt, 4, eos_ids=(), temperature=0.0)
        self.assertEqual(len(ids), 4)
        L = cfg.context_length
        inp = torch.zeros((1, L), dtype=torch.long)
        mask = torch.zeros((1, L))
        inp[0, L - len(prompt):] = torch.tensor(prompt)
        mask[0, L - len(prompt):] = 1.0
        with torch.no_grad():
            first = int(model(inp, mask)[0, -1].argmax())
        self.assertEqual(ids[0], first)
        gen = torch.Generator().manual_seed(0)
        sampled = model.generate(prompt, 3, eos_ids=(), temperature=0.7, generator=gen)
        self.assertEqual(len(sampled), 3)
        stopped = model.generate(prompt, 4, eos_ids=(ids[0],), temperature=0.0)
        self.assertEqual(stopped, [ids[0]])
        with self.assertRaises(ValueError):
            model.generate(prompt, 2, temperature=-1.0)

    def test_train_baseline_arch_attn_lm_end_to_end(self) -> None:
        from iecnn.baseline import count_parameters
        from iecnn.ubm import UBM
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "train_baseline_cli", ROOT / "scripts" / "train_baseline.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            raw = b"the quick brown fox jumps over the lazy dog " * 20
            ubm = UBM.train(raw[:200], max_compounds=0)
            ubm_path = td / "ubm.json"
            ubm.save(ubm_path)
            train_b = td / "train.bin"
            val_b = td / "val.bin"
            train_b.write_bytes(raw)
            val_b.write_bytes(raw[:160])
            cfg = {
                "model": {
                    "arch": "attn_lm", "embed_dim": 8, "num_heads": 2,
                    "num_layers": 1, "dim_feedforward": 16,
                    "context_length": 5, "pos": "rope", "norm": "rmsnorm",
                    "activation": "swiglu", "prefix_bidir": True,
                    "conv_kernel": 2, "seed": 0,
                },
                "train": {
                    "prefix_window": 4, "block_size": 2, "batch_size": 2,
                    "steps": 3, "lr": 0.01, "warmup": 1, "log_every": 3,
                    "eval_every": 2, "eval_blocks": 2, "seed": 0,
                    "schedule": "cosine", "min_lr_ratio": 0.1,
                },
                "generation": {
                    "prompts": ["th"], "max_new_tokens": 3,
                    "temperatures": [0.0], "seed": 0,
                },
            }
            cfg_path = td / "cfg.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out = td / "run.pt"
            args = argparse.Namespace(
                config=str(cfg_path), ubm=str(ubm_path),
                train=str(train_b), val=str(val_b), out=str(out),
                steps=None, batch_size=None, lr=None, seed=None, device="cpu",
                max_train_bytes=None, max_seconds=None, prompt=None,
                max_new_tokens=None, temperatures=None,
            )
            mod.train(args)
            rec = json.loads((td / "run.metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["train_config"]["steps_completed"], 3)
            self.assertEqual(rec["model_config"]["arch"], "attn_lm")
            self.assertGreater(rec["params"], 0)
            self.assertGreater(rec["best_bpb"], 0.0)
            self.assertTrue((td / "run.samples.json").exists())
            samples = json.loads((td / "run.samples.json").read_text(encoding="utf-8"))
            self.assertEqual(len(samples["samples"]), 1)
            self.assertEqual(samples["samples"][0]["generated_tokens"], 3)
            # Count check with a model of the same config shape.
            from iecnn.attn_model import AttnLM, AttnLMConfig
            mcfg = dict(cfg["model"])
            arch = mcfg.pop("arch")
            self.assertEqual(arch, "attn_lm")
            mcfg["vocab_size"] = ubm.vocab_size
            mcfg["prefix_len"] = 4
            m = AttnLM(AttnLMConfig(**mcfg))
            self.assertEqual(count_parameters(m), rec["params"])


if __name__ == "__main__":
    unittest.main()
