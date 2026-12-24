# CPU26: full pytest suite + ETS/C2 compile/eager parity and gradient smoke.
import os

os.makedirs("/kaggle/working/results", exist_ok=True)
rc = run([sys.executable, "-m", "pytest", "-q"], check=False)
print("PYTEST_RC", rc, flush=True)

smoke = r'''
import torch
from iecnn.torch_model import IECNN, IECNNConfig
from iecnn.losses import LossWeights, iecnn_loss
base = dict(
    vocab_size=43, num_dots=1, block_size=4, prefix_window=12,
    writes_per_dot=4, embed_dim=12, hidden_dim=16, focus_dim=0,
    joint_mode="chain", chain_lags=0, chain_attn=True,
    chain_attn_layers=2, chain_attn_heads=2, chain_attn_ff=24,
    max_rounds=2, stable_rounds=1, seed=0,
)
w = LossWeights(claim=0.15, aux_prefix=0.25)
g = torch.Generator().manual_seed(7)
prefix = torch.randint(1, 43, (8, 12), generator=g)
mask = torch.ones((8, 12))
targets = torch.randint(1, 43, (8, 4), generator=g)
for mode, eta, learned in [
    ("none", 0.0, False),
    ("scalar", 0.0, False),
    ("vector", 0.0, False),
    ("scalar", 0.5, False),
    ("vector", 0.5, False),
    ("vector", 0.5, True),
]:
    m = IECNN(IECNNConfig(**base, ets_mode=mode, ets_eta_init=eta,
                          ets_learn_eta=learned))
    def objective(prefix, mask, targets):
        out = m(prefix, mask)
        loss, _ = iecnn_loss(out, targets, w)
        return loss
    compiled = torch.compile(objective, dynamic=False)
    le = objective(prefix, mask, targets)
    lc = compiled(prefix, mask, targets)
    parity = bool(torch.allclose(le, lc, atol=1e-5, rtol=1e-4))
    le.backward()
    ge = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    lc.backward()
    gok = all(torch.allclose(ge[n], p.grad, atol=1e-5, rtol=1e-4)
              for n, p in m.named_parameters() if p.grad is not None)
    eg = float(m.ets_eta.grad.abs().sum()) if learned else 0.0
    print("ETS_SMOKE", mode, eta, learned, "eager", float(le.detach()),
          "compiled", float(lc.detach()), "parity", parity, "grad_parity", gok,
          "eta_grad", eg, flush=True)
    assert parity and gok
'''
open(os.path.join(ROOT, "scripts", "ets_smoke.py"), "w").write(smoke)
rc2 = run([sys.executable, "scripts/ets_smoke.py"], check=False)
print("ETS_SMOKE_RC", rc2, flush=True)
print("CPU26_DONE", flush=True)
