# CPU22: full pytest suite + compile/eager parity for DFM fast-weight dot memory.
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
cfg = IECNNConfig(**base, dfm_fast=True, dfm_rank=8, dfm_lambda_init=0.05)
m = IECNN(cfg)
w = LossWeights(claim=0.15, aux_prefix=0.25)
def objective(prefix, mask, targets):
    out = m(prefix, mask)
    loss, _ = iecnn_loss(out, targets, w)
    return loss
compiled = torch.compile(objective, dynamic=False)
g = torch.Generator().manual_seed(7)
prefix = torch.randint(1, 43, (8, 12), generator=g)
mask = torch.ones((8, 12))
targets = torch.randint(1, 43, (8, 4), generator=g)
le = objective(prefix, mask, targets)
lc = compiled(prefix, mask, targets)
print("DFM_SMOKE eager", float(le.detach()), "compiled", float(lc.detach()),
      "parity", bool(torch.allclose(le, lc, atol=1e-5, rtol=1e-4)), flush=True)
le.backward()
ge = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
m.zero_grad(set_to_none=True)
lc.backward()
ok = all(torch.allclose(ge[n], p.grad, atol=1e-5, rtol=1e-4)
         for n, p in m.named_parameters() if p.grad is not None)
print("DFM_SMOKE grad_parity", ok, "dfm_lambda_grad",
      float(m.dfm_lambda.grad.abs().sum()), flush=True)
'''
open(os.path.join(ROOT, "scripts", "dfm_smoke.py"), "w").write(smoke)
rc2 = run([sys.executable, "scripts/dfm_smoke.py"], check=False)
print("DFM_SMOKE_RC", rc2, flush=True)
print("CPU22_DONE", flush=True)
