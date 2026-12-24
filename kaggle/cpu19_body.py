# CPU19: full pytest suite + dense-prefix aux loss eager/torch.compile parity
# smoke on a tiny config (unconstrained experiment branch only).
import shutil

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
    chain_attn_layers=2, chain_attn_heads=2, chain_attn_ff=24, seed=0,
)
cfg = IECNNConfig(**base, max_rounds=2, stable_rounds=1)
m = IECNN(cfg)
w = LossWeights(claim=0.15, aux_prefix=0.25)
def objective(prefix, mask, targets):
    out = m(prefix, mask)
    loss, parts = iecnn_loss(out, targets, w)
    return loss
compiled = torch.compile(objective, dynamic=False)
g = torch.Generator().manual_seed(7)
prefix = torch.randint(1, 43, (8, 12), generator=g)
mask = torch.ones((8, 12))
targets = torch.randint(1, 43, (8, 4), generator=g)
le = objective(prefix, mask, targets)
lc = compiled(prefix, mask, targets)
print("AUX_SMOKE eager", float(le.detach()), "compiled", float(lc.detach()),
      "parity", bool(torch.allclose(le, lc, atol=1e-5, rtol=1e-4)), flush=True)
le.backward()
ge = m.E.grad.clone()
m.zero_grad(set_to_none=True)
lc.backward()
print("AUX_SMOKE grad_parity",
      bool(torch.allclose(ge, m.E.grad, atol=1e-5, rtol=1e-4)), flush=True)
'''
open(os.path.join(ROOT, "scripts", "aux_smoke.py"), "w").write(smoke)
rc2 = run([sys.executable, "scripts/aux_smoke.py"], check=False)
print("AUX_SMOKE_RC", rc2, flush=True)
print("CPU19_DONE", flush=True)
